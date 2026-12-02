"""Discrete position references expressed along an assigned vessel route and its cross-section."""
import numpy as np


ACTION_NAMES = ('advance', 'short_advance', 'retreat', 'recenter',
                '+n', '+n+b', '+b', '-n+b', '-n', '-n-b', '-b', '+n-b', 'hold')
ANGLES = np.arange(8) * (np.pi / 4)
RING = np.column_stack([np.cos(ANGLES), np.sin(ANGLES)])
DEFAULT_STRIDE_MM = .7  # rule calibration on dev tasks, CENTERLINE_ACTIONS/selection.json
HOLD = len(ACTION_NAMES) - 1
DIAGONALS = (5, 7, 9, 11)
NAVIGATION_ACTION_IDS = tuple(i for i, name in enumerate(ACTION_NAMES) if name != 'recenter')


def centerline_risk(mm_clearance, advance, obstacles, peers, horizon, body, safe_distance):
    """Observable risk on the standard advance, in the controller's world coordinates."""
    def approaches(track, limit):
        offset, velocity = track
        delta = advance - horizon * velocity
        t = np.clip((offset @ delta) / max(delta @ delta, 1e-12), 0., 1.)
        return np.linalg.norm(offset - t * delta) < limit

    return (mm_clearance < .2,
            any(approaches(track, safe_distance) for track in peers),
            any(approaches(track, body + .18) for track in obstacles))


def screen_diagonals(mask, risk):
    """Keep all exits under risk or when a diagonal is the only movement available."""
    if any(risk):
        return mask, 'risk'
    if not mask[list(DIAGONALS)].any():
        return mask, None
    compact = mask.copy()
    compact[list(DIAGONALS)] = False
    if compact[:-1].any():
        return compact, 'reduced'
    return mask, 'fallback'


def centerline_action_ids(ids=None):
    """Stable full-catalog IDs in the order exposed to a compact Q head."""
    out = tuple(range(len(ACTION_NAMES))) if ids is None else tuple(ids)
    if (len(out) < 2 or any(not isinstance(i, (int, np.integer)) or isinstance(i, bool) for i in out)
            or out[0] != 0 or out[-1] != HOLD or tuple(sorted(set(out))) != out):
        raise ValueError('action IDs must be increasing integers from advance (0) to hold (12)')
    return tuple(map(int, out))


def section_frame(tangent, normal):
    """Keep the previous normal in the new section, including on a direction reversal."""
    t = tangent / np.linalg.norm(tangent)
    n = normal - (normal @ t) * t
    if np.linalg.norm(n) < 1e-6:
        axis = np.eye(3)[np.argmin(np.abs(t))]
        n = axis - (axis @ t) * t
    n /= np.linalg.norm(n)
    return np.stack([t, n, np.cross(t, n)])


def arc_sample(points, radii, distance, initial_frame):
    """Interpolate a centreline point, its radius and a transported cross-section frame."""
    frame = initial_frame
    for start, end, r0, r1 in zip(points, points[1:], radii, radii[1:]):
        delta = end - start
        length = np.linalg.norm(delta)
        if length < 1e-9:  # duplicated station coordinates at branch connections
            continue
        frame = section_frame(delta, frame[1])
        if distance <= length:
            u = distance / length
            return start + u * delta, r0 + u * (r1 - r0), frame
        distance -= length
    return points[-1], radii[-1], frame


class CenterlineActions:
    def __init__(self, n, stride=DEFAULT_STRIDE_MM):
        if not np.isfinite(stride) or stride <= 0:
            raise ValueError('stride must be positive and finite')
        self.stride = stride
        self.normals = [None] * n
        self.stations = [None] * n
        self.edges = [None] * n
        self.edge_ids = None

    def candidates(self, ep, est, i, graph, key, approach=None):
        """The positive arc direction follows the next key even on a return/upstream leg."""
        pos = est.pos[i]
        a, b = ep.sensor.ends[int(est.edge[i])]
        if graph.dist[a, key] < graph.dist[b, key]:
            a, b = b, a
        start, end = graph.points[[a, b]]
        axis = end - start
        u = np.clip((pos - start) @ axis / (axis @ axis), 0., 1.)
        foot = start + u * axis
        # The image matcher can linger on the incoming edge of a bifurcation. Project
        # along the connected route, limiting the reachable arc by the observed displacement.
        # This prevents both a stationary lookahead and jumps to a nearby remote loop.
        def project(ids, prefer_planned):
            points = graph.points[ids]
            segs = np.diff(points, axis=0)
            lengths = np.linalg.norm(segs, axis=1)
            fractions = np.clip(np.einsum('ij,ij->i', pos - points[:-1], segs) /
                                np.maximum(lengths ** 2, 1e-18), 0., 1.)
            feet = points[:-1] + fractions[:, None] * segs
            residuals = np.linalg.norm(pos - feet, axis=1)
            if prefer_planned:
                # Two tubes can overlap at a fork. Use the instructed leg as a prior
                # only when the position fits its lumen AND is reachable on the graph.
                radius = (1 - fractions) * graph.radius[ids[:-1]] + fractions * graph.radius[ids[1:]]
                from_a = u * np.linalg.norm(axis) + graph.dist[a]
                from_b = (1 - u) * np.linalg.norm(axis) + graph.dist[b]
                costs = np.minimum(from_a, from_b)
                reach = np.minimum(costs[ids[:-1]] + fractions * lengths,
                                   costs[ids[1:]] + (1 - fractions) * lengths)
                same_edge = ((ids[:-1] == a) & (ids[1:] == b)) | ((ids[:-1] == b) & (ids[1:] == a))
                allowed = (residuals <= radius) & (same_edge | (reach <= radius + np.linalg.norm(pos - foot) + .65))
            else:
                arcs = np.r_[0., np.cumsum(lengths)[:-1]] + lengths * fractions
                allowed = arcs <= u * lengths[0] + np.linalg.norm(pos - foot) + .65
            distances = np.where(allowed & (lengths > 1e-9), residuals, np.inf)
            j = len(distances) - 1 - np.argmin(distances[::-1])
            if np.isfinite(distances[j]):
                return ids, points, segs, j, feet[j], fractions[j]
            return None

        projection = None
        if approach is not None and approach != key:
            projection = project(np.asarray(graph.path(approach, key), dtype=int), True)
        if projection is None:
            projection = project(np.asarray([a] + graph.path(b, key), dtype=int), False)
        ids, points, segs, j, foot, u = projection
        a, b = ids[j:j + 2]
        self.stations[i] = int(a if u < .5 else b)
        if self.edge_ids is None:
            self.edge_ids = {tuple(sorted(map(int, pair))): e for e, pair in enumerate(ep.sensor.ends)}
        self.edges[i] = self.edge_ids.get(tuple(sorted((a, b))), int(est.edge[i]))
        radius = (1 - u) * graph.radius[a] + u * graph.radius[b]
        previous = self.normals[i]
        seed_normal = ep.env.tree.normals[self.stations[i]] if previous is None else previous
        frame = section_frame(segs[j], seed_normal)
        self.normals[i] = frame[1]
        future = np.vstack([foot, points[j + 1:]])
        radii = np.r_[radius, graph.radius[ids[j + 1:]]]
        forward, r_next, ahead_frame = arc_sample(future, radii, self.stride, frame)
        short, _, _ = arc_sample(future, radii, .5 * self.stride, frame)
        # Retreat only along the connected approach available on this route.
        retreat = foot - min(.5 * self.stride, np.linalg.norm(foot - graph.points[a])) * frame[0]
        lateral = max(0., min(.5 * self.stride, .5 * (r_next - ep.ctl.body)))
        ring = forward + lateral * (RING @ ahead_frame[1:])
        goals = np.vstack([forward, short, retreat, foot, ring, pos])
        radial = (frame[1:] @ (pos - foot)) / max(radius - ep.ctl.body, 1e-6)
        return goals - pos, frame, np.clip(radial, -2., 2.)

    def rule_scores(self, moves, obstacles, peers, dt, d_safe, body_radius):
        # Prefer the full forward centreline goal. Penalise small closest-approach distances
        # to observed obstacles and peers during the movement (linear short-horizon prediction).
        scores = -np.linalg.norm(moves - moves[0], axis=1) / self.stride
        for tracks, clearance in ((obstacles, body_radius + .18), (peers, d_safe)):
            for offset, world_velocity in tracks:
                relative_motion = moves - dt * world_velocity
                denom = np.maximum(np.sum(relative_motion ** 2, axis=1), 1e-12)
                u = np.clip((relative_motion @ offset) / denom, 0., 1.)
                gap = np.linalg.norm(offset - u[:, None] * relative_motion, axis=1)
                scores -= 4. * np.maximum(0., 1. - gap / clearance)
        return scores
