"""Local waypoint control using two camera projections and a registered target in mm."""
import numpy as np
from PIL import Image, ImageDraw

from marl.v3.centerline_actions import NAVIGATION_ACTION_IDS, DIAGONALS, RING, section_frame

ACTION_SETS = {12: NAVIGATION_ACTION_IDS, 8: tuple(i for i in NAVIGATION_ACTION_IDS if i not in DIAGONALS)}
SLOTS = 5
# Goal vector, speed, previous command at exposure, measured axes, frame age,
# projected wall rays in each view, then five [visible, offset xyz, relative velocity xyz] slots.
FEATURE_COUNT = 13 + 8 + SLOTS * 7
STRIDE = .7
VIEW_AXES = ((0, 1), (0, 2))
RAYS = np.array(((1, 0), (-1, 0), (0, 1), (0, -1)))
RAY_LENGTH = 1.6


class ProjectedLumen:
    """Simulator camera background: two ideal binary silhouettes, including overlapping tubes.

    Render the static phantom once. The observer gets only eight truncated pixel distances.
    No edge ID, local tube radius, signed 3-D distance or centreline is exported.
    """
    pixel = .04

    def __init__(self, points, edges, radii, start):
        self.images = []
        self.origins = []
        for axes in VIEW_AXES:
            uv = points[:, axes]
            origin = start[list(axes)] - 15.
            size = round(30. / self.pixel)
            im = Image.new('L', (size, size))
            draw = ImageDraw.Draw(im)
            xy = (uv - origin) / self.pixel
            for a, b in edges:
                p, q = xy[a], xy[b]
                r, s = radii[[a, b]] / self.pixel
                margin = max(r, s)
                if (np.maximum(p, q) < -margin).any() or (np.minimum(p, q) > size+margin).any():
                    continue
                vec = q - p
                side = np.array([-vec[1], vec[0]]) / max(np.linalg.norm(vec), 1.e-9)
                draw.polygon([tuple(z) for z in (p+r*side, q+s*side, q-s*side, p-r*side)], fill=1)
                for c, radius in ((p, r), (q, s)):
                    draw.ellipse((*tuple(c-radius), *tuple(c+radius)), fill=1)
            self.images.append(np.asarray(im))
            self.origins.append(origin)

    def local_masks(self, pos):
        """3.2-mm square silhouettes in XY and XZ, centred on the camera position estimate."""
        radius = round(RAY_LENGTH/self.pixel)
        offset = np.arange(-radius, radius+1)
        views = []
        for axes, origin, pixels in zip(VIEW_AXES, self.origins, self.images):
            x,y = np.rint((pos[list(axes)]-origin)/self.pixel).astype(int)
            xx,yy = x+offset, y+offset
            valid = ((xx >= 0) & (xx < pixels.shape[1]))[None,:] & ((yy >= 0) & (yy < pixels.shape[0]))[:,None]
            views.append(pixels[np.ix_(yy.clip(0,pixels.shape[0]-1),xx.clip(0,pixels.shape[1]-1))] & valid)
        return np.stack(views)

    def rays(self, pos):
        samples = np.arange(round(RAY_LENGTH/self.pixel)+1)
        result = []
        for axes, origin, pixels in zip(VIEW_AXES, self.origins, self.images):
            centre = np.rint((pos[list(axes)] - origin)/self.pixel).astype(int)
            pts = centre + RAYS[:, None, :] * samples[None, :, None]
            valid = ((pts >= 0) & (pts < pixels.shape[0])).all(axis=-1)
            x, y = pts.clip(0, pixels.shape[0]-1).transpose(2, 0, 1)
            outside = ~valid | (pixels[y, x] == 0)
            result.extend(np.where(outside.any(axis=1), outside.argmax(axis=1)*self.pixel, RAY_LENGTH))
        return np.asarray(result)


def observation(goal, pos, velocity, previous, measured_axes, age, walls, particles):
    objects = np.zeros((SLOTS, 7))
    for slot, (offset, relv) in zip(objects, sorted(particles, key=lambda t: np.linalg.norm(t[0]))):
        slot[:] = np.r_[1., offset, relv]
    return np.r_[goal-pos, velocity, previous, measured_axes, age, walls, objects.ravel()].astype(np.float32)


def references(delta, normal, size):
    length = np.linalg.norm(delta)
    axis = delta / length if length > 1.e-8 else np.array([1., 0., 0.])
    frame = section_frame(axis, normal)
    advance = min(STRIDE, length) * axis
    offset = min(.35, length/2) * RING @ frame[1:]
    refs = np.vstack([advance, .5*advance, -.35*axis, np.zeros(3), advance + offset, np.zeros(3)])
    return refs[list(ACTION_SETS[size])], frame[1]


def rule_choice(obs, moves):
    return int(rule_scores(obs, moves).argmax())


def rule_scores(obs, moves):
    # Penalize proximity during travel; relative obstacle velocities are converted to world velocities.
    scores = -np.linalg.norm(obs[:3] - moves, axis=1)
    for visible, *values in obs[21:].reshape(SLOTS, 7):
        if not visible:
            continue
        offset, relv = np.split(np.asarray(values), 2)
        delta = moves - .5*(obs[3:6] + relv)
        fraction = np.clip((delta @ offset) / np.maximum((delta**2).sum(1), 1.e-9), 0., 1.)
        gap = np.linalg.norm(offset - fraction[:, None]*delta, axis=1)
        scores -= 4.*np.maximum(.32-gap, 0.)
    for view, axes in enumerate(VIEW_AXES):
        projections = moves[:, axes] @ RAYS.T
        scores -= 2.*np.maximum(projections + .10 - obs[13+4*view:17+4*view], 0.).max(axis=1)
    return scores
