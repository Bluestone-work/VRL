"""Image-derived four-frame state and a direct action-value head for local waypoints."""
import numpy as np
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment


class DirectWaypointInputs:
    # Three normalized goal components, log range, motion/visibility and wall
    # rays, five observed particles, two pooled silhouettes and 12 xyz offsets.
    width = 4 + 18 + 35 + 2*9*9 + 12*3

    def __call__(self, obs, moves, masks, pos, now):
        direction = obs[:3]
        distance = np.linalg.norm(direction)
        goal = np.r_[direction / max(distance, 1.e-5), np.log1p(distance)/4.]
        motion = obs[3:21].copy()
        motion[:3] /= 1.5
        motion[10:] /= 1.6
        particles = obs[21:56].reshape(5,7).copy()
        particles[:,1:4] /= 1.5
        particles[:,4:] /= 1.5
        silhouette = masks.reshape(2,9,9,9,9).mean(axis=(2,4),dtype=np.float32)
        return np.concatenate((goal,motion,particles.ravel(),silhouette.ravel(),moves.ravel())).astype(np.float32)


class NextStageInputs(DirectWaypointInputs):
    """Direct inputs with the next calibrated junction or terminal point."""
    width = DirectWaypointInputs.width + 5

    def __init__(self):
        self.next_goal = np.zeros(3, dtype=np.float32)
        self.next_available = False

    def set_context(self, next_goal, available):
        self.next_goal = np.asarray(next_goal, dtype=np.float32)
        self.next_available = bool(available)

    def __call__(self, obs, moves, masks, pos, now):
        base = super().__call__(obs, moves, masks, pos, now)
        delta = self.next_goal if self.next_available else np.zeros(3, dtype=np.float32)
        distance = np.linalg.norm(delta)
        context = np.r_[delta / max(distance, 1.e-5),
                        np.log1p(distance) / 4., float(self.next_available)]
        return np.concatenate((base, context.astype(np.float32)))


class DirectWaypointQ(nn.Module):
    def __init__(self, input_width=DirectWaypointInputs.width):
        super().__init__()
        self.input_width = input_width
        self.frame = nn.Sequential(nn.Linear(input_width,96), nn.LayerNorm(96),
                                   nn.SiLU(), nn.Linear(96,64), nn.SiLU())
        self.q = nn.Sequential(nn.Linear(4*64,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,12))

    def forward(self, history, mask):
        return self.q(self.frame(history).flatten(1)).masked_fill(~mask, -torch.inf)


# Sample the same camera-frame directions every time. Each projection samples
# three parallel pixel lines to suppress isolated bright pixels and narrow gaps.
def _ray_table():
    i = np.arange(160)
    z = (i + .5) / 80. - 1.
    azimuth = i * (np.pi * (3. - np.sqrt(5.)))
    radial = np.sqrt(1. - z*z)
    directions = np.vstack((np.eye(3), -np.eye(3),
                            np.column_stack((radial*np.cos(azimuth), radial*np.sin(azimuth), z))))
    pixels = []
    radii = np.arange(.12, 1.45, .12)
    for axes in ((0, 1), (0, 2)):
        projected = directions[:, axes]
        normal = projected[:, ::-1].copy()
        normal[:, 0] *= -1.
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.e-6)
        offsets = (projected[:, None, None, :] * radii[None, :, None, None]
                   + normal[:, None, None, :] * np.array([-.08, 0., .08])[None, None, :, None])
        x, y = np.rint(40 + offsets / .04).astype(int).transpose(3, 0, 1, 2)
        pixels.append(y*81 + x)
    return directions, np.stack(pixels)


_RAYS, _PIXELS = _ray_table()
_NEIGHBOURS = _RAYS @ _RAYS.T > np.cos(np.deg2rad(36))


def image_guided_moves(obs, moves, masks, pos, goal):
    """Propose short steps along different corridors visible in both camera views."""
    result = moves.copy()
    # Shape (view, direction, radial sample, cross-section). A usable corridor
    # requires support in both projections from the particle to the sample.
    support = masks.reshape(2, -1)[np.arange(2)[:, None, None, None], _PIXELS]
    open_ray = (support.sum(axis=-1) >= 2).all(axis=0)
    reach = np.logical_and.accumulate(open_ray, axis=1).sum(axis=1)
    axis = obs[:3] / max(np.linalg.norm(obs[:3]), 1.e-8)
    score = reach.astype(float) + .05 * (_RAYS @ axis)
    score[reach < 3] = -np.inf
    selected = []
    for _ in range(8):
        idx = score.argmax()
        if not np.isfinite(score[idx]):
            break
        selected.append(idx)
        score[_NEIGHBOURS[idx]] = -np.inf
    if selected:
        ring = moves[3:11]
        lateral = ring - moves[0]
        # Consistent slot assignment in the moving frame. Unfilled slots keep
        # their original references if fewer than eight directions are visible.
        anchors = lateral / np.maximum(np.linalg.norm(lateral, axis=1, keepdims=True), 1.e-8)
        directions = _RAYS[selected]
        rows, slots = linear_sum_assignment(-(directions @ anchors.T))
        strides = np.minimum(.45, .12 * reach[selected] * .75)
        result[3+slots] = directions[rows] * strides[rows, None]
    return result


DIRECT_ARMS = ('direct', 'next_stage', 'image_candidates', 'next_stage_candidates')
LOOKAHEAD_ARMS = ('next_stage', 'next_stage_candidates')
IMAGE_ARMS = ('image_candidates', 'next_stage_candidates')


def direct_model(arm):
    model = DirectWaypointQ()
    if arm in LOOKAHEAD_ARMS:
        previous = model.frame[0]
        extended = nn.Linear(NextStageInputs.width, previous.out_features)
        with torch.no_grad():
            extended.weight.zero_()
            extended.weight[:, :previous.in_features].copy_(previous.weight)
            extended.bias.copy_(previous.bias)
        model.frame[0] = extended
        model.input_width = NextStageInputs.width
    return model
