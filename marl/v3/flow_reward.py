"""Training-only preview of near-wall clearance and upstream loss of progress."""
import numpy as np


def current_cost(flow_along, flow_speed, actuator_speed, stage_delta, dt,
                 old_gap, gap, available_radius, particle_risk):
    """The preview horizon equals one local action (0.5 s); gaps and progress are mm."""
    margin = np.minimum(0.55 * np.maximum(available_radius, 1.e-6),
                        np.minimum(0.50, 0.20 + 0.5 * flow_speed))
    closing = np.clip((old_gap - gap) / dt, 0., actuator_speed + flow_speed)
    preview_gap = gap - 0.5 * closing
    wall_risk = np.clip(1. - preview_gap / margin, 0., 1.) ** 2
    adverse = np.clip(-flow_along / actuator_speed, 0., 1.)
    backtrack = np.maximum(-stage_delta, 0.)
    return (2. * dt * wall_risk +
            2. * adverse * backtrack * (1. - np.maximum(wall_risk, particle_risk)))
