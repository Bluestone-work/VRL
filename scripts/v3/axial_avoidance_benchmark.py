"""Repaired Poiseuille-core axial dynamic obstacle benchmark and calibrated baselines.

Fixes three structural artifacts identified in the legacy route-tracer stress test:
1. Hollow-donut radial placement: replaces outer-ring-only slots {0.27, 0.38, 0.50, 0.69}R
   with nested (28 c 48) Poiseuille-core seeding covering axial and para-axial lanes at
   passable lumen segments (R >= 0.50 mm), eliminating the empty r=0 tunnel.
2. Sub-pixel dust scale & optical merging: upgrades debris radius from 0.02 mm to realistic
   50 um micro-thrombus scale (collision center-distance 0.13 mm with 80 um robot cluster),
   paired with a strictly pixel-derived biplane detector supporting faint-debris flux
   calibration, local-peak splitting, and 0.14 mm PSF-merge epipolar recovery.
3. Uncalibrated avoidance baseline: provides a camera-only trajectory-rollout + 2-D
   silhouette Euclidean-distance-transform (EDT) controller calibrated to the true
   0.13 mm collision geometry alongside legacy rules and pure pursuit.
"""

from collections import deque
from dataclasses import replace
from functools import lru_cache
import itertools
import json

import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F

from marl.image_sensing import Estimate
import marl.v3.biplane_lumen as bl_mod
from marl.v3.biplane_lumen import BiplaneLumenCamera, FrameLumen
import marl.v3.scene as scene_mod
from marl.v3.waypoint_dqn import clearance_costs
from scripts.v3 import visual_direct_ppo as vdp


rp, nav, study, previous, old = vdp.rp, vdp.nav, vdp.study, vdp.previous, vdp.old
DEBRIS_RADIUS_MM = 0.05
ROBOT_RADIUS_MM = 0.08
COLLISION_DIST_MM = ROBOT_RADIUS_MM + DEBRIS_RADIUS_MM
DEBRIS_FLUORESCENCE_AMP = 0.28

_ORIG_BASE_CONFIG = scene_mod._base_config
_ORIG_BIPLANE_CAMERA = bl_mod.BiplaneLumenCamera
_ACTIVE = False


def _axial_base_config(task, horizon):
    return replace(_ORIG_BASE_CONFIG(task, horizon), particle_radius_mm=DEBRIS_RADIUS_MM)


class CalibratedBiplaneCamera(BiplaneLumenCamera):
    """Strictly pixel-based biplane camera calibrated for faint 50-um-radius debris."""

    def __init__(self, env, cam, seed):
        super().__init__(env, cam, seed)
        px = cam.pixel_mm
        rb = float(env.config.robot_radius_mm)
        r_deb = float(env.config.particle_radius_mm)

        thresh = cam.k_sigma * cam.read_noise / (2.0 * np.sqrt(np.pi))

        def clipped_flux(radius, amp):
            sig_render = np.hypot(radius / px / 1.5, cam.psf_px)
            sig_smooth = np.hypot(sig_render, 1.2)
            peak_smooth = amp * (sig_render / sig_smooth) ** 2
            return float(2.0 * np.pi * (sig_smooth * px) ** 2 * max(peak_smooth - thresh, 1.0e-6))

        self.debris_amp = DEBRIS_FLUORESCENCE_AMP
        self.robot_flux = clipped_flux(rb, 1.0)
        self.debris_flux = clipped_flux(r_deb, self.debris_amp)
        self.flux_thresh = float(np.sqrt(self.robot_flux * self.debris_flux))

    def _acquire(self):
        env = self.env
        active_idx = np.flatnonzero(env.active)
        positions = env.positions_mm[active_idx]
        is_robot = active_idx < env.num_robots
        pixel = 0.12
        measured = []
        for axes in bl_mod.VIEW_AXES:
            world = env.transport.points[:, list(axes)]
            origin = np.floor(world.min(axis=0) / pixel) * pixel - 2.0
            shape = np.ceil((world.max(axis=0) + 2.0 - origin) / pixel).astype(int)
            img = self.overview_rng.normal(0.15, 0.01, tuple(shape)).astype(np.float32)
            for p, rob in zip(positions, is_robot):
                uv = (p[list(axes)] - origin) / pixel
                lo = np.maximum(np.floor(uv).astype(int) - 4, 0)
                hi = np.minimum(np.ceil(uv).astype(int) + 5, shape)
                if np.any(hi <= lo):
                    continue
                xx = np.arange(lo[0], hi[0]) - uv[0]
                yy = np.arange(lo[1], hi[1]) - uv[1]
                amp = 1.0 if rob else 0.15
                img[lo[0]:hi[0], lo[1]:hi[1]] += amp * np.exp(
                    -(xx[:, None] ** 2 + yy[None, :] ** 2) / 2.0
                )
            measured.append(origin + pixel * np.array(np.unravel_index(img.argmax(), img.shape)))
        xy, xz = measured
        self.track = np.tile(
            np.array([(xy[0] + xz[0]) / 2.0, xy[1], xz[1]]), (env.num_robots, 1)
        )

    def _render(self, centre_uv, axes, prev_pos, pos):
        c = self.cam
        w_px = c.window_px
        px = c.pixel_mm
        img = np.zeros((w_px, w_px))
        origin = centre_uv - w_px * px / 2.0
        env = self.env
        n = env.num_robots
        radii = env.body_radius
        for s in range(c.exposure_steps):
            frac = (s + 0.5) / c.exposure_steps
            interp = prev_pos + (pos - prev_pos) * frac
            uv = (interp[:, axes] - origin) / px
            inside = (
                (uv[:, 0] > -8)
                & (uv[:, 0] < w_px + 8)
                & (uv[:, 1] > -8)
                & (uv[:, 1] < w_px + 8)
                & env.active
            )
            for k in np.flatnonzero(inside):
                sig = np.hypot(radii[k] / px / 1.5, c.psf_px)
                h = int(np.ceil(4.0 * sig))
                amp = 1.0 if k < n else self.debris_amp
                u0, v0 = int(round(uv[k, 0])), int(round(uv[k, 1]))
                a0, a1 = max(u0 - h, 0), min(u0 + h + 1, w_px)
                b0, b1 = max(v0 - h, 0), min(v0 + h + 1, w_px)
                if a0 >= a1 or b0 >= b1:
                    continue
                du = np.arange(a0, a1) - uv[k, 0]
                dv = np.arange(b0, b1) - uv[k, 1]
                img[a0:a1, b0:b1] += (
                    (amp / c.exposure_steps)
                    * np.exp(-du[:, None] ** 2 / (2.0 * sig ** 2))
                    * np.exp(-dv[None, :] ** 2 / (2.0 * sig ** 2))
                )
        img += self._background(origin, axes)
        img += (
            self.rng.normal(0.0, c.read_noise, img.shape)
            + self.rng.normal(0.0, 1.0, img.shape)
            * np.sqrt(np.maximum(img, 0.0))
            * c.shot_noise
        )
        frame = (img, origin)
        self.capture.append(frame)
        return frame

    def _detect(self, img, origin):
        c = self.cam
        fg = ndimage.gaussian_filter(img - c.background, 1.2)
        thresh = c.k_sigma * c.read_noise / (2.0 * np.sqrt(np.pi))
        mask = fg > thresh
        lab, _ = ndimage.label(mask)
        out = []
        for j, sl in enumerate(ndimage.find_objects(lab), 1):
            sub_mask = lab[sl] == j
            area = int(sub_mask.sum())
            if area < c.min_area_px:
                continue
            sub_fg = np.maximum(fg[sl], 1.0e-9)
            peaks = (
                np.argwhere(
                    sub_mask
                    & (sub_fg == ndimage.maximum_filter(sub_fg, size=9))
                    & (sub_fg > 0.10)
                )
                if area >= 90
                else ()
            )
            if len(peaks) <= 1:
                ii, jj = np.nonzero(sub_mask)
                w = sub_fg[ii, jj]
                u = float((ii * w).sum() / w.sum()) + sl[0].start
                v = float((jj * w).sum() / w.sum()) + sl[1].start
                out.append((
                    origin + np.array([u, v]) * c.pixel_mm,
                    area,
                    float(w.sum()) * c.pixel_mm ** 2,
                ))
            else:
                ii, jj = np.nonzero(sub_mask)
                pts = np.column_stack((ii, jj))
                p_h = sub_fg[peaks[:, 0], peaks[:, 1]]
                sig_est = np.where(p_h > 0.32, 3.2, 1.8)[None, :]
                d2 = (
                    (pts[:, None, 0] - peaks[None, :, 0]) ** 2
                    + (pts[:, None, 1] - peaks[None, :, 1]) ** 2
                ) / (sig_est ** 2)
                owner = np.argmin(d2, axis=1)
                for p_idx in range(len(peaks)):
                    sel = owner == p_idx
                    cnt = int(sel.sum())
                    if cnt >= c.min_area_px:
                        pi, pj = ii[sel], jj[sel]
                        w = sub_fg[pi, pj]
                        u = float((pi * w).sum() / w.sum()) + sl[0].start
                        v = float((pj * w).sum() / w.sum()) + sl[1].start
                        out.append((
                            origin + np.array([u, v]) * c.pixel_mm,
                            cnt,
                            float(w.sum()) * c.pixel_mm ** 2,
                        ))
        return out

    def _observe_frame(self):
        if self.track is None:
            self._acquire()
        self.capture = []
        env = self.env
        n = env.num_robots
        g = self._gap
        truth = env.positions_mm.astype(np.float64).copy()
        if not hasattr(self, '_prev_truth'):
            self._prev_truth = truth.copy()
        pred = self.track + self.track_vel * self.dt * g
        cl_est = pred.copy()
        parts_world = [[] for _ in range(n)]
        live = [i for i in range(n) if env.active[i]]
        views = (((0, 1), [0, 1]), ((0, 2), [0, 2]))
        per_view = []
        for axes, rax in views:
            blobs, small = [], []
            for i in live:
                img, o = self._render(pred[i][list(axes)], rax, self._prev_truth, truth)
                for q, a, fl in self._detect(img, o):
                    if self._is_cluster(a, fl):
                        blobs.append((q, a, fl))
                    else:
                        small.append((q, a, fl))
            uniq, uniq_meta = [], []
            for q, a, fl in blobs:
                if all(np.linalg.norm(q - u) > 0.05 for u in uniq):
                    uniq.append(q)
                    uniq_meta.append((q, a, fl))
            uniq_small = []
            for q, a, fl in small:
                if all(np.linalg.norm(q - u[0]) > 0.05 for u in uniq_small):
                    uniq_small.append((q, a, fl))
            per_view.append((axes, uniq, uniq_meta, uniq_small))

        (_, big_a, meta_a, sa), (_, big_b, meta_b, sb) = per_view
        tol = 2.0 * self.cam.pair_tol_mm
        hyps = [
            (ia, ib, np.array([(a[0] + b[0]) / 2.0, a[1], b[1]]))
            for ia, a in enumerate(big_a)
            for ib, b in enumerate(big_b)
            if abs(a[0] - b[0]) < tol
        ]
        if not hasattr(self, 'shared'):
            self.shared = np.zeros(n, int)
        gate = {i: 0.4 + 0.2 * self.lost[i] + (0.6 if self.shared[i] > 0 else 0.0) for i in live}
        opts = {
            i: [None] + [h for h in hyps if np.linalg.norm(h[2] - pred[i]) < gate[i]]
            for i in live
        }
        merged = lambda i, j, ax: np.linalg.norm(pred[i][ax] - pred[j][ax]) < 0.2
        best, choice = np.inf, {}
        for combo in itertools.product(*(opts[i] for i in live)):
            ok = True
            for (i, hi), (j, hj) in itertools.combinations(zip(live, combo), 2):
                if hi is None or hj is None:
                    continue
                if (hi[0] == hj[0] and not merged(i, j, [0, 1])) or (
                    hi[1] == hj[1] and not merged(i, j, [0, 2])
                ):
                    ok = False
                    break
            if not ok:
                continue
            cost = sum(
                1.0 if h is None else np.linalg.norm(h[2] - pred[i])
                for i, h in zip(live, combo)
            )
            used = [h[:2] for h in combo if h is not None]
            cost += 0.3 * (len(used) - len({u[0] for u in used})) + 0.3 * (
                len(used) - len({u[1] for u in used})
            )
            if cost < best:
                best, choice = cost, dict(zip(live, combo))

        self.shared = np.maximum(self.shared - 1, 0)
        frozen = np.zeros((n, 3), bool)
        used_a = {hi[0] for hi in choice.values() if hi is not None}
        used_b = {hi[1] for hi in choice.values() if hi is not None}
        hit = np.zeros((n, 2), bool)
        rob_flux_a = np.zeros(n, dtype=np.float64)
        rob_flux_b = np.zeros(n, dtype=np.float64)
        for i in live:
            if choice.get(i) is not None:
                ia_sel, ib_sel, p3 = choice[i]
                cl_est[i] = p3
                hit[i] = True
                rob_flux_a[i] = meta_a[ia_sel][2]
                rob_flux_b[i] = meta_b[ib_sel][2]
                continue
            for v, (axes, uniq, umeta, _us) in enumerate(per_view):
                ax = list(axes)
                d = [np.linalg.norm(q - pred[i][ax]) for q in uniq]
                if d and min(d) < gate[i]:
                    k_min = int(np.argmin(d))
                    q = uniq[k_min]
                    hit[i, v] = True
                    if v == 0:
                        used_a.add(k_min)
                        rob_flux_a[i] = umeta[k_min][2]
                    else:
                        used_b.add(k_min)
                        rob_flux_b[i] = umeta[k_min][2]
                    cl_est[i, ax[1]] = q[1]
                    cl_est[i, 0] = (
                        q[0] if not hit[i, 0] or v == 0 else 0.5 * (cl_est[i, 0] + q[0])
                    )
        for i in live:
            self.lost[i] = 0 if hit[i].all() else self.lost[i] + 1

        sa_all = list(sa) + [meta_a[ia] for ia in range(len(big_a)) if ia not in used_a]
        sb_all = list(sb) + [meta_b[ib] for ib in range(len(big_b)) if ib not in used_b]
        pts_3d = []
        matched_a, matched_b = set(), set()
        for ia, (xy, _aa, _fa) in enumerate(sa_all):
            for ib, (xz, _ab, _fb) in enumerate(sb_all):
                if abs(xy[0] - xz[0]) < self.cam.pair_tol_mm:
                    p = np.array([(xy[0] + xz[0]) / 2.0, xy[1], xz[1]])
                    matched_a.add(ia)
                    matched_b.add(ib)
                    if all(np.linalg.norm(p - q) > 0.07 for q in pts_3d):
                        pts_3d.append(p)

        # Flux-conserved PSF-merge epipolar recovery: only recover an occluded depth coordinate
        # when the occluding view's robot spot exhibits excess integrated brightness (>= +0.55x debris flux).
        merge_flux_min = self.robot_flux + 0.55 * self.debris_flux
        for i in live:
            rx, ry, rz = cl_est[i]
            if rob_flux_b[i] >= merge_flux_min:
                for ia, (xy, aa, fa) in enumerate(sa_all):
                    if (
                        ia not in matched_a
                        and aa >= 16
                        and fa >= 4.5e-4
                        and abs(xy[0] - rx) <= 0.14
                        and 0.15 < np.linalg.norm(xy - [rx, ry]) < 1.45
                    ):
                        p = np.array([xy[0], xy[1], rz])
                        if all(np.linalg.norm(p - q) > 0.07 for q in pts_3d):
                            pts_3d.append(p)
            if rob_flux_a[i] >= merge_flux_min:
                for ib, (xz, ab, fb) in enumerate(sb_all):
                    if (
                        ib not in matched_b
                        and ab >= 16
                        and fb >= 4.5e-4
                        and abs(xz[0] - rx) <= 0.14
                        and 0.15 < np.linalg.norm(xz - [rx, rz]) < 1.45
                    ):
                        p = np.array([xz[0], ry, xz[1]])
                        if all(np.linalg.norm(p - q) > 0.07 for q in pts_3d):
                            pts_3d.append(p)

        for i in live:
            parts_world[i] = [
                q for q in pts_3d if np.linalg.norm(q - pred[i]) < self.cfg.particle_radius_mm + 0.2
            ]
        self._prev_truth = truth.copy()
        seen = np.stack((hit.any(1), hit[:, 0], hit[:, 1]), 1) & ~frozen
        self.track_vel = np.where(
            seen,
            (cl_est - self.track) / (self.dt * g),
            np.where(frozen, self.track_vel, 0.5 * self.track_vel),
        )
        cl_est = np.where(seen, cl_est, self.track + self.track_vel * self.dt * g)
        self.track = cl_est.copy()
        self.frames_buf.append((
            cl_est.copy(), parts_world, self.crops, float(env.elapsed_s), seen.copy()
        ))
        meas, parts_world, self.crops, frame_time, measured_axes = self.frames_buf[
            max(len(self.frames_buf) - 1 - self.cfg.latency_steps, 0)
        ]
        if len(self.frames_buf) > self.cfg.latency_steps + 2:
            self.frames_buf.pop(0)

        pos = meas.copy()
        active = env.active[:n].copy()
        vel = np.zeros_like(pos) if self.prev_pos is None else (pos - self.prev_pos) / (self.dt * g)
        parts = []
        for i in range(n):
            p_i = np.array([
                p for p in parts_world[i] if np.linalg.norm(p - pos[i]) < self.cfg.particle_radius_mm
            ]).reshape(-1, 3)
            prev = self.prev_particles[i]
            out = []
            used_prev = set()
            if len(prev) and len(p_i):
                dmat = np.linalg.norm(p_i[:, None, :] - prev[None, :, :], axis=2)
                pairs = sorted(
                    (float(dmat[r_i, c_i]), r_i, c_i)
                    for r_i in range(len(p_i))
                    for c_i in range(len(prev))
                    if dmat[r_i, c_i] < 0.15 * g
                )
                matched_v = {}
                for _dist_m, r_i, c_i in pairs:
                    if r_i not in matched_v and c_i not in used_prev:
                        matched_v[r_i] = (p_i[r_i] - prev[c_i]) / (self.dt * g)
                        used_prev.add(c_i)
            else:
                matched_v = {}
            for r_i, q in enumerate(p_i):
                v_p = matched_v.get(r_i, np.zeros(3))
                out.append((q - pos[i], v_p - vel[i]))
            self.prev_particles[i] = p_i
            parts.append(out)
        self.prev_pos = pos.copy()
        est = Estimate(
            pos=pos,
            vel=vel,
            edge=None,
            station=None,
            active=active,
            particles=parts,
            peers_rel=np.zeros((n, n, 3)),
            peers_vis=np.zeros((n, n), bool),
            clot_alive=env.masses > 0,
        )
        est.measured_axes = measured_axes
        est.frame_time_s = frame_time
        assert len(self.capture) == 2
        self.acquisitions[float(self.env.elapsed_s)] = FrameLumen(
            self.capture, self.cam.pixel_mm, self.cam.background - self.contrast / 2.0
        )
        while len(self.acquisitions) > self.cfg.latency_steps + 2:
            self.acquisitions.popitem(last=False)
        return est


def activate_axial_benchmark():
    global _ACTIVE
    if not _ACTIVE:
        scene_mod._base_config = _axial_base_config
        bl_mod.BiplaneLumenCamera = CalibratedBiplaneCamera
        nav.scene_graph.cache_clear()
        _ACTIVE = True


def deactivate_axial_benchmark():
    global _ACTIVE
    if _ACTIVE:
        scene_mod._base_config = _ORIG_BASE_CONFIG
        bl_mod.BiplaneLumenCamera = _ORIG_BIPLANE_CAMERA
        nav.scene_graph.cache_clear()
        _ACTIVE = False


def build_core_particles(scene, row, cluster):
    """Nested (28 c 48) Poiseuille-core obstacle layout covering axial and para-axial lanes."""
    points = scene.geometry[row['paths'][cluster]]
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 0]]
    steps = np.diff(points, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    arc = np.r_[0.0, np.cumsum(lengths)]
    scale = min(1.0, arc[-1] / 10.0)
    starts = scene.geometry[row['starts']]
    probe = scene.probe
    pr = probe.config.particle_radius_mm
    rr = probe.config.robot_radius_mm
    transport = probe.transport

    rng = np.random.default_rng([
        scene.task.seed, int(row['starts'][cluster]), int(row['targets'][cluster]), 20261205
    ])
    s_samples = np.linspace(2.4 * scale, max(2.7 * scale, arc[-1] - 1.8 * scale), 100)
    passable_s = []
    for s in s_samples:
        j = min(max(int(np.searchsorted(arc, s, side='right') - 1), 0), len(steps) - 1)
        pt = points[j] + (steps[j] / lengths[j]) * (s - arc[j])
        _, lum, _, _ = transport.coordinates(pt[None], transport.nearest_edges(pt[None]), probe.solution)
        if lum[0] >= 0.52 and np.linalg.norm(starts - pt, axis=1).min() > 1.4:
            passable_s.append(float(s))

    if len(passable_s) >= 10:
        idx_pick = np.linspace(0, len(passable_s) - 1, 10).round().astype(int)
        centres = np.array([passable_s[k] for k in idx_pick])
    else:
        centres = np.linspace(2.8 * scale, max(3.0 * scale, arc[-1] - 2.0 * scale), 10)

    r0_pool = (0.03, 0.17, 0.25, 0.05, 0.20, 0.28, 0.04, 0.18, 0.26, 0.16)
    r2_pool = (0.22, 0.06, 0.19, 0.26, 0.15, 0.04, 0.24, 0.29, 0.16, 0.22)
    r1_pool = (0.19, 0.26, 0.04, 0.21, 0.05, 0.24, 0.20, 0.04, 0.27, 0.05)
    r3_pool = (0.30, 0.22, 0.28, 0.18, 0.32, 0.21, 0.28, 0.24, 0.19, 0.30)
    perm = rng.permutation(10)

    added = np.empty((10, 4, 3), dtype=np.float64)
    placed = list(scene.particles)
    # Place (0, 2) before (1, 3) so the 28-obstacle layout is an exact subset of the 48-obstacle layout.
    for slot_pair in ((0, 2), (1, 3)):
        for group, centre in enumerate(centres):
            gp = int(perm[group])
            base_ang = group * 2.399963 + float(rng.uniform(0.0, 0.5))
            slot_r = (r0_pool[gp], r1_pool[gp], r2_pool[gp], r3_pool[gp])
            slot_off = (-0.44, -0.14, 0.16, 0.46)
            slot_ang = (0.0, 2.2, 0.9, -2.0)
            for slot in slot_pair:
                offset, target_r = slot_off[slot], slot_r[slot]
                for attempt in range(90):
                    longitudinal = 0.0 if attempt == 0 else ((attempt - 1) // 6 - 7) * 0.16
                    s = np.clip(
                        centre + (offset + longitudinal) * scale,
                        0.8 * scale,
                        max(0.9 * scale, arc[-1] - 0.8 * scale),
                    )
                    j = min(max(int(np.searchsorted(arc, s, side='right') - 1), 0), len(steps) - 1)
                    direction = steps[j] / lengths[j]
                    axis = points[j] + direction * (s - arc[j])
                    normal = np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))])
                    normal /= np.linalg.norm(normal)
                    other = np.cross(direction, normal)
                    edge = transport.nearest_edges(axis[None])
                    _, lumen, _, _ = transport.coordinates(axis[None], edge, probe.solution)
                    if lumen[0] < 0.50 and attempt < 60:
                        continue
                    r_actual = (
                        min(target_r, 0.58 * (lumen[0] - pr))
                        if lumen[0] >= 0.50
                        else max(0.0, lumen[0] - pr - 0.03)
                    )
                    angle = (
                        base_ang
                        + slot_ang[slot]
                        + (0.0 if attempt < 12 else ((attempt % 6) - 2.5) * 0.35)
                    )
                    position = axis + r_actual * (np.cos(angle) * normal + np.sin(angle) * other)
                    edge = transport.nearest_edges(position[None])
                    _, radius, radial, _ = transport.coordinates(position[None], edge, probe.solution)
                    min_sep = 0.38 if attempt < 48 else 2.05 * pr
                    start_sep = rr + pr + (0.45 * scale if attempt < 60 else 0.01)
                    wall_pad = 0.01 if attempt < 60 else 1.0e-5
                    if (
                        radius[0] > radial[0] + pr + wall_pad
                        and np.linalg.norm(starts - position, axis=1).min() > start_sep
                        and np.linalg.norm(np.asarray(placed) - position, axis=1).min() > min_sep
                    ):
                        added[group, slot] = position
                        placed.append(position)
                        break
                else:
                    # Fallback for ultra-short/ultra-thin routes whose local path is saturated:
                    # place remaining tracer in a valid nearby lumen branch deterministically.
                    edge_weights = transport.length / transport.length.sum()
                    for _fb in range(1000):
                        e_idx = int(rng.choice(len(transport.ends), p=edge_weights))
                        t_val = float(rng.uniform(0.05, 0.95))
                        lum_e = float(
                            probe.solution['radius_mm'][transport.ends[e_idx]] @ np.array([1.0 - t_val, t_val])
                        )
                        if lum_e <= pr + 0.01:
                            continue
                        d_e = transport.direction[e_idx]
                        n_e = np.cross(d_e, np.eye(3)[np.argmin(np.abs(d_e))])
                        n_e /= np.linalg.norm(n_e)
                        b_e = np.cross(d_e, n_e)
                        th_e = float(rng.uniform(0.0, 2.0 * np.pi))
                        off_e = (lum_e - pr) * float(np.sqrt(rng.uniform())) * 0.65
                        pos_e = (
                            transport.a[e_idx]
                            + t_val * transport.ab[e_idx]
                            + off_e * (np.cos(th_e) * n_e + np.sin(th_e) * b_e)
                        )
                        ne_chk = transport.nearest_edges(pos_e[None])
                        _, rad_chk, rdist_chk, _ = transport.coordinates(pos_e[None], ne_chk, probe.solution)
                        if (
                            rad_chk[0] > rdist_chk[0] + pr + 1.0e-5
                            and np.linalg.norm(starts - pos_e, axis=1).min() > rr + pr + 0.01
                            and np.linalg.norm(np.asarray(placed) - pos_e, axis=1).min() > 2.05 * pr
                        ):
                            added[group, slot] = pos_e
                            placed.append(pos_e)
                            break
                    else:
                        raise ValueError(f"Cannot place core particle on route {row['id']}")
    return added


def axial_scenario(case, split, count):
    activate_axial_benchmark()
    index = case['index']
    row, team, flow = rp.exp.nav.random_route(index, split)
    cluster = int(team[-1])
    rp.prior.old.checked([dict(
        index=index,
        scene_seed=row['task']['seed'],
        anatomy=row['task']['anatomy'],
        start=row['starts'][cluster],
        target=row['targets'][cluster],
        flow=flow,
    )], [case])
    scene, _ = nav.scene_graph(json.dumps(row['task'], sort_keys=True))
    row = dict(row, base=scene.base_task_hash)
    if count == 8:
        return row, team, flow
    added = build_core_particles(scene, row, cluster)
    task = dict(row['task'], obstacles=count)
    challenge, _ = nav.scene_graph(json.dumps(task, sort_keys=True))
    selected = added[:, ::2] if count == 28 else added
    layout = np.concatenate((scene.particles, selected.reshape(-1, 3)))
    if len(layout) != count or not np.array_equal(scene.geometry, challenge.geometry):
        raise ValueError(f'Changed route geometry for {index}')
    return dict(row, task=task, base=challenge.base_task_hash, challenge_particles_mm=layout), team, flow


class AxialVisualCameraState:
    """Symmetry-preserving camera state with latency-compensated coasted particle memory."""

    def __init__(self):
        self.coarse_frames = deque(maxlen=vdp.HISTORY)
        self.state_frames = deque(maxlen=vdp.HISTORY)
        self.drift = np.zeros(3, dtype=np.float32)
        self.prev_pos = None
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.goal = None
        self.stall = 0
        self.coasted = []  # [(rel_offset_prev, p_vel_prev, ttl)] in camera coordinates

    def record_action(self, move):
        self.prev_action = np.asarray(move, dtype=np.float32).copy()

    def observe(self, obs, masks, pos, goal):
        raw = np.asarray(obs[:previous.FEATURE_COUNT], dtype=np.float32)
        pos64 = np.asarray(pos, dtype=np.float64)
        goal64 = np.asarray(goal, dtype=np.float64)
        masks_u8 = np.asarray(masks, dtype=np.uint8)

        valid = bool(raw[9:12].all())
        vel_raw = raw[3:6]
        cmd_raw = raw[6:9]
        age = float(np.clip(raw[12], 0.0, 0.30))
        inst = np.clip(vel_raw - previous.SPEED * cmd_raw, -1.5, 1.5) if valid else np.zeros(3, np.float32)
        if valid:
            self.drift = 0.72 * self.drift + 0.28 * inst
        else:
            self.drift *= 0.93

        goal_vec = raw[:3]
        dist = float(np.linalg.norm(goal_vec))
        g_dir = goal_vec / max(dist, 1.0e-6)

        new_goal = self.goal is None or not np.allclose(self.goal, goal64, atol=1.0e-5, rtol=0.0)
        if new_goal:
            self.goal = goal64.copy()

        step_disp = (
            np.zeros(3, dtype=np.float32)
            if self.prev_pos is None
            else (pos64 - self.prev_pos).astype(np.float32)
        )
        if self.prev_pos is not None and valid:
            self.stall = self.stall + 1 if float(np.linalg.norm(step_disp)) < 0.08 else 0
        elif self.prev_pos is None:
            self.stall = 0
        self.prev_pos = pos64.copy()

        vectors = np.concatenate((
            g_dir,
            np.clip(vel_raw / previous.SPEED, -3.0, 3.0),
            np.clip(cmd_raw, -1.5, 1.5),
            np.clip(self.drift / previous.SPEED, -2.0, 2.0),
            np.clip(inst / previous.SPEED, -2.0, 2.0),
            np.clip(step_disp / vdp.MAX_OFFSET_MM, -2.5, 2.5),
            np.clip(self.prev_action / vdp.MAX_OFFSET_MM, -1.5, 1.5),
        )).astype(np.float32)

        measured_axes = np.clip(raw[9:12], 0.0, 1.0).astype(np.float32)
        rays = np.clip(raw[13:21] / 1.6, 0.0, 1.0).astype(np.float32)
        reach = vdp.corridor_reach(masks_u8)
        scalars = np.array([
            np.log1p(dist) / 4.0,
            min(dist, 2.0) / 2.0,
            float(valid),
            age,
            float(new_goal),
            min(self.stall / 6.0, 1.0),
        ], dtype=np.float32)

        live_tracks = []
        for slot in raw[21:56].reshape(vdp.N_PARTICLES, 7):
            if slot[0] > 0.0:
                rel_v = slot[4:7]
                p_vel = vel_raw + rel_v
                # Latency-compensated relative offset at the current decision instant.
                offset_now = slot[1:4] + age * rel_v
                live_tracks.append((offset_now.astype(np.float32), p_vel.astype(np.float32), 2))

        for prev_off, prev_pvel, ttl in self.coasted:
            if ttl > 0 and len(live_tracks) < vdp.N_PARTICLES:
                pred_off = (prev_off + vdp.PERIOD * prev_pvel - step_disp).astype(np.float32)
                if float(np.linalg.norm(pred_off)) < 1.15 and all(
                    float(np.linalg.norm(pred_off - cur[0])) > 0.18 for cur in live_tracks
                ):
                    live_tracks.append((pred_off, prev_pvel, ttl - 1))

        live_tracks.sort(key=lambda item: float(np.linalg.norm(item[0])))
        live_tracks = live_tracks[:vdp.N_PARTICLES]
        self.coasted = live_tracks

        particles = np.zeros((vdp.N_PARTICLES, vdp.PARTICLE_DIM), dtype=np.float32)
        for idx, (offset_now, p_vel, _ttl) in enumerate(live_tracks):
            fut = offset_now + vdp.PERIOD * (p_vel - vel_raw)
            p_dist = float(np.linalg.norm(offset_now))
            rel_v = p_vel - vel_raw
            closing = -float(offset_now @ rel_v) / (max(p_dist, 1.0e-4) * previous.SPEED)
            particles[idx, 0:3] = np.clip(offset_now, -3.0, 3.0)
            particles[idx, 3:6] = np.clip(p_vel / previous.SPEED, -3.0, 3.0)
            particles[idx, 6:9] = np.clip(fut, -3.0, 3.0)
            particles[idx, 9] = 1.0
            particles[idx, 10] = min(p_dist, 3.0) / 3.0
            particles[idx, 11] = float(np.clip(closing, -2.5, 2.5))

        frame = np.concatenate((vectors, measured_axes, rays, reach, scalars, particles.ravel()))
        if frame.shape != (vdp.FRAME_DIM,) or not np.isfinite(frame).all():
            raise ValueError(f'Invalid axial camera state frame: {frame.shape}')

        coarse_u8 = masks_u8.reshape(2, 27, 3, 27, 3).sum(axis=(2, 4), dtype=np.uint8)
        fine_u8 = (masks_u8[:, 27:54, 27:54] * 9).astype(np.uint8)

        self.coarse_frames.append(coarse_u8)
        self.state_frames.append(frame)
        c_hist = [self.coarse_frames[0]] * (vdp.HISTORY - len(self.coarse_frames)) + list(self.coarse_frames)
        s_hist = [self.state_frames[0]] * (vdp.HISTORY - len(self.state_frames)) + list(self.state_frames)
        image_u8 = np.concatenate((*c_hist, fine_u8), axis=0)
        state_seq = np.stack(s_hist, axis=0)
        return image_u8, state_seq


class CalibratedTrajectoryAvoidance:
    """Camera-only trajectory-rollout + 2-D silhouette EDT obstacle avoidance baseline."""

    def __init__(
        self,
        base_ctrl=None,
        *,
        rings=(0.14, 0.24, 0.36),
        fwds=(0.40, 0.82),
        p_margin=0.25,
        hard_gap=0.165,
        n_angles=12,
        rot_deg=0.0,
    ):
        self.base_ctrl = base_ctrl
        self.rings = rings
        self.fwds = fwds
        self.p_margin = p_margin
        self.hard_gap = hard_gap
        self.n_angles = n_angles
        self.rot_rad = float(np.deg2rad(rot_deg))
        self.drift = np.zeros(3, dtype=np.float64)
        self.memory = []
        self.normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def __call__(self, obs, masks, pos, goal):
        speed = previous.SPEED
        dt = 0.10
        age = float(np.clip(obs[12], 0.0, 0.30))
        valid = bool(obs[9:12].all())
        vel = np.asarray(obs[3:6], dtype=np.float64)
        if valid:
            self.drift = 0.75 * self.drift + 0.25 * np.clip(vel - speed * obs[6:9], -1.5, 1.5)

        r_now = pos + age * vel
        tracks = []
        for slot in obs[21:56].reshape(5, 7):
            if slot[0] > 0:
                p_vel = vel + slot[4:7]
                p_now = pos + slot[1:4] + age * p_vel
                tracks.append((p_now, p_vel, 3))
        for m_pos, m_vel, ttl in self.memory:
            if ttl > 0:
                pred_m = m_pos + 0.50 * m_vel
                if all(np.linalg.norm(pred_m - c[0]) > 0.18 for c in tracks):
                    if np.linalg.norm(pred_m - r_now) < 1.05:
                        tracks.append((pred_m, m_vel, ttl - 1))
        self.memory = tracks

        if self.base_ctrl is not None:
            nom_move = np.asarray(self.base_ctrl(obs, masks, pos, goal), dtype=np.float64)
            stride = float(np.linalg.norm(nom_move))
            axis = (
                nom_move / max(stride, 1.0e-8)
                if stride > 1.0e-4
                else (goal - pos) / max(float(np.linalg.norm(goal - pos)), 1.0e-8)
            )
        else:
            delta = goal - pos
            dist = float(np.linalg.norm(delta))
            axis = delta / max(dist, 1.0e-8)
            stride = min(0.70, dist)
            nom_move = stride * axis

        if not tracks or min(np.linalg.norm(t[0] - r_now) for t in tracks) > 1.30:
            return rp.cam.limited(nom_move, vdp.MAX_OFFSET_MM * 0.95).astype(np.float32)

        lat = self.normal - axis * (self.normal @ axis)
        if np.linalg.norm(lat) < 0.15:
            perp = np.eye(3)[np.argmin(np.abs(axis))]
            lat = perp - axis * (axis @ perp)
        lat /= np.linalg.norm(lat)
        self.normal = lat
        bino = np.cross(axis, lat)

        angles = np.arange(self.n_angles) * (2.0 * np.pi / self.n_angles) + self.rot_rad
        dirs_lat = np.cos(angles)[:, None] * lat + np.sin(angles)[:, None] * bino
        cands = [nom_move, 0.50 * nom_move, 0.20 * nom_move, np.zeros(3), -0.20 * axis]
        for r_ring in self.rings:
            for fwd_s in self.fwds:
                for d_l in dirs_lat:
                    cands.append(fwd_s * nom_move + r_ring * d_l)
        cands = np.asarray(cands, dtype=np.float64)

        refs = pos[None, :] + cands
        sim_r = np.broadcast_to(r_now, refs.shape).copy()
        sim_v = np.broadcast_to(vel, refs.shape).copy()
        traj = np.empty((11, len(cands), 3), dtype=np.float64)
        traj[0] = sim_r
        for k in range(5):
            u = 4.0 * (refs - sim_r) - 0.15 * sim_v
            u = u / np.maximum(1.0, np.linalg.norm(u, axis=1, keepdims=True))
            sim_v = speed * u + self.drift[None, :]
            sim_r = sim_r + dt * sim_v
            traj[k + 1] = sim_r
        refs2 = sim_r + 0.60 * nom_move[None, :]
        for k in range(5, 10):
            u = 4.0 * (refs2 - sim_r) - 0.15 * sim_v
            u = u / np.maximum(1.0, np.linalg.norm(u, axis=1, keepdims=True))
            sim_v = speed * u + self.drift[None, :]
            sim_r = sim_r + dt * sim_v
            traj[k + 1] = sim_r

        disp05 = traj[5] - pos[None, :]
        prog = disp05 @ axis
        lat_mag = np.linalg.norm(disp05 - prog[:, None] * axis[None, :], axis=1)

        masks_b = np.asarray(masks, dtype=bool)
        edt_xy = ndimage.distance_transform_edt(masks_b[0]) * 0.04
        edt_xz = ndimage.distance_transform_edt(masks_b[1]) * 0.04
        r_local = max(0.25, min(float(edt_xy[28:53, 28:53].max()), float(edt_xz[28:53, 28:53].max())))
        wall_pen = np.zeros(len(cands))
        for step_k in (2, 4, 5):
            d_k = traj[step_k] - pos[None, :]
            ix = np.rint(40.0 + d_k[:, 0] / 0.04).astype(int).clip(0, 80)
            iy = np.rint(40.0 + d_k[:, 1] / 0.04).astype(int).clip(0, 80)
            iz = np.rint(40.0 + d_k[:, 2] / 0.04).astype(int).clip(0, 80)
            c_xy = edt_xy[iy, ix]
            c_xz = edt_xz[iz, ix]
            u_xy = np.clip(1.0 - c_xy / r_local, 0.0, 1.5)
            u_xz = np.clip(1.0 - c_xz / r_local, 0.0, 1.5)
            circ_clear = (
                np.minimum(np.minimum(c_xy, c_xz), r_local * (1.0 - np.hypot(u_xy, u_xz)))
                - ROBOT_RADIUS_MM
            )
            wall_pen += (
                np.maximum(0.0, 0.15 - circ_clear) * 22.0
                + np.where(circ_clear < 0.05, 40.0, 0.0)
            )

        t10 = np.arange(11, dtype=np.float64) * 0.10
        min_gap05 = np.full(len(cands), 2.0)
        min_gap10 = np.full(len(cands), 2.0)
        for p_now, p_vel, _ in tracks:
            p_traj = p_now[None, None, :] + t10[:, None, None] * p_vel[None, None, :]
            gaps = np.linalg.norm(traj - p_traj, axis=2)
            mid_gaps = np.linalg.norm(
                0.5 * (traj[:-1] + traj[1:]) - 0.5 * (p_traj[:-1] + p_traj[1:]), axis=2
            )
            min_gap05 = np.minimum(min_gap05, np.minimum(gaps[:6].min(axis=0), mid_gaps[:5].min(axis=0)))
            min_gap10 = np.minimum(min_gap10, np.minimum(gaps[6:].min(axis=0), mid_gaps[5:].min(axis=0)))

        part_pen = (
            np.maximum(0.0, self.p_margin - min_gap05) * 32.0
            + np.where(min_gap05 < self.hard_gap, 45.0, 0.0)
            + np.maximum(0.0, (self.p_margin - 0.03) - min_gap10) * 16.0
        )
        scores = prog - wall_pen - part_pen - 0.05 * lat_mag
        return rp.cam.limited(cands[int(scores.argmax())], vdp.MAX_OFFSET_MM * 0.95).astype(np.float32)


TEACHER_PROFILES = (
    dict(rings=(0.14, 0.24, 0.36), fwds=(0.40, 0.82), p_margin=0.25, hard_gap=0.165, n_angles=12, rot_deg=0.0),
    dict(rings=(0.20, 0.36, 0.52), fwds=(0.25, 0.65, 0.90), p_margin=0.27, hard_gap=0.175, n_angles=16, rot_deg=11.25),
    dict(rings=(0.12, 0.20, 0.30, 0.44), fwds=(0.15, 0.50, 0.80), p_margin=0.25, hard_gap=0.165, n_angles=16, rot_deg=5.0),
)

AXIAL_MODES = 8
_CUBE_DIRS_T = torch.from_numpy(vdp.CUBE_DIRS.astype(np.float32))


class RelationalStreamBranch(nn.Module):
    """Multi-scale biplane CNN + 4-head ego-relational PointNet + temporal fusion trunk."""

    def __init__(self, feat_dim=224):
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(vdp.IMAGE_CHANNELS, 32, kernel_size=5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1), nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 192), nn.LayerNorm(192), nn.SiLU(),
        )
        self.point = nn.Sequential(
            nn.Linear(36, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
        )
        self.attn = nn.Linear(64, 4)
        self.frame = nn.Sequential(
            nn.Linear(vdp.EGO_DIM + 256 + 64, 192), nn.LayerNorm(192), nn.SiLU(),
        )
        self.trunk = nn.Sequential(
            nn.Linear(192 + vdp.HISTORY * 192, 320), nn.LayerNorm(320), nn.SiLU(),
            nn.Linear(320, feat_dim), nn.LayerNorm(feat_dim), nn.SiLU(),
        )
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(module.weight, np.sqrt(2.0))
                nn.init.zeros_(module.bias)

    def forward(self, image_u8, state):
        vis = self.vision(image_u8.float() * (1.0 / 9.0))
        b = state.shape[0]
        ego = state[:, :, :vdp.EGO_DIM]
        parts = state[:, :, vdp.EGO_DIM:].reshape(b, vdp.HISTORY, vdp.N_PARTICLES, vdp.PARTICLE_DIM)
        mask = parts[:, :, :, 9:10]

        g_dir = ego[:, :, 0:3].unsqueeze(2).expand(-1, -1, vdp.N_PARTICLES, -1)
        drift = ego[:, :, 9:12].unsqueeze(2).expand(-1, -1, vdp.N_PARTICLES, -1)
        rays = ego[:, :, 24:32].unsqueeze(2).expand(-1, -1, vdp.N_PARTICLES, -1)

        off = parts[:, :, :, 0:3]
        pvel = parts[:, :, :, 3:6]
        s_para = (off * g_dir).sum(dim=-1, keepdim=True)
        off_perp = off - s_para * g_dir
        r_perp = off_perp.norm(dim=-1, keepdim=True)

        v_rel = 0.70 * g_dir + 0.75 * drift - 0.75 * pvel
        v_rel_sq = v_rel.square().sum(dim=-1, keepdim=True).clamp_min(1.0e-5)
        tau = ((off * v_rel).sum(dim=-1, keepdim=True) / v_rel_sq).clamp(0.0, 1.4)
        c_vec = off - tau * v_rel
        d_min = c_vec.norm(dim=-1, keepdim=True)
        threat = torch.exp(-(d_min / 0.24).square())

        rel_feat = torch.cat((
            parts, g_dir, drift, off_perp, c_vec, s_para, r_perp, d_min, threat, rays
        ), dim=-1)
        emb = self.point(rel_feat) * mask
        logits_p = self.attn(emb).masked_fill(mask < 0.5, -1.0e4)
        w_attn = torch.softmax(logits_p, dim=2) * mask
        w_attn = w_attn / w_attn.sum(dim=2, keepdim=True).clamp_min(1.0e-6)
        p_attn = torch.einsum('bhpk,bhpd->bhkd', w_attn, emb).reshape(b, vdp.HISTORY, 256)
        p_max = (emb + (mask - 1.0) * 1.0e4).amax(dim=2)
        p_max = torch.where(mask.sum(dim=2) > 0.0, p_max, torch.zeros_like(p_max))
        per_frame = self.frame(torch.cat((ego, p_attn, p_max), dim=-1))
        return self.trunk(torch.cat((vis, per_frame.flatten(1)), dim=1))


class AxialDirectActorCritic(nn.Module):
    """Pure continuous 3-D displacement Actor-Critic with multimodal avoidance heads.

    Outputs a single continuous 3-D latent vector (decoded into ball radius 1.10 mm)
    directly from camera images and camera-estimated ego/particle history, with zero
    external candidate menu, zero guide/residual anchor, and zero rule/shield.
    """

    def __init__(self, n_modes=AXIAL_MODES, init_log_std=-2.45):
        super().__init__()
        self.n_modes = n_modes
        self.register_buffer('cube_dirs', _CUBE_DIRS_T.clone(), persistent=False)
        self.actor_backbone = RelationalStreamBranch(224)
        self.proposal_head = nn.Linear(224, 3 * n_modes)
        nn.init.orthogonal_(self.proposal_head.weight, 0.18)
        nn.init.zeros_(self.proposal_head.bias)

        self.mode_scorer = nn.Sequential(
            nn.Linear(224 + 16, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.orthogonal_(self.mode_scorer[-1].weight, 0.2)
        nn.init.zeros_(self.mode_scorer[-1].bias)

        self.critic_backbone = RelationalStreamBranch(224)
        self.critic_head = nn.Linear(224, 1)
        nn.init.orthogonal_(self.critic_head.weight, 1.0)
        nn.init.zeros_(self.critic_head.bias)
        self.log_std = nn.Parameter(torch.full((3,), float(init_log_std)))

    def actor_parameters(self):
        return (
            list(self.actor_backbone.parameters())
            + list(self.proposal_head.parameters())
            + list(self.mode_scorer.parameters())
        )

    def critic_parameters(self):
        return list(self.critic_backbone.parameters()) + list(self.critic_head.parameters())

    def actor_heads(self, image_u8, state):
        feat = self.actor_backbone(image_u8, state)
        b = feat.shape[0]
        mus = self.proposal_head(feat).reshape(b, self.n_modes, 3)
        moves_det = vdp.decode_offset(mus.detach().reshape(-1, 3)).reshape(b, self.n_modes, 3)

        cur = state[:, -1]
        g_dir = cur[:, 0:3]
        drift = cur[:, 9:12] * previous.SPEED
        rays = cur[:, 24:32] * 1.6
        reach26 = cur[:, 32:58] * 1.44
        parts = cur[:, vdp.EGO_DIM:].reshape(b, vdp.N_PARTICLES, vdp.PARTICLE_DIM)
        p_off = parts[:, :, 0:3]
        p_vel = parts[:, :, 3:6] * previous.SPEED
        p_mask = parts[:, :, 9]

        mv_len = moves_det.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
        disp = moves_det * torch.clamp(0.75 / mv_len, max=1.0) + 0.50 * drift.unsqueeze(1)
        prog = (disp * g_dir.unsqueeze(1)).sum(dim=-1, keepdim=True)
        lat = (disp - prog * g_dir.unsqueeze(1)).norm(dim=-1, keepdim=True)

        dx, dy, dz = disp[..., 0], disp[..., 1], disp[..., 2]
        r_proj = torch.stack((dx, -dx, dy, -dy, dx, -dx, dz, -dz), dim=-1)
        card_clear = (rays.unsqueeze(1) - r_proj).amin(dim=-1, keepdim=True) - ROBOT_RADIUS_MM
        disp_dir = disp / disp.norm(dim=-1, keepdim=True).clamp_min(1.0e-5)
        cos26 = torch.matmul(disp_dir, self.cube_dirs.t())
        w26 = torch.softmax(cos26 * 10.0, dim=-1)
        stereo_clear = (w26 * reach26.unsqueeze(1)).sum(dim=-1, keepdim=True) - disp.norm(dim=-1, keepdim=True)

        rel_mot = disp.unsqueeze(2) - 0.50 * p_vel.unsqueeze(1)
        rm_sq = rel_mot.square().sum(dim=-1).clamp_min(1.0e-6)
        frac1 = ((p_off.unsqueeze(1) * rel_mot).sum(dim=-1) / rm_sq).clamp(0.0, 1.0)
        gap1 = (p_off.unsqueeze(1) - frac1.unsqueeze(-1) * rel_mot).norm(dim=-1).masked_fill(
            p_mask.unsqueeze(1) < 0.5, 2.0
        )
        min_gap1 = gap1.amin(dim=-1, keepdim=True)
        sec_gap1 = gap1.topk(2, dim=-1, largest=False).values[:, :, 1:2]

        p_off2 = p_off.unsqueeze(1) - rel_mot
        rel_mot2 = (0.45 * g_dir + 0.50 * drift).unsqueeze(1).unsqueeze(2) - 0.50 * p_vel.unsqueeze(1)
        rm2_sq = rel_mot2.square().sum(dim=-1).clamp_min(1.0e-6)
        frac2 = ((p_off2 * rel_mot2).sum(dim=-1) / rm2_sq).clamp(0.0, 1.0)
        gap2 = (p_off2 - frac2.unsqueeze(-1) * rel_mot2).norm(dim=-1).masked_fill(
            p_mask.unsqueeze(1) < 0.5, 2.0
        )
        min_gap2 = gap2.amin(dim=-1, keepdim=True)

        mode_desc = torch.cat((
            moves_det,
            disp,
            prog,
            lat,
            card_clear,
            stereo_clear,
            min_gap1,
            sec_gap1,
            min_gap2,
            torch.relu(0.25 - min_gap1),
            torch.relu(0.165 - min_gap1),
            torch.relu(0.14 - card_clear),
        ), dim=-1)
        feat_exp = feat.detach().unsqueeze(1).expand(-1, self.n_modes, -1)
        raw_logits = self.mode_scorer(torch.cat((feat_exp, mode_desc), dim=-1)).squeeze(-1)
        logits = 8.0 * torch.tanh(raw_logits / 8.0)
        return mus, logits, min_gap1.squeeze(-1), card_clear.squeeze(-1)

    def act_mean(self, image_u8, state):
        mus, logits, _, _ = self.actor_heads(image_u8, state)
        best_k = logits.argmax(dim=1)
        return mus[torch.arange(len(mus), device=mus.device), best_k]

    def value(self, image_u8, state):
        return self.critic_head(self.critic_backbone(image_u8, state)).squeeze(-1)

    def forward(self, image_u8, state):
        return self.act_mean(image_u8, state), self.value(image_u8, state)

    def std(self):
        return self.log_std.clamp(-3.60, -2.75).exp()


@lru_cache(maxsize=3)
def frozen_axial_model(path):
    model = AxialDirectActorCritic()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


def train_axial_imitation(model, data, epochs, lr_start, lr_end, seed, device):
    """Train multimodal continuous proposals (WTA) + camera-clearance-regularized neural scorer."""
    img = torch.from_numpy(data['image']).to(device)
    st = torch.from_numpy(data['state']).to(device)
    act = torch.from_numpy(data['action']).to(device)
    risk = torch.from_numpy(data['risk']).to(device)
    n = len(act)

    g_dir_all = st[:, -1, 0:3]
    lat_mag = (act - (act * g_dir_all).sum(dim=1, keepdim=True) * g_dir_all).norm(dim=1)
    para_dev = ((act * g_dir_all).sum(dim=1) - 0.665).abs()
    maneuver_w = (
        1.0
        + 3.0 * risk
        + 18.0 * (lat_mag / 0.25).clamp(0.0, 1.5)
        + 6.0 * (para_dev / 0.30).clamp(0.0, 1.5)
    )

    gpu_rng = torch.Generator(device=device).manual_seed(seed)
    actor_params = model.actor_parameters()
    opt = torch.optim.AdamW(actor_params, lr=lr_start, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr_end)

    for epoch in range(1, epochs + 1):
        wta_sq, sel_sq = 0.0, 0.0
        for idx in torch.randperm(n, device=device, generator=gpu_rng).split(512):
            mus, logits, mg1, cc1 = model.actor_heads(img[idx], st[idx])
            preds = vdp.decode_offset(mus.reshape(-1, 3)).reshape(-1, model.n_modes, 3)
            d2 = (preds - act[idx, None, :]).square().sum(dim=-1)
            best_k = d2.argmin(dim=1)
            min_d2 = d2[torch.arange(len(idx), device=device), best_k]

            probs = torch.softmax(logits, dim=1)
            safety_pen = 6.0 * torch.relu(0.22 - mg1).square() + 3.0 * torch.relu(0.10 - cc1).square()
            exp_cost = (probs * (d2.detach() + safety_pen.detach())).sum(dim=1)
            w = maneuver_w[idx]

            reg_loss = (w * (min_d2 + 0.015 * d2.mean(dim=1))).sum() / w.sum()
            scorer_loss = (
                w * (0.08 * F.cross_entropy(logits, best_k, reduction='none') + 1.2 * exp_cost)
            ).sum() / w.sum()
            loss = reg_loss + scorer_loss + 1.0e-4 * mus.square().mean()

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor_params, 1.0)
            opt.step()

            wta_sq += float(min_d2.detach().sum().item())
            top_k = logits.detach().argmax(dim=1)
            sel_sq += float(d2.detach()[torch.arange(len(idx), device=device), top_k].sum().item())
        sched.step()
        if epoch == 1 or epoch % 8 == 0 or epoch == epochs:
            print(
                f'Imitation epoch {epoch:02d}/{epochs}, '
                f'WTA_RMSE={(wta_sq / n) ** 0.5:.4f} mm, Sel_RMSE={(sel_sq / n) ** 0.5:.4f} mm',
                flush=True,
            )


def fit_axial_ppo(
    model,
    anchor,
    actor_opt,
    critic_opt,
    batches,
    gpu_rng,
    device,
    *,
    critic_only=False,
    anchor_coef=0.75,
):
    img = torch.as_tensor(np.concatenate([b['image'] for b in batches]), device=device, dtype=torch.uint8)
    st = torch.as_tensor(np.concatenate([b['state'] for b in batches]), device=device, dtype=torch.float32)
    mode_idx = torch.as_tensor(np.concatenate([b['mode'] for b in batches]), device=device, dtype=torch.long)
    act = torch.as_tensor(np.concatenate([b['action'] for b in batches]), device=device, dtype=torch.float32)
    old_logp = torch.as_tensor(np.concatenate([b['logp'] for b in batches]), device=device, dtype=torch.float32)
    adv = torch.as_tensor(np.concatenate([b['advantage'] for b in batches]), device=device, dtype=torch.float32)
    ret = torch.as_tensor(np.concatenate([b['returns'] for b in batches]), device=device, dtype=torch.float32)

    n = len(act)
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1.0e-6)
    critic_params = model.critic_parameters()

    if critic_only:
        c_losses = []
        for _ in range(6):
            for idx in torch.randperm(n, device=device, generator=gpu_rng).split(512):
                v = model.value(img[idx], st[idx])
                c_loss = F.smooth_l1_loss(v, ret[idx])
                critic_opt.zero_grad()
                c_loss.backward()
                nn.utils.clip_grad_norm_(critic_params, 1.0)
                critic_opt.step()
                c_losses.append(c_loss.detach().item())
        return 0, float(np.mean(c_losses))

    with torch.no_grad():
        anch_moves_list = []
        for idx in torch.arange(n, device=device).split(512):
            a_mus, _, _, _ = anchor.actor_heads(img[idx], st[idx])
            anch_moves_list.append(
                vdp.decode_offset(a_mus.reshape(-1, 3)).reshape(-1, anchor.n_modes, 3)
            )
        anchor_moves = torch.cat(anch_moves_list, dim=0)

    actor_params = (
        list(model.actor_backbone.parameters())
        + list(model.proposal_head.parameters())
        + [model.log_std]
    )
    actor_epochs, losses = 0, []
    kl_exceeded = False
    for epoch in range(4):
        for idx in torch.randperm(n, device=device, generator=gpu_rng).split(512):
            v = model.value(img[idx], st[idx])
            c_loss = F.smooth_l1_loss(v, ret[idx])
            critic_opt.zero_grad()
            c_loss.backward()
            nn.utils.clip_grad_norm_(critic_params, 1.0)
            critic_opt.step()

            if not kl_exceeded:
                mus, _, _, _ = model.actor_heads(img[idx], st[idx])
                ar = torch.arange(len(idx), device=device)
                mu_k = mus[ar, mode_idx[idx]]
                std = model.std()
                logp = -0.5 * ((act[idx] - mu_k) / std).square().sum(1) - std.log().sum()
                ratio = (logp - old_logp[idx]).clamp(-8.0, 8.0).exp()
                kl = ((ratio - 1.0) - ratio.log()).mean()
                if kl.detach().item() > 0.030:
                    kl_exceeded = True
                    continue
                surr = torch.minimum(ratio * adv[idx], ratio.clamp(0.86, 1.14) * adv[idx])
                pred_moves = vdp.decode_offset(mus.reshape(-1, 3)).reshape(-1, model.n_modes, 3)
                trust_mu = F.mse_loss(pred_moves, anchor_moves[idx])
                reg = 1.0e-4 * mus.square().mean()
                a_loss = -surr.mean() + anchor_coef * trust_mu + reg
                actor_opt.zero_grad()
                a_loss.backward()
                nn.utils.clip_grad_norm_(actor_params, 0.65)
                actor_opt.step()
                losses.append(a_loss.detach().item())
        if not kl_exceeded:
            actor_epochs = epoch + 1
    return actor_epochs, float(np.mean(losses)) if losses else 0.0


def rollout_axial_policy(job):
    """Closed-loop rollout of pure continuous AxialDirectActorCritic on the axial benchmark."""
    case, split, count, guidance, seed, serial, path, stochastic = job
    if stochastic and split != 'train':
        raise ValueError('Stochastic exploration is restricted to training routes')
    activate_axial_benchmark()
    row, team, flow = axial_scenario(case, split, count)
    cluster = int(team[-1])
    model = frozen_axial_model(str(path))
    noise = model.std().detach().numpy()
    rng = np.random.default_rng([seed, serial, case['index'], count])
    camera = AxialVisualCameraState()
    images, states, modes, actions, values, marks, logprobs = [], [], [], [], [], [], []
    initial = float(row['length_mm'][cluster])
    elapsed, remaining, exposure = 0.0, initial, 0.0
    decisions = 0

    @torch.inference_mode()
    def policy(obs, masks, pos, goal):
        nonlocal decisions
        img_u8, state_seq = camera.observe(obs, masks, pos, goal)
        img_t = torch.from_numpy(img_u8[None])
        st_t = torch.from_numpy(state_seq[None])
        if stochastic:
            mus_t, logits_t, _, _ = model.actor_heads(img_t, st_t)
            val_t = model.value(img_t, st_t)
            k_sel = int(logits_t[0].argmax().item())
            mu_sel = mus_t[0, k_sel].numpy()
            jitter = rng.standard_normal(3).astype(np.float32)
            latent = mu_sel + noise * jitter
            images.append(img_u8)
            states.append(state_seq)
            modes.append(k_sel)
            actions.append(latent)
            values.append(float(val_t[0].item()))
            logprobs.append(float(-0.5 * (jitter @ jitter) - np.log(noise).sum()))
            marks.append((elapsed, remaining, exposure))
        else:
            latent = model.act_mean(img_t, st_t)[0].numpy()
        move = vdp.decode_offset_np(latent)
        camera.record_action(move)
        decisions += 1
        return move

    def physics(env, info, distances, _velocity):
        nonlocal elapsed, remaining, exposure
        elapsed, remaining = float(env.elapsed_s), float(distances[cluster])
        if stochastic:
            _, radius, radial, _ = env.transport.coordinates(
                env.positions_mm[:2], env.edges[:2], env.solution
            )
            wall, particle = clearance_costs(env, 2, radius - radial - env.body_radius[:2])[:, cluster]
            exposure += info['step_duration_s'] * (0.85 * wall + 1.55 * particle)

    result, _, _ = nav.episode(
        row, flow, team, 'rule', 12, None, rp.exp.nav.SEED + case['index'],
        first_contact_ends=True, image_guidance=guidance, active_speed_mm_s=previous.SPEED,
        reference_policy=policy, on_physics=physics if stochastic else None,
    )
    ending = result['ending']
    if ending not in old.END_REWARD or decisions != sum(result['action_counts'][cluster]):
        raise ValueError(f'Unexpected termination or missing policy decisions: {case["index"]}')
    record = dict(
        **case,
        obstacles=count,
        ending=ending,
        actual_s=result['elapsed_s'],
        time_s=result['time_s'],
        wall_s=result['wall_s'],
        particle_s=result['particle_s'],
        particle_events=result['particle_events'],
        decisions=decisions,
        initial_route_mm=initial,
    )
    if not stochastic:
        return record, None
    reward, duration = vdp.step_rewards(marks, elapsed, remaining, exposure, initial, ending)
    estimates = np.asarray(values, dtype=np.float32)
    advantage = old.advantages(reward, estimates, duration)
    record['reward'] = float(reward.sum())
    return record, dict(
        image=np.asarray(images, dtype=np.uint8),
        state=np.asarray(states, dtype=np.float32),
        mode=np.asarray(modes, dtype=np.int64),
        action=np.asarray(actions, dtype=np.float32),
        logp=np.asarray(logprobs, dtype=np.float32),
        advantage=advantage.astype(np.float32),
        returns=(advantage + estimates).astype(np.float32),
    )


def evaluate_baseline_arm(job):
    """Evaluate classical / hybrid / zero-shot arms on the repaired axial benchmark."""
    case, split, count, arm, ckpt_meta = job
    activate_axial_benchmark()
    row, team, flow = axial_scenario(case, split, count)
    cluster = int(team[-1])
    seed = rp.exp.nav.SEED + case['index']
    initial = float(row['length_mm'][cluster])

    if arm == 'pure_pursuit':
        def carrot_only(_obs, _masks, pos, goal):
            d = goal - pos
            n = float(np.linalg.norm(d))
            return min(0.70, n) * d / max(n, 1.0e-8)

        result, _, _ = nav.episode(
            row, flow, team, 'rule', 12, None, seed,
            first_contact_ends=True, image_guidance='pursuit',
            active_speed_mm_s=previous.SPEED, reference_policy=carrot_only,
        )
    elif arm == 'pursuit_old_rule':
        result, _, _ = nav.episode(
            row, flow, team, 'rule', 12, None, seed,
            first_contact_ends=True, image_guidance='pursuit',
            active_speed_mm_s=previous.SPEED,
        )
    elif arm == 'pursuit_cal_rule':
        result, _, _ = nav.episode(
            row, flow, team, 'rule', 12, None, seed,
            first_contact_ends=True, image_guidance='pursuit',
            active_speed_mm_s=previous.SPEED,
            reference_policy=CalibratedTrajectoryAvoidance(None),
        )
    elif arm == 'ours_hollow_zeroshot_pursuit':
        zs_ckpt = ckpt_meta['zeroshot_ckpt'] if isinstance(ckpt_meta, dict) else ckpt_meta
        model = vdp.frozen_model(str(zs_ckpt))
        cam_state = vdp.VisualCameraState()

        @torch.inference_mode()
        def zsp_policy(obs, masks, pos, goal):
            img_u8, st_seq = cam_state.observe(obs, masks, pos, goal)
            lat = model.act_mean(torch.from_numpy(img_u8[None]), torch.from_numpy(st_seq[None]))[0].numpy()
            mv = vdp.decode_offset_np(lat)
            cam_state.record_action(mv)
            return mv

        result, _, _ = nav.episode(
            row, flow, team, 'rule', 12, None, seed,
            first_contact_ends=True, image_guidance='pursuit',
            active_speed_mm_s=previous.SPEED, reference_policy=zsp_policy,
        )
    elif arm == 'forks_old_rule':
        result, _, _ = nav.episode(
            row, flow, team, 'rule', 12, None, seed,
            first_contact_ends=True, image_guidance='forks',
            active_speed_mm_s=previous.SPEED,
        )
    elif arm == 'forks_cal_rule':
        result, _, _ = nav.episode(
            row, flow, team, 'rule', 12, None, seed,
            first_contact_ends=True, image_guidance='forks',
            active_speed_mm_s=previous.SPEED,
            reference_policy=CalibratedTrajectoryAvoidance(None),
        )
    elif arm == 'base':
        ctrl = rp.CameraController(lambda _: 1)
        result, _, _ = nav.episode(
            row, flow, team, 'rule', 12, None, seed,
            first_contact_ends=True, image_guidance='forks',
            active_speed_mm_s=previous.SPEED,
            candidate_transform=ctrl.transform,
        )
    elif arm == 'base_old_rule':
        rng = np.random.default_rng([previous.SEED, case['index'], count])
        ctrl = previous.ResidualAvoidance('rule', rng, None)
        result, _, _ = nav.episode(
            row, flow, team, 'rule', 12, None, seed,
            first_contact_ends=True, image_guidance='forks',
            active_speed_mm_s=previous.SPEED,
            candidate_transform=ctrl.transform,
        )
    elif arm == 'base_rl':
        ddqn_ckpt = ckpt_meta['ddqn_ckpt'] if isinstance(ckpt_meta, dict) else ckpt_meta
        rng = np.random.default_rng([previous.SEED, case['index'], count])
        ctrl = previous.ResidualAvoidance('rl', rng, previous.frozen(str(ddqn_ckpt)))
        result, _, _ = nav.episode(
            row, flow, team, 'rule', 12, None, seed,
            first_contact_ends=True, image_guidance='forks',
            active_speed_mm_s=previous.SPEED,
            candidate_transform=ctrl.transform,
        )
    elif arm == 'base_cal_rule':
        base_ctrl = rp.CameraController(lambda _: 1)
        normal_ref = [np.array([0.0, 0.0, 1.0])]

        def base_nom_fn(obs, masks, pos, goal):
            cands, normal_ref[0] = study.references(goal - pos, normal_ref[0], 12)
            return base_ctrl.transform(obs, cands, masks, pos, goal)[0]

        result, _, _ = nav.episode(
            row, flow, team, 'rule', 12, None, seed,
            first_contact_ends=True, image_guidance='forks',
            active_speed_mm_s=previous.SPEED,
            reference_policy=CalibratedTrajectoryAvoidance(base_nom_fn),
        )
    elif arm == 'history_safety_04':
        hs_ckpt = ckpt_meta['teacher_ckpt'] if isinstance(ckpt_meta, dict) else ckpt_meta
        ctx = study.CameraContext()
        teacher = study.frozen(str(hs_ckpt), True)

        @torch.inference_mode()
        def hs_policy(obs, masks, pos, goal):
            im_t, hist_t, guide, _, _ = ctx.observe(obs, masks, pos, goal)
            inputs = (torch.from_numpy(x[None]) for x in (im_t, hist_t, study.encode_offset(guide)))
            latent, _ = teacher(*inputs)
            return study.decode_offset(latent[0]).numpy().astype(np.float32)

        result, _, _ = nav.episode(
            row, flow, team, 'rule', 12, None, seed,
            first_contact_ends=True, image_guidance='forks',
            active_speed_mm_s=previous.SPEED, reference_policy=hs_policy,
        )
    elif arm == 'ours_hollow_zeroshot':
        zs_ckpt = ckpt_meta['zeroshot_ckpt'] if isinstance(ckpt_meta, dict) else ckpt_meta
        model = vdp.frozen_model(str(zs_ckpt))
        cam_state = vdp.VisualCameraState()

        @torch.inference_mode()
        def zs_policy(obs, masks, pos, goal):
            img_u8, st_seq = cam_state.observe(obs, masks, pos, goal)
            lat = model.act_mean(torch.from_numpy(img_u8[None]), torch.from_numpy(st_seq[None]))[0].numpy()
            mv = vdp.decode_offset_np(lat)
            cam_state.record_action(mv)
            return mv

        result, _, _ = nav.episode(
            row, flow, team, 'rule', 12, None, seed,
            first_contact_ends=True, image_guidance='forks',
            active_speed_mm_s=previous.SPEED, reference_policy=zs_policy,
        )
    else:
        raise ValueError(f'Unknown baseline arm: {arm}')

    return dict(
        **case,
        obstacles=count,
        ending=result['ending'],
        actual_s=result['elapsed_s'],
        time_s=result['time_s'],
        wall_s=result['wall_s'],
        particle_s=result['particle_s'],
        particle_events=result['particle_events'],
        decisions=int(sum(result['action_counts'][cluster])),
        initial_route_mm=initial,
    )
