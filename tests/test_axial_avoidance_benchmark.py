import json
import numpy as np
import torch

from marl.v3.local_camera import observation as make_obs
from scripts.v3 import axial_avoidance_benchmark as aab
from scripts.v3 import visual_direct_ppo as vdp
from tests.test_visual_direct_ppo import _phys_mirror_masks, _rays_from_masks, _transform_vec3


def test_axial_camera_state_all_16_symmetries_with_coasted_particles():
    rng = np.random.default_rng(123)
    masks_seq = [(rng.random((2, 81, 81)) > 0.35).astype(np.uint8) for _ in range(3)]
    traj_pos = [
        np.array([0.10, -0.05, 0.06], dtype=np.float64),
        np.array([0.28, 0.02, -0.04], dtype=np.float64),
        np.array([0.31, 0.03, -0.03], dtype=np.float64),  # near-stall step
    ]
    goals = [
        np.array([0.95, 0.25, -0.35], dtype=np.float64),
        np.array([1.10, 0.30, -0.40], dtype=np.float64),
        np.array([1.15, 0.32, -0.42], dtype=np.float64),
    ]
    vels = [
        np.array([0.55, 0.14, -0.22], dtype=np.float64),
        np.array([0.48, 0.10, -0.18], dtype=np.float64),
        np.array([0.08, 0.02, -0.03], dtype=np.float64),
    ]
    cmds = [
        np.array([0.60, 0.12, -0.20], dtype=np.float64),
        np.array([0.50, 0.10, -0.15], dtype=np.float64),
        np.array([0.10, 0.00, -0.05], dtype=np.float64),
    ]
    actions = [
        np.array([0.40, 0.12, -0.15], dtype=np.float32),
        np.array([0.32, -0.18, 0.21], dtype=np.float32),
        np.array([0.15, -0.24, 0.19], dtype=np.float32),
    ]
    measured = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    # Step 1 has two particles; Step 2 drops the second particle so coasted memory activates!
    parts_per_step = [
        [
            (np.array([0.62, -0.18, 0.21]), np.array([-0.42, 0.15, -0.12])),
            (np.array([0.85, 0.24, -0.19]), np.array([-0.50, -0.10, 0.16])),
        ],
        [
            (np.array([0.41, -0.11, 0.15]), np.array([-0.40, 0.14, -0.11])),
        ],
        [],
    ]

    cam_base = aab.AxialVisualCameraState()
    for step in range(3):
        p, g, v, c, m = traj_pos[step], goals[step], vels[step], cmds[step], masks_seq[step]
        obs = make_obs(g, p, v, c, measured, 0.1, _rays_from_masks(m), parts_per_step[step])
        img_base, st_base = cam_base.observe(obs, m, p, g)
        cam_base.record_action(actions[step])

    # Confirm coasted memory retained the occluded particle tracks on step 2 (empty live obs)
    last_parts = st_base[-1, vdp.EGO_DIM:].reshape(vdp.N_PARTICLES, vdp.PARTICLE_DIM)
    assert int(last_parts[:, 9].sum()) == 2

    img_t = torch.from_numpy(img_base[None])
    st_t = torch.from_numpy(st_base[None])
    act_t = torch.from_numpy(actions[-1][None])

    for (sx, sy, sz, swap) in vdp.CUBE_SYM_PERMS:
        cam_m = aab.AxialVisualCameraState()
        meas_m = measured[[0, 2, 1]] if swap else measured
        for step in range(3):
            p_m = _transform_vec3(traj_pos[step], sx, sy, sz, swap)
            g_m = _transform_vec3(goals[step], sx, sy, sz, swap)
            v_m = _transform_vec3(vels[step], sx, sy, sz, swap)
            c_m = _transform_vec3(cmds[step], sx, sy, sz, swap)
            m_m = _phys_mirror_masks(masks_seq[step], sx, sy, sz, swap)
            parts_m = [
                (_transform_vec3(off, sx, sy, sz, swap), _transform_vec3(rv, sx, sy, sz, swap))
                for off, rv in parts_per_step[step]
            ]
            obs_m = make_obs(g_m, p_m, v_m, c_m, meas_m, 0.1, _rays_from_masks(m_m), parts_m)
            img_phys, st_phys = cam_m.observe(obs_m, m_m, p_m, g_m)
            cam_m.record_action(_transform_vec3(actions[step], sx, sy, sz, swap).astype(np.float32))

        img_sym, st_sym, act_sym = vdp.mirror_batch(
            img_t, st_t, act_t, sx=sx, sy=sy, sz=sz, swap=swap
        )
        np.testing.assert_array_equal(img_sym[0].numpy(), img_phys)
        np.testing.assert_allclose(st_sym[0].numpy(), st_phys, atol=1.0e-5)
        np.testing.assert_allclose(
            act_sym[0].numpy(),
            _transform_vec3(actions[-1], sx, sy, sz, swap),
            atol=1.0e-6,
        )


def test_core_particles_fix_hollow_donut_and_preserve_nesting():
    panel = aab.rp.exp.load(aab.previous.PANEL)
    sample_cases = panel['train'][:6]
    try:
        aab.activate_axial_benchmark()
        axial_hits = 0
        for case in sample_cases:
            row28, team28, _ = aab.axial_scenario(case, 'train', 28)
            row48, team48, _ = aab.axial_scenario(case, 'train', 48)
            assert team28 == team48
            p28 = row28['challenge_particles_mm']
            p48 = row48['challenge_particles_mm']
            assert p28.shape == (28, 3) and p48.shape == (48, 3)
            # Exact nesting: first 8 background particles + 20 route-core particles match slots (0, 2) of 48.
            np.testing.assert_allclose(p28[:8], p48[:8])
            np.testing.assert_allclose(p28[8:].reshape(10, 2, 3), p48[8:].reshape(10, 4, 3)[:, ::2])

            scene, _ = aab.nav.scene_graph(json.dumps(row48['task'], sort_keys=True))
            probe = scene.probe
            assert np.isclose(probe.config.particle_radius_mm, aab.DEBRIS_RADIUS_MM)
            edges = probe.transport.nearest_edges(p48[8:])
            _, radius, radial, _ = probe.transport.coordinates(p48[8:], edges, probe.solution)
            assert np.all(radius > radial + aab.DEBRIS_RADIUS_MM)
            axial_hits += int((radial < aab.COLLISION_DIST_MM).sum())
        assert axial_hits >= 30
    finally:
        aab.deactivate_axial_benchmark()


def test_calibrated_trajectory_avoidance_camera_only_and_bounded():
    rng = np.random.default_rng(99)
    masks = np.ones((2, 81, 81), dtype=np.uint8)
    masks[:, :8, :] = 0
    masks[:, -8:, :] = 0
    pos = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    goal = np.array([10.8, 20.0, 30.0], dtype=np.float64)
    vel = np.array([1.1, 0.0, 0.0], dtype=np.float64)
    cmd = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    # Direct head-on axial blocker at dx = +0.55 mm
    particles = [(np.array([0.55, 0.01, -0.01]), np.array([-1.15, 0.0, 0.0]))]
    obs = make_obs(goal, pos, vel, cmd, np.ones(3), 0.1, _rays_from_masks(masks), particles)

    ctrl = aab.CalibratedTrajectoryAvoidance(None)
    move = ctrl(obs, masks, pos, goal)
    assert move.shape == (3,) and np.isfinite(move).all()
    assert float(np.linalg.norm(move)) <= vdp.MAX_OFFSET_MM
    # Must deflect laterally to bypass the head-on blocker rather than driving straight into y=0, z=0
    assert float(np.hypot(move[1], move[2])) >= 0.12


def test_axial_direct_actor_critic_permutation_and_translation_invariance():
    rng = np.random.default_rng(2026)
    torch.manual_seed(2026)
    model = aab.AxialDirectActorCritic().eval()

    masks = (rng.random((2, 81, 81)) > 0.35).astype(np.uint8)
    pos = np.array([15.0, -8.0, 42.0], dtype=np.float64)
    goal = np.array([15.65, -7.85, 42.20], dtype=np.float64)
    vel = np.array([0.90, 0.15, 0.25], dtype=np.float64)
    cmd = np.array([0.85, 0.10, 0.20], dtype=np.float64)
    shift = np.array([120.0, -340.0, 85.0], dtype=np.float64)
    particles = [
        (np.array([0.48, 0.04, -0.02]), np.array([-0.92, -0.10, 0.05])),
        (np.array([0.66, -0.22, 0.18]), np.array([-0.85, 0.05, -0.12])),
        (np.array([0.95, 0.28, -0.15]), np.array([-0.80, -0.08, 0.04])),
    ]

    cam1 = aab.AxialVisualCameraState()
    obs1 = make_obs(goal, pos, vel, cmd, np.ones(3), 0.1, _rays_from_masks(masks), particles)
    img1, st1 = cam1.observe(obs1, masks, pos, goal)

    cam2 = aab.AxialVisualCameraState()
    obs2 = make_obs(goal + shift, pos + shift, vel, cmd, np.ones(3), 0.1, _rays_from_masks(masks), particles)
    img2, st2 = cam2.observe(obs2, masks, pos + shift, goal + shift)
    np.testing.assert_array_equal(img1, img2)
    np.testing.assert_allclose(st1, st2, atol=1.0e-6)

    # Permute the 5 particle slots in `st1` and verify exact invariance of mus, logits, act_mean, and value!
    st_perm = st1.copy()
    parts_block = st_perm[:, vdp.EGO_DIM:].reshape(vdp.HISTORY, vdp.N_PARTICLES, vdp.PARTICLE_DIM)
    perm_order = [2, 4, 0, 3, 1]
    st_perm[:, vdp.EGO_DIM:] = parts_block[:, perm_order, :].reshape(vdp.HISTORY, -1)

    with torch.no_grad():
        i_t = torch.from_numpy(img1[None])
        s1_t = torch.from_numpy(st1[None])
        sp_t = torch.from_numpy(st_perm[None])
        mu1, v1 = model(i_t, s1_t)
        mup, vp = model(i_t, sp_t)
        mv1 = vdp.decode_offset(mu1)
    np.testing.assert_allclose(mu1.numpy(), mup.numpy(), atol=1.0e-5)
    np.testing.assert_allclose(v1.numpy(), vp.numpy(), atol=1.0e-5)
    assert float(mv1.norm().item()) < vdp.MAX_OFFSET_MM
