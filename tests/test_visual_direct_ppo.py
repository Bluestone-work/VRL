import numpy as np
import torch

from marl.v3.local_camera import ProjectedLumen, observation as make_obs
from scripts.v3 import visual_direct_ppo as vdp


def _transform_vec3(v, sx, sy, sz, swap):
    out = np.asarray(v, dtype=np.float64) * np.array([sx, sy, sz], dtype=np.float64)
    return out[..., [0, 2, 1]] if swap else out


def _phys_mirror_masks(m, sx, sy, sz, swap):
    v0, v1 = m[0].copy(), m[1].copy()
    if sx < 0:
        v0 = v0[:, ::-1]
        v1 = v1[:, ::-1]
    if sy < 0:
        v0 = v0[::-1, :]
    if sz < 0:
        v1 = v1[::-1, :]
    return np.stack((v1, v0) if swap else (v0, v1))


def _rays_from_masks(masks):
    out = []
    for mask in masks:
        for line in (mask[40, 40:], mask[40, 40::-1], mask[40:, 40], mask[40::-1, 40]):
            outside = np.flatnonzero(~line.astype(bool))
            out.append(0.04 * outside[0] if len(outside) else 1.6)
    return np.asarray(out, dtype=np.float64)


def test_all_16_symmetries_exact_on_multistep_biplane_masks_and_renderer():
    rng = np.random.default_rng(42)
    masks_seq = [(rng.random((2, 81, 81)) > 0.38).astype(np.uint8) for _ in range(3)]
    traj_pos = [
        np.array([0.08, 0.04, -0.04], dtype=np.float64),
        np.array([0.24, 0.08, -0.08], dtype=np.float64),
        np.array([0.40, 0.12, -0.04], dtype=np.float64),
    ]
    goals = [
        np.array([1.60, 0.44, -0.28], dtype=np.float64),
        np.array([1.60, 0.44, -0.28], dtype=np.float64),
        np.array([0.56, -1.04, 0.84], dtype=np.float64),
    ]
    vels = [
        np.array([0.45, 0.18, -0.11], dtype=np.float64),
        np.array([0.62, 0.12, -0.05], dtype=np.float64),
        np.array([0.31, -0.25, 0.22], dtype=np.float64),
    ]
    cmds = [
        np.array([0.50, 0.10, -0.10], dtype=np.float64),
        np.array([0.60, 0.15, -0.05], dtype=np.float64),
        np.array([0.20, -0.30, 0.25], dtype=np.float64),
    ]
    actions = [
        np.array([0.42, 0.14, -0.09], dtype=np.float32),
        np.array([0.35, -0.19, 0.17], dtype=np.float32),
        np.array([0.28, -0.31, 0.26], dtype=np.float32),
    ]
    measured = np.array([1.0, 1.0, 0.0], dtype=np.float64)
    particles = [
        (np.array([0.52, -0.19, 0.23]), np.array([-0.35, 0.21, -0.14])),
        (np.array([-0.81, 0.34, -0.29]), np.array([0.18, -0.40, 0.12])),
    ]

    cam_base = vdp.VisualCameraState()
    for step in range(3):
        p, g, v, c, m = traj_pos[step], goals[step], vels[step], cmds[step], masks_seq[step]
        obs = make_obs(g, p, v, c, measured, 0.1, _rays_from_masks(m), particles)
        img_base, st_base = cam_base.observe(obs, m, p, g)
        cam_base.record_action(actions[step])

    img_t = torch.from_numpy(img_base[None])
    st_t = torch.from_numpy(st_base[None])
    act_t = torch.from_numpy(actions[-1][None])

    for (sx, sy, sz, swap) in vdp.CUBE_SYM_PERMS:
        cam_m = vdp.VisualCameraState()
        meas_m = measured[[0, 2, 1]] if swap else measured
        for step in range(3):
            p_m = _transform_vec3(traj_pos[step], sx, sy, sz, swap)
            g_m = _transform_vec3(goals[step], sx, sy, sz, swap)
            v_m = _transform_vec3(vels[step], sx, sy, sz, swap)
            c_m = _transform_vec3(cmds[step], sx, sy, sz, swap)
            m_m = _phys_mirror_masks(masks_seq[step], sx, sy, sz, swap)
            parts_m = [
                (_transform_vec3(off, sx, sy, sz, swap), _transform_vec3(rv, sx, sy, sz, swap))
                for off, rv in particles
            ]
            obs_m = make_obs(g_m, p_m, v_m, c_m, meas_m, 0.1, _rays_from_masks(m_m), parts_m)
            img_phys, st_phys = cam_m.observe(obs_m, m_m, p_m, g_m)
            cam_m.record_action(_transform_vec3(actions[step], sx, sy, sz, swap).astype(np.float32))

        img_sym, st_sym, act_sym = vdp.mirror_batch(
            img_t, st_t, act_t, sx=sx, sy=sy, sz=sz, swap=swap
        )
        np.testing.assert_array_equal(img_sym[0].numpy(), img_phys)
        np.testing.assert_allclose(st_sym[0].numpy(), st_phys, atol=1.0e-6)
        np.testing.assert_allclose(
            act_sym[0].numpy(),
            _transform_vec3(actions[-1], sx, sy, sz, swap),
            atol=1.0e-6,
        )

    points = np.array([[0.0, 0.0, 0.0], [1.8, 0.5, -0.3], [-1.2, -0.6, 0.4]], dtype=np.float64)
    edges = np.array([[0, 1], [0, 2]], dtype=np.int64)
    radii = np.array([0.36, 0.28, 0.26], dtype=np.float64)
    lb = ProjectedLumen(points, edges, radii, np.zeros(3)).local_masks(np.zeros(3))
    lm = ProjectedLumen(_transform_vec3(points, -1, 1, -1, True), edges, radii, np.zeros(3)).local_masks(np.zeros(3))
    assert np.mean(_phys_mirror_masks(lb, -1, 1, -1, True) == lm) > 0.975


def test_translation_invariance_particle_permutation_and_action_bounds():
    rng = np.random.default_rng(7)
    masks = (rng.random((2, 81, 81)) > 0.35).astype(np.uint8)
    obs = np.zeros(vdp.previous.FEATURE_COUNT, dtype=np.float32)
    obs[:3] = [1.2, -0.5, 0.8]
    obs[3:6] = [0.4, -0.2, 0.1]
    obs[6:9] = [0.5, -0.1, 0.2]
    obs[9:12] = 1.0
    obs[12] = 0.1
    obs[13:21] = 0.64
    slots = obs[21:56].reshape(5, 7)
    slots[0] = [1.0, 0.3, -0.1, 0.2, -0.2, 0.1, 0.0]
    slots[1] = [1.0, -0.5, 0.4, -0.2, 0.3, -0.2, 0.1]
    slots[2] = [1.0, 0.7, 0.2, -0.6, -0.1, 0.0, 0.4]

    shift = np.array([123.4, -56.7, 89.1], dtype=np.float64)
    cam_a, cam_b = vdp.VisualCameraState(), vdp.VisualCameraState()
    for p0 in (np.zeros(3, np.float64), np.array([0.2, -0.1, 0.05], np.float64)):
        g0 = p0 + obs[:3]
        ia, sa = cam_a.observe(obs, masks, p0, g0)
        ib, sb = cam_b.observe(obs, masks, p0 + shift, g0 + shift)
        cam_a.record_action([0.2, -0.1, 0.05])
        cam_b.record_action([0.2, -0.1, 0.05])
        np.testing.assert_array_equal(ia, ib)
        np.testing.assert_allclose(sa, sb, atol=1.0e-6)

    model = vdp.VisualDirectActorCritic().eval()
    img_t = torch.from_numpy(ia[None])
    st_a = torch.from_numpy(sa[None])
    st_perm = st_a.clone()
    parts = st_perm[:, :, vdp.EGO_DIM:].reshape(1, vdp.HISTORY, 5, vdp.PARTICLE_DIM)
    st_perm[:, :, vdp.EGO_DIM:] = parts[:, :, [2, 0, 4, 1, 3]].reshape(1, vdp.HISTORY, -1)

    with torch.no_grad():
        mu_a, v_a = model(img_t, st_a)
        mu_p, v_p = model(img_t, st_perm)
    torch.testing.assert_close(mu_a, mu_p)
    torch.testing.assert_close(v_a, v_p)

    extreme = torch.tensor([[100.0, -50.0, 25.0], [0.0, 0.0, 0.0]])
    decoded = vdp.decode_offset(extreme)
    norms = decoded.norm(dim=-1)
    assert float(norms.max()) < vdp.MAX_OFFSET_MM
    assert float(norms[1]) == 0.0


def test_decoupled_critic_warmup_leaves_actor_unchanged():
    torch.manual_seed(11)
    model = vdp.VisualDirectActorCritic()
    anchor = vdp.VisualDirectActorCritic()
    anchor.load_state_dict(model.state_dict())
    actor_before = {k: v.clone() for k, v in model.actor_net.state_dict().items()}
    std_before = model.log_std.detach().clone()

    actor_opt = torch.optim.AdamW(list(model.actor_net.parameters()) + [model.log_std], lr=1.0e-4)
    critic_opt = torch.optim.AdamW(model.critic_net.parameters(), lr=3.0e-4)
    rng = torch.Generator().manual_seed(3)

    img_np = np.random.randint(0, 10, size=(32, vdp.IMAGE_CHANNELS, 27, 27), dtype=np.uint8)
    st_np = np.random.randn(32, vdp.HISTORY, vdp.FRAME_DIM).astype(np.float32)
    with torch.no_grad():
        mu0 = model.act_mean(torch.from_numpy(img_np), torch.from_numpy(st_np))
        std0 = model.std()
        jitter = torch.randn_like(mu0) * 0.25
        act_t = mu0 + std0 * jitter
        logp_np = (-0.5 * (jitter / 1.0).square().sum(1) - std0.log().sum()).numpy().astype(np.float32)

    batch = dict(
        image=img_np,
        state=st_np,
        action=act_t.numpy().astype(np.float32),
        logp=logp_np,
        advantage=np.linspace(-1.0, 1.0, 32, dtype=np.float32),
        returns=np.linspace(-5.0, 6.0, 32, dtype=np.float32),
    )
    epochs, c_loss = vdp.fit_ppo(
        model, anchor, actor_opt, critic_opt, [batch], rng, torch.device('cpu'),
        critic_only=True, anchor_coef=1.0,
    )
    assert epochs == 0 and np.isfinite(c_loss)
    for k, v in model.actor_net.state_dict().items():
        torch.testing.assert_close(v, actor_before[k])
    torch.testing.assert_close(model.log_std.detach(), std_before)

    epochs2, a_loss = vdp.fit_ppo(
        model, anchor, actor_opt, critic_opt, [batch], rng, torch.device('cpu'),
        critic_only=False, anchor_coef=1.0,
    )
    assert epochs2 >= 1 and np.isfinite(a_loss)
    changed = any(
        not torch.allclose(v, actor_before[k]) for k, v in model.actor_net.state_dict().items()
    )
    assert changed
