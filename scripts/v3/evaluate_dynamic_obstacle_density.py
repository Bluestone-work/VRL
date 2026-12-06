"""Rerun the frozen QR-DQN/PPO navigation panel with route-seeded tracers."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from scripts.v3 import camera_world_replay as rp
from scripts.v3.full_navigation_episode import scene_graph
from scripts.v3.report_camera_residual import paired


COUNTS = (8, 28, 48)
PANEL = rp.OUT / 'counterfactual_gate' / 'route_sets.json'
BASELINE = rp.OUT / 'passage_ablation' / 'rows.json'
GIF_CASE = 8154756


def route_particles(scene, row, cluster):
    points = scene.geometry[row['paths'][cluster]]
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 0]]
    steps = np.diff(points, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    arc = np.r_[0, np.cumsum(lengths)]
    scale = min(1., arc[-1] / 10.)
    centres = np.linspace(2.8 * scale, arc[-1] - 2.0 * scale, 10)
    starts = scene.geometry[row['starts']]
    probe = scene.probe
    pr = probe.config.particle_radius_mm
    rr = probe.config.robot_radius_mm
    transport = probe.transport
    slots = ((-.45, .27), (-.15, .50), (.15, .69), (.45, .38))
    added = np.empty((10, 4, 3))
    placed = list(scene.particles)
    adjusted = 0

    # Place the 20 shared tracers first, so the two challenge layouts are nested.
    for slot_pair in ((0, 2), (1, 3)):
        for group, centre in enumerate(centres):
            for slot in slot_pair:
                offset, fraction = slots[slot]
                for attempt in range(65):
                    longitudinal = 0 if attempt == 0 else ((attempt - 1) // 8 - 3) * .06
                    s = centre + (offset + longitudinal) * scale
                    j = int(np.searchsorted(arc, s, side='right') - 1)
                    direction = steps[j] / lengths[j]
                    axis = points[j] + direction * (s - arc[j])
                    normal = np.cross(direction, np.eye(3)[np.argmin(abs(direction))])
                    normal /= np.linalg.norm(normal)
                    other = np.cross(direction, normal)
                    edge = transport.nearest_edges(axis[None])
                    _, lumen, _, _ = transport.coordinates(axis[None], edge, probe.solution)
                    angle = group * 2.399963 + slot * np.pi / 2
                    angle += (attempt % 8) * 2.399963
                    position = axis + fraction * (lumen[0] - pr) * (
                        np.cos(angle) * normal + np.sin(angle) * other)
                    edge = transport.nearest_edges(position[None])
                    _, radius, radial, _ = transport.coordinates(position[None], edge, probe.solution)
                    if (radius[0] > radial[0] + pr
                            and np.linalg.norm(starts - position, axis=1).min() > rr + pr
                            and np.linalg.norm(np.asarray(placed) - position, axis=1).min() > 2 * pr):
                        added[group, slot] = position
                        placed.append(position)
                        adjusted += int(attempt > 0)
                        break
                else:
                    raise ValueError(f"Cannot place particle on route {row['id']}, group {group}, slot {slot}")
    return added, adjusted


def rollout(row, flow, team, case):
    controller = rp.CameraController(lambda _: 1)
    result, _, _ = rp.exp.nav.episode(
        row, flow, team, 'rule', 12, None, rp.exp.nav.SEED + case['index'],
        first_contact_ends=True, image_guidance='forks', active_speed_mm_s=1.50,
        candidate_transform=controller.transform)
    ending = result['ending']
    assert result['safe'] == (ending == 'success')
    assert ending in ('success', 'collision', 'timeout', 'lost')
    assert (ending == 'collision') == bool(
        result['wall_s'] > 0 or result['particle_s'] > 0 or result['particle_events'] > 0)
    return dict(**case, ending=ending, actual_s=result['elapsed_s'], time_s=result['time_s'],
                wall_s=result['wall_s'], particle_s=result['particle_s'],
                particle_events=result['particle_events'])


def trial(job):
    case, baseline = job
    index = case['index']
    row, team, flow = rp.exp.nav.random_route(index, 'test')
    cluster = int(team[-1])
    identity = dict(index=index, scene_seed=row['task']['seed'], anatomy=row['task']['anatomy'],
                    start=row['starts'][cluster], target=row['targets'][cluster], flow=flow)
    rp.prior.old.checked([identity], [case])
    scene, _ = scene_graph(json.dumps(row['task'], sort_keys=True))
    assert len(scene.particles) == COUNTS[0]
    added, adjusted = route_particles(scene, row, cluster)
    records = {8: rollout(row, flow, team, case)}
    for key in ('ending', 'actual_s', 'time_s'):
        assert records[8][key] == baseline[key], (index, key, records[8][key], baseline[key])
    for count in COUNTS[1:]:
        task = dict(row['task'], obstacles=count)
        challenge, _ = scene_graph(json.dumps(task, sort_keys=True))
        for first, second in (
            (challenge.geometry, scene.geometry), (challenge.targets, scene.targets),
            (challenge.probe.episode_flow_multiplier, scene.probe.episode_flow_multiplier),
            (challenge.probe.solution['radius_mm'], scene.probe.solution['radius_mm']),
            (challenge.probe.flow_model.driving_pressure, scene.probe.flow_model.driving_pressure),
        ):
            assert np.array_equal(first, second), (index, count)
        selected = added[:, ::2] if count == 28 else added
        layout = np.concatenate((scene.particles, selected.reshape(-1, 3)))
        assert len(layout) == count
        challenge_row = dict(row, task=task, base=challenge.base_task_hash,
                             challenge_particles_mm=layout)
        records[count] = rollout(challenge_row, flow, team, case)
    if index == GIF_CASE:
        for count, elapsed in ((8, 25.2), (28, 4.7), (48, 15.5)):
            assert abs(records[count]['actual_s'] - elapsed) < 1e-7
        assert [records[count]['particle_events'] for count in COUNTS] == [0, 1, 1]
    return dict(route_mm=row['length_mm'][cluster], adjusted_positions=adjusted, records=records)


def summary(control, study):
    stats = paired(control, study)
    types = Counter()
    for row in study:
        if row['ending'] == 'collision':
            particle = row['particle_events'] > 0 or row['particle_s'] > 0
            wall = row['wall_s'] > 0
            types['wall_and_particle' if wall and particle else 'particle_only' if particle else 'wall_only'] += 1
    return dict(**stats, success_pct=100 * stats['safe'] / stats['n'],
                collision_types={key: types[key] for key in ('particle_only', 'wall_only', 'wall_and_particle')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--smoke', action='store_true', help='Run the GIF route and one route per anatomy.')
    args = parser.parse_args()
    cases = rp.exp.load(PANEL)['test']
    baselines = [row['mix'] for row in rp.exp.load(BASELINE)]
    rp.prior.old.checked(baselines, cases)
    assert len(cases) == len({row['index'] for row in cases}) == 768
    jobs = list(zip(cases, baselines, strict=True))
    if args.smoke:
        examples = {case['anatomy']: (case, baseline) for case, baseline in jobs}
        jobs = [next(job for job in jobs if job[0]['index'] == GIF_CASE), *examples.values()]
    args.output.mkdir(parents=True, exist_ok=True)
    rp.cam.fix_json(args.output / 'protocol.json', dict(
        panel_sha256=rp.cam.digest(PANEL), baseline_sha256=rp.cam.digest(BASELINE),
        script_sha256=rp.cam.digest(__file__), n_routes=len(jobs),
        model_sha256={p.name: rp.cam.digest(p) for p in (rp.sim.PASSAGE, rp.sim.PARENT, rp.PPO, rp.QR)},
        obstacle_counts=COUNTS,
        placement='Keep eight original moving tracers. Add two or four tracers in each of '
                  'ten groups along route arclength. Scale endpoint margins and group span '
                  'by min(1, route length / 10 mm). Keep layout nested and check new tracers '
                  'fit the lumen and have no initial overlap with a tracer or release point.',
        evaluation='Frozen equal QR-DQN/PPO blend, original panel seed, flow, deadline, camera '
                   'and contact termination. The eight-tracer rerun must match the archived '
                   'outcome and actual/scored time for every route.'))
    rp.cam.single_thread()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=rp.cam.single_thread) as pool:
        results = []
        for result in pool.map(trial, jobs, chunksize=1):
            results.append(result)
            if len(results) % 32 == 0 or len(results) == len(jobs):
                print(f'{len(results)}/{len(jobs)} paired routes finished', flush=True)
    by_count = {count: [row['records'][count] for row in results] for count in COUNTS}
    groups = {'overall': list(range(len(jobs)))}
    for field in ('anatomy', 'flow'):
        for value in sorted({row[field] for row in by_count[8]}):
            groups[f'{field}/{value}'] = [i for i, row in enumerate(by_count[8]) if row[field] == value]
    stats = {
        group: {count: summary([by_count[8][i] for i in indices],
                               [by_count[count][i] for i in indices]) for count in COUNTS}
        for group, indices in groups.items()
    }
    fields = ('ending', 'actual_s', 'time_s', 'wall_s', 'particle_s', 'particle_events')
    with (args.output / 'paired_routes.csv').open('w', newline='', encoding='utf-8-sig') as out:
        writer = csv.writer(out)
        writer.writerow([*rp.exp.ID, 'route_mm', 'adjusted_positions',
                         *(f'{field}_{count}' for count in COUNTS for field in fields)])
        for result in results:
            rows = result['records']
            writer.writerow([*(rows[8][key] for key in rp.exp.ID), result['route_mm'],
                             result['adjusted_positions'],
                             *(rows[count][field] for count in COUNTS for field in fields)])
    payload = dict(by_group=stats, gif_case=next(row for row in results if row['records'][8]['index'] == GIF_CASE),
                   adjusted_routes=sum(row['adjusted_positions'] > 0 for row in results),
                   baseline_reproduced=len(results))
    rp.exp.save(args.output / 'summary.json', payload)
    print(json.dumps(stats['overall'], ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
