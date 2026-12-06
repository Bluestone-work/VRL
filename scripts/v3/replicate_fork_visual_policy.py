"""Prospective second-panel comparison of the frozen seed-9041 policy."""
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import fork_visual_policy_search as exp
from scripts.v3.report_fork_visual_policy import compare

OUT = exp.OUT / 'replication'
KEY = (exp.route_key, lambda r: int(r['scene_seed']))


def blocklists():
    excluded = [set(), set()]

    def exclude(rows):
        for r in rows:
            for key, values in zip(KEY, excluded):
                values.add(key(r))

    for path in sorted(exp.nav.OUT.rglob('panels.json')):
        for rows in exp.load(path).values():
            if isinstance(rows, list) and rows and isinstance(rows[0], dict) and all(k in rows[0] for k in exp.ID[1:5]):
                exclude(rows)
    for name in ('dqn_plateau/additional_panel.json', 'dqn_10000/confirm_panel.json',
                 'flow_observations/new_routes.json'):
        exclude(exp.load(exp.nav.OUT / name))
    with (exp.nav.OUT / 'test_manifest.csv').open() as file:
        exclude(csv.DictReader(file))
    return excluded


def panel():
    path = OUT / 'cases.json'
    excluded = blocklists()
    if path.exists():
        rows = exp.load(path)
    else:
        rows = []
        index = 2237000
        local = [set(), set()]
        with ProcessPoolExecutor(max_workers=12) as pool:
            while len(rows) < 768:
                for r in pool.map(exp.route_info, range(index, index + 256), chunksize=4):
                    if any(key(r) in seen or key(r) in used for key, seen, used in zip(KEY, excluded, local)):
                        continue
                    rows.append(r)
                    for key, used in zip(KEY, local):
                        used.add(key(r))
                    if len(rows) == 768:
                        break
                index += 256
        exp.save(path, rows)
    if len(rows) != 768 or any({key(r) for r in rows} & seen or len({key(r) for r in rows}) != len(rows)
                               for key, seen in zip(KEY, excluded)):
        raise ValueError('The replication panel contains an overlapping route or scene')
    return rows


def run():
    OUT.mkdir(exist_ok=True)
    lock = exp.load(exp.OUT / 'selection.json')
    if hashlib.sha256(Path(exp.__file__).read_bytes()).hexdigest() != lock['script_sha256']:
        raise ValueError('The policy implementation changed')
    trained = max((c for c in lock['candidates'] if c['name'].startswith('s9041_')),
                  key=lambda c: exp.ranking(c['metrics']))
    fixed = lock['fixed']
    rows = panel()
    design = dict(candidate=trained, fixed=fixed, cases_sha256=hashlib.sha256((OUT / 'cases.json').read_bytes()).hexdigest(),
                  selection='Seed 9041 chosen after first confirmation. Weights and comparison fixed before this cohort.',
                  primary='First-contact-free success, learned versus fixed, two-sided exact McNemar at 0.05',
                  secondary='Original visual rule, paired gains and losses, same task and physics')
    path = OUT / 'protocol.json'
    if path.exists() and exp.load(path) != design:
        raise ValueError('The replication protocol changed')
    exp.save(path, design)
    arms = [('rule', 'rule', None), ('fixed', fixed['mode'], fixed['weights']),
            ('learned', trained['mode'], trained['weights'])]
    # Each arm has its own output file; submit the three sets to a common worker pool.
    out = {}
    with ProcessPoolExecutor(max_workers=18) as pool:
        pending = {}
        for name, kind, weights in arms:
            path = OUT / f'{name}.json'
            if path.exists():
                out[name] = exp.load(path)
            else:
                pending[name] = [pool.submit(exp.episode, (r['index'], 'test', kind, weights)) for r in rows]
        for name, jobs in pending.items():
            out[name] = [j.result() for j in jobs]
            exp.save(OUT / f'{name}.json', out[name])
    for data in out.values():
        if any(any(r[k] != p[k] for k in exp.ID) for r, p in zip(data, rows, strict=True)):
            raise ValueError('Unexpected route identity')
    primary = compare(out['fixed'], out['learned'])
    secondary = compare(out['rule'], out['learned'])
    fixed_vs_rule = compare(out['rule'], out['fixed'])
    exp.save(OUT / 'summary.json', dict(learned_vs_fixed=primary, learned_vs_rule=secondary, fixed_vs_rule=fixed_vs_rule))
    counts = {k:sum(r['ending']=='success' for r in v) for k,v in out.items()}
    doc = ['# 第二批独立路线复测', '',
           f"验证集选出的种子 9041 策略在第一批确认中达到 500/768。依据该结果选择此种子，在第二批全新场景上冻结权重复测。"
           f"同一解剖的起终点组合与第一批无重叠。唯一主比较是学习转向对固定参数转向，采用双侧精确 McNemar 检验。",
           '', '| 策略 | 安全到靶 | 救回原失败 | 丢失原成功 |',
           '|---|---:|---:|---:|', f"| 原视觉规则 | {counts['rule']}/768 | 0 | 0 |",
           f"| 固定转向 | {counts['fixed']}/768 | {fixed_vs_rule['rescues']} | {fixed_vs_rule['losses']} |",
           f"| 冻结种子 9041 | {counts['learned']}/768 | {secondary['rescues']} | {secondary['losses']} |", '',
           f"相对固定转向，学习策略救回 {primary['rescues']} 条，丢失 {primary['losses']} 条，"
           f"净差 {(primary['safe']-primary['baseline_safe'])*100/len(rows):+.2f} 个百分点，配对 p 值为 {primary['paired_p']:.4g}。"
           f"相对原视觉规则，原成功路线保留率为 {secondary['retention']:.1%}。", '',
           '[冻结协议](protocol.json) · [路线清单](cases.json) · [完整配对统计](summary.json)']
    (OUT / 'REPORT.md').write_text('\n'.join(doc)+'\n')
    print(counts, primary, flush=True)


if __name__ == '__main__':
    run()
