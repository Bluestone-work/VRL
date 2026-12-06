"""Write a single acceptance report as overnight PPO jobs finish."""

import argparse
from pathlib import Path
import time

from scripts.v3.train_direct_visual_ppo import MODES, previous, rp


def summarize(root, artifact):
    lines = ['# 纯连续 PPO 夜间训练验收', '',
             '每组使用完整血管仿真回合训练，PPO 直接输出三维位移。'
             '每组目标为至少 100 万次策略决策。', '',
             '| 训练组 | PPO 决策数 | 原路线 28 障碍 | 原路线 48 障碍 | 160 条新路线 28 障碍 | 160 条新路线 48 障碍 |',
             '|---|---:|---:|---:|---:|---:|']
    finished = 0
    progress = {}
    for mode in MODES:
        folder = root / mode
        marker, status = folder / 'complete.json', folder / 'exit_status'
        current = folder / 'progress.json'
        steps = rp.exp.load(current)['decisions'] if current.exists() else 0
        if not marker.exists():
            failed = status.exists() and status.read_text().strip() != '0'
            lines.append(f'| {mode} | {steps:,} | {"见 run.log" if failed else "进行中"} | — | — | — |')
            finished += int(failed)
            progress[mode] = dict(decisions=steps, status='failed' if failed else 'running')
            continue
        complete = rp.exp.load(marker)
        tested = complete['tested']
        if complete['decisions'] < 1_000_000 or tested['decisions'] != complete['decisions']:
            raise ValueError(f'{mode} evaluation did not use a million-step model')
        if rp.cam.digest(folder / tested['file']) != tested['sha256']:
            raise ValueError(f'{mode} tested checkpoint differs from the recorded hash')
        repeat = rp.exp.load(folder / 'test_summary.json')
        fresh = rp.exp.load(folder / 'fresh_routes.json')
        groups = {}
        scores = []
        for count in ('28', '48'):
            rows = rp.exp.load(artifact / f'fresh_{count}_paired.json')
            study = fresh[count]
            controls = {arm: [rows[str(r['index'])][arm] for r in study]
                        for arm in ('base', 'rule', 'rl', 'original_ppo', 'refined_ppo')}
            groups[count] = {arm: previous.summary(records, study) for arm, records in controls.items()}
            score = repeat[count]['refined_ppo']
            scores.append(f"{score['safe']}/{score['n']} ({score['success_pct']:.2f}%)")
        for count in ('28', '48'):
            score = groups[count]['rule']
            scores.append(f"{score['safe']}/{score['n']} ({score['success_pct']:.2f}%)")
        rp.exp.save(folder / 'fresh_paired_summary.json', groups)
        lines.append(f"| {mode} | {complete['decisions']:,} | " + ' | '.join(scores) + ' |')
        finished += 1
        progress[mode] = dict(**complete, status='complete')
    lines.extend(('', '表中指标为安全到靶率。原路线每档采用 768 条相同路线，新路线每档采用 160 条。',
                  '各组目录内有训练进度、测试权重文件名、逐路线结果和配对比较。', ''))
    report = root / '夜间训练验收.md'
    temporary = report.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines))
    temporary.replace(report)
    rp.exp.save(root / 'status.json', progress)
    return finished == len(MODES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('artifact', type=Path, help='Directory with the prior fresh paired reports')
    args = parser.parse_args()
    while not summarize(args.root, args.artifact):
        time.sleep(60)


if __name__ == '__main__':
    main()
