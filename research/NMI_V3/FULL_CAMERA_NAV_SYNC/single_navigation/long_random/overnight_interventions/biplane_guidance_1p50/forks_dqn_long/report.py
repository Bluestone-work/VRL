"""Verify completed fork-centre fine-tuning and summarize route-paired outcomes."""
from collections import Counter
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent
def load_csv(path):
    with path.open() as handle: return list(csv.DictReader(handle))
rows=json.loads((out/'confirm.json').read_text())
validation=load_csv(out/'validation.csv')
metrics=load_csv(out/'comparison.csv')
sel=json.loads((out/'selection.json').read_text())
assert len(validation)==11 and [int(r['episodes']) for r in validation]==list(range(0,10001,1000))
assert len(rows)==len({r['index'] for r in rows})==768
assert int(max(validation[1:],key=lambda r:(int(r['safe']),-int(r['collision']),-float(r['mean_scored_s']),-int(r['episodes'])))['episodes'])==sel['episodes']
train=[r for path in sorted((out/'batches').glob('*.json')) for r in json.loads(path.read_text())]
assert len(train)==10000
panels=json.loads((out.parent.parent/'panels.json').read_text())
def key(r):return (r['anatomy'],r['start'],r['target'])
assert not {key(r) for r in train}.intersection(key(r) for r in panels['validation']+panels['confirm'])
archive=load_csv(out.parent/'forks_routes.csv')
indexed={(r['method'],int(r['index'])):r for r in archive}
series=[]
for arm,name in [('rule','局部几何规则'),('optical','原冻结 DQN'),('trained','分叉专项 DQN')]:
    group=rows if arm=='trained' else [indexed[arm,r['index']] for r in rows]
    counts=Counter(r['ending'] for r in group)
    wall=sum(str(r['wall'])=='True' for r in group)
    particle=sum(str(r['particle'])=='True' for r in group)
    series.append((name,counts['success'],wall,particle,counts['timeout'],counts['lost']))
    if arm!='trained':
        wins=sum(r['ending']=='success' and b['ending']!='success' for r,b in zip(rows,group))
        losses=sum(r['ending']!='success' and b['ending']=='success' for r,b in zip(rows,group))
        log=next(m for m in metrics if m['reference']==arm)
        assert (wins,losses)==(int(log['rescued']),int(log['sacrificed']))
fig,axes=plt.subplots(2,1,layout='constrained',figsize=(7.4,6.2))
block=200
rates=[sum(r['ending']=='success' for r in train[k:k+block])/block for k in range(0,len(train),block)]
axes[0].plot(range(block,len(train)+1,block),rates,color='#1c7293')
axes[0].set(ylabel='Training safe arrival rate',xlabel='Additional training episodes')
axes[1].plot([int(r['episodes']) for r in validation],[int(r['safe'])/192 for r in validation],marker='o',color='#307750')
axes[1].axvline(sel['episodes'],ls='--',lw=1,color='0.45')
axes[1].set(ylabel='Validation safe arrival rate',xlabel='Additional training episodes')
for ax in axes: ax.grid(alpha=.2)
fig.savefig(out/'learning_curves.png',dpi=145)
lines=['# 分叉中心与终点引导下的无规则加分 Double DQN','',
       '从冻结的视觉残差 DQN（上一轮第 10,000 回合）继续训练 10,000 个完整回合，共 24,000 次梯度更新。单个训练种子为 11301。只提供沿途分叉中心和终点，驱动速度上限为 1.50 mm/s。输入来自双视角模拟相机及任务标注。策略保留视觉基础评分、可学习残差及规则推荐动作的输入标记；额外规则加分为零。使用均匀的随机路线和带优先级的经验回放。模拟器物理量用于训练奖励和成绩判定。','',
       f"每 1,000 回合在固定的 192 条验证路线上评估，按安全到达、碰撞、计分时间、较早轮次选择新增训练后的模型。选中新增第 {sel['episodes']:,} 回合，验证安全到达 {sel['safe']}/192。最后在沿用的 768 条比较路线上配对测试。", '',
       '|方法|安全到达|触壁|碰动态粒子|超时|失团|','|---|---:|---:|---:|---:|---:|']
for name,safe,wall,part,time,lost in series:
    lines.append(f'|{name}|{safe}/768（{100*safe/768:.2f}%）|{wall}|{part}|{time}|{lost}|')
junctions={int(r['index']):int(r['interior_junction_stations']) for r in load_csv(out.parent/'route_geometry.csv')}
lines+=['','|路线分组|条数|规则安全到达|原冻结 DQN|专项 DQN|','|---|---:|---:|---:|---:|']
for subset,name in [(True,'经过内部叉点'),(False,'没有内部叉点')]:
    group=[r for r in rows if bool(junctions[r['index']])==subset]
    safe=[sum(indexed[arm,r['index']]['ending']=='success' for r in group) for arm in ('rule','optical')]
    safe.append(sum(r['ending']=='success' for r in group))
    lines.append(f"|{name}|{len(group)}|{safe[0]}|{safe[1]}|{safe[2]}|")
for log in metrics:
    name='几何规则' if log['reference']=='rule' else '原冻结 DQN'
    lines+=['',f"相对{name}，新增成功 {log['rescued']} 条，原成功变失败 {log['sacrificed']} 条。"]
if sel['episodes']==10000:
    lines+=['','验证集选中的模型就是第 10,000 回合的最终模型，二者测试结果相同。']
lines+=['',f"[验证选中的权重](optical_forks_{sel['episodes']}.pt) · [配对统计](comparison.csv) · [学习曲线](learning_curves.png) · [逐路线记录](confirm.json)"]
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
