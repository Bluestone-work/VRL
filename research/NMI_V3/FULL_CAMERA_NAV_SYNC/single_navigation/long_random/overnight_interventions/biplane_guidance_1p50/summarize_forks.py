"""Pair three guidance conditions by route and audit routes with equivalent instructions."""
import csv
import json
from collections import Counter
from evaluate import ARMS, OUT, exp


def read(name):
    with (OUT/name).open() as handle:
        return list(csv.DictReader(handle))


def outcome(row):
    return row['ending']


def main():
    panel=json.loads((exp.OUT/'panels.json').read_text())['confirm']
    geometry={int(r['index']):r for r in read('route_geometry.csv')}
    rows=read('paired_routes.csv')+read('forks_routes.csv')
    results={(r['method'],int(r['index']),r['guidance']):r for r in rows}
    assert len(results)==len(rows)==768*3*3
    ids=[c['index'] for c in panel]
    counts={i:int(geometry[i]['interior_junction_stations']) for i in ids}
    nfull={i:int(geometry[i]['intermediate_points']) for i in ids}
    # Every interior junction is mandatory in the original guide generator.
    assert all(0<=counts[i]<=nfull[i] for i in ids)
    same=('ending','wall','particle','decisions','changes','time_s')
    for c in panel:
        i=c['index']
        for arm in ARMS:
            t,f,w=(results[arm,i,g] for g in ('target','forks','waypoints'))
            assert all(all(str(c[k])==r[k] for k in c) for r in (t,f,w))
            if counts[i]==0: assert all(f[k]==t[k] for k in same)
            if counts[i]==nfull[i]: assert all(f[k]==w[k] for k in same)
    summaries=[]
    for arm in ARMS:
        for subset,indices in [('all',ids),('with_junction',[i for i in ids if counts[i]]),
                               ('without_junction',[i for i in ids if not counts[i]])]:
            groups=[[results[arm,i,g] for i in indices] for g in ('target','forks','waypoints')]
            a,b,c=[[outcome(r)=='success' for r in group] for group in groups]
            tally=Counter(outcome(r) for r in groups[1])
            gain=sum(b)-sum(a)
            full_gain=sum(c)-sum(a)
            summaries.append(dict(method=arm,subset=subset,routes=len(indices),target=sum(a),forks=sum(b),full=sum(c),
                additional_over_target=sum(y and not x for x,y in zip(a,b)),
                lost_vs_target=sum(x and not y for x,y in zip(a,b)),
                only_full_vs_forks=sum(z and not y for y,z in zip(b,c)),
                only_forks_vs_full=sum(y and not z for y,z in zip(b,c)),
                net_fraction_of_full_gain=gain/full_gain if full_gain else '',
                wall=sum(r['wall']=='True' for r in groups[1]),particle=sum(r['particle']=='True' for r in groups[1]),
                collision=tally['collision'],timeout=tally['timeout'],lost=tally['lost']))
    exp.table(OUT/'forks_comparison.csv',summaries)
    print('geometry',sum(counts.values()),sum(nfull.values()),sum(not c for c in counts.values()),
          sum(counts[i]==nfull[i] for i in ids))
    for s in summaries:
        if s['subset']=='all' or s['method']=='rule': print(s)
    names={'rule':'局部几何规则','optical':'视觉残差 DQN','risk_aware':'风险加权 DQN'}
    text=['# 仅在分叉中心设置中间阶段点','',
        '在原有 768 条路线和 1.50 mm/s 驱动上限上新增 2,304 次闭环测试。每次按路线顺序，只向控制器提供下一个度数至少为 3 的内部节点投影坐标；最后一个引导点是最终靶点。起点和终点不重复计作中间节点。分叉出口点和普通弯道点均从该组删除。双目帧的渲染及检测、动作保持、时限、随机种子及冻结权重同上一轮，终点组和完整引导组使用上轮相同面板的逐路线记录。','',
        '|方法|只给终点|分叉中心＋终点|完整引导|分叉组相对终点组的新增成功 / 原成功变失败|',
        '|---|---:|---:|---:|---:|']
    for r in summaries:
        if r['subset']=='all':
            cells=[f"{r[k]}/768（{100*r[k]/768:.2f}%）" for k in ('target','forks','full')]
            text.append('| '+' | '.join([names[r['method']],*cells,f"{r['additional_over_target']} / {r['lost_vs_target']}"])+' |')
    text+=['',f"全测试集共有 {sum(counts.values())} 个中间分叉节点，完整引导有 {sum(nfull.values())} 个中间点，均按每条路线分别计数。{sum(not c for c in counts.values())} 条没有内部叉点的路线，在分叉组和终点组中逐条复现相同的结局、碰撞标记、计分时间及动作计数；{sum(counts[i]==nfull[i] for i in ids)} 条分叉组与完整组引导一致的路线也通过同一核对。",'',
        '所有引导点都由预先给定的任务路线生成。局部控制仍使用合成双目视觉，每次切换阶段点后以同一跟踪器控制。此对照不能单独分离弯道点和分叉出口点的贡献。','',
        '[逐路线结果](forks_routes.csv) · [配对及分组统计](forks_comparison.csv)']
    (OUT/'FORKS.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__': main()
