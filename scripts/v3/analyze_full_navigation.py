"""Verify the paired full-route runs and export task-level summaries and six figures."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.v3.full_navigation_panel import OUT, PROFILES, SEEDS, SWITCH_S, identify
from scripts.v3.run_full_navigation import FRAME_BUDGET, ROUNDS

METHOD = ["rule", "mpc", "dqn", "ppo"]
LABEL = ["Visual rule", "Visual MPC", "DQN12", "PPO / IPPO12"]
COLORS = ["#506777", "#188978", "#cc703d", "#7161a8"]
METRICS = ["safe", "success", "time_s", "conflict", "violation_s", "released", "wall_s",
           "particle_s", "particle_events", "lost", "ratio_mean", "ratio_max"]


def read_run(name):
    df = pd.DataFrame([json.loads(s) for s in (OUT / f"{name}.jsonl").read_text().splitlines()])
    df["released"] = df.release_s.map(lambda slots: sum(x is not None for x in slots))
    df["conflict"] = pd.to_numeric(df.conflict, errors="coerce").astype(float)
    df["unit"] = np.where(df.team == "pair", "pair", "single")
    return df


def summarize(df, cols):
    gb = df.groupby(cols, sort=False)
    return gb[METRICS].mean().join(gb.size().rename("runs")).join(
        gb.task.nunique().rename("tasks")).reset_index()


def verify(panel, runs, train):
    for split, rows in panel.items():
        for row in rows:
            assert row["id"] == identify({k:v for k,v in row.items() if k != "id"})
            for s, t, path, keys in zip(row["starts"], row["targets"], row["paths"], row["keys"]):
                assert path[0] == keys[0] == s and path[-1] == keys[-1] == t
    bases = [r["base"] for rows in panel.values() for r in rows]
    assert len(bases) == len(set(bases))
    sources = [(r["task"]["anatomy"],r["task"]["seed"]) for rows in panel.values() for r in rows]
    assert len(sources) == len(set(sources))
    counts = train.groupby(["method","seed","round"])["steps"].sum()
    assert len(counts) == 2*len(SEEDS)*ROUNDS and (counts == 6*FRAME_BUDGET).all()
    valid_tasks = {r["id"] for r in panel["test"]}
    for name, expected in [("classical",288),("test",1440),("validation",120),("ablations",612),("transfer",96)]:
        df = runs[name]
        assert len(df) == expected, (name,len(df))
        cols = ["task","team","flow","method","seed","round","ablation"]
        assert not df.duplicated(cols).any()
        assert set(df.task) == (valid_tasks if name != "validation" else {r["id"] for r in panel["validation"]})
        assert (~df.safe | df.success).all() and (df.loc[df.safe,["wall_s","particle_s","particle_events"]] == 0).all().all()
        assert df[df.unit == "single"].conflict.isna().all()
        assert np.allclose(df.loc[~df.success,"time_s"],df.loc[~df.success,"deadline_s"])
        for r in df.itertuples():
            ids = [0,1] if r.unit=="pair" else [int(r.team[-1])]
            assert r.success == (all(r.arrival_s[i] is not None for i in ids) and not r.lost)
            assert all(r.release_s[i] is not None for i in ids if r.arrival_s[i] is not None)
    main = pd.concat([runs["test"],runs["classical"]],ignore_index=True)
    assert (main.groupby(["task","team","flow","method"]).size().unstack() ==
            pd.Series({"dqn":5,"mpc":1,"ppo":5,"rule":1})).all().all()
    assert main.groupby(["task","team"]).deadline_s.nunique().max() == 1
    prefix = {}
    both = 0
    for r in main.itertuples():
        with np.load(OUT/"traces"/r.trace) as file:
            a = file["trace"]
        assert a.shape == (r.steps,18) and np.isfinite(a).all()
        assert np.linalg.norm(a[:,9:12],axis=1).max() < 1.00001
        if r.flow in ("weak","jump"):
            k = (r.task,r.team,r.method,r.seed)
            sig = hashlib.sha256(a[a[:,0]<SWITCH_S-1.e-5].tobytes()).digest()
            if k in prefix:
                assert sig == prefix.pop(k)
                both += 1
            else:
                prefix[k] = sig
    assert not prefix and both == 432
    return main


def intervals(main):
    # First average seeds, flows, and (for singles) target slots within each base task.
    # Matched anatomical clusters are resampled as whole units across all methods.
    keys = ["anatomy","task","unit","method"]
    cells = main.groupby(keys)[["safe","success","time_s","conflict"]].mean().reset_index()
    rng = np.random.default_rng(20261129)
    records = []
    for unit, group in cells.groupby("unit"):
        for metric in ("safe","success","time_s","conflict"):
            if unit == "single" and metric == "conflict":
                continue
            m = group.groupby(["anatomy","method"])[metric].sum().unstack()[METHOD].to_numpy()
            counts = group.groupby("anatomy").task.nunique().to_numpy()
            ix = rng.integers(len(m), size=(10000,len(m)))
            for j, method in enumerate(METHOD):
                delta = m[:,j]-m[:,1]
                lo,hi = np.quantile(delta[ix].sum(axis=1)/counts[ix].sum(axis=1),[.025,.975])
                records.append(dict(unit=unit,metric=metric,method=method,ref="mpc",
                                    delta=delta.sum()/counts.sum(),lo=lo,hi=hi,anatomies=len(m)))
    return pd.DataFrame(records)


def matched_pairs(main):
    cols = ["task","flow","method","seed"]
    flags = main.pivot(index=cols,columns="team",values="success")
    pairs = main[main.team=="pair"].set_index(cols).copy()
    pairs["both_solo"] = flags.single0 & flags.single1
    return summarize(pairs.reset_index(), ["both_solo","method"])


def jump_stats(main):
    records = []
    for (m,t), group in main[main.flow=="jump"].groupby(["method","unit"]):
        rec = [x for lst in group.recovery_s for x in lst]
        disp = [x for lst in group.back_mm for x in lst]
        ok = [x for x in rec if x is not None]
        records.append(dict(method=m,unit=t,exposed=len(rec),recovered=len(ok),nonrecovered=len(rec)-len(ok),
                            recovery_fraction=len(ok)/len(rec),median_recovery_s=np.median(ok) if ok else np.nan,
                            mean_back_mm=np.mean(disp),max_back_mm=max(disp)))
    return pd.DataFrame(records)


def figure_set(main, abl, change, solo_pair, panel, independent):
    dest = OUT/"figures"
    dest.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"svg.fonttype":"none","figure.dpi":120})
    collection = PdfPages(dest/"full_navigation_figures.pdf")
    def save(fig, stem):
        collection.savefig(fig,bbox_inches="tight")
        for ext in ["pdf","png"]:
            fig.savefig(dest/f"{stem}.{ext}",bbox_inches="tight",dpi=190)
        plt.close(fig)
    def bars(ax, df, col, label, pct=True):
        y = df.set_index("method")[col].reindex(METHOD)
        ax.bar(np.arange(4), y*(100 if pct else 1), color=COLORS, width=.68)
        ax.set_xticks(np.arange(4),LABEL, rotation=15, ha="right")
        ax.set_ylabel(label)
        if pct:
            ax.set_ylim(0,100)
    fig, ax = plt.subplots(figsize=(8.4,5),layout="constrained")
    testrows=panel["test"]
    for i,r in enumerate(testrows):
        for j,(length,up) in enumerate(zip(r["length_mm"],r["up_mm"])):
            x=i+(j-.5)*.33
            ax.bar(x,length-up,width=.3,color="#6597ae",label="Downstream" if i==j==0 else None)
            ax.bar(x,up,bottom=length-up,width=.3,color="#c77b43",label="Upstream" if i==j==0 else None)
    ax.set_xticks(range(len(testrows)),[f"{r['task']['anatomy']}\n{r['kind']}" for r in testrows],
                  rotation=55,ha="right",fontsize=8)
    ax.set_ylabel("Full vessel path (mm)")
    ax.set_title("Two assigned routes per test task")
    ax.legend(frameon=False)
    save(fig,"01_test_routes")
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    ss=main[main.unit=="single"]
    for ax,metric,title in zip(axes,["safe","success"],["Contact-free arrival (%)","Correct-branch arrival (%)"]):
        for m,l,c in zip(METHOD,LABEL,COLORS):
            vals=ss[ss.method==m].groupby("flow")[metric].mean().reindex(PROFILES)
            ax.plot(list(PROFILES),100*vals,"o-",label=l,color=c)
        ax.set_ylabel(title); ax.set_ylim(0,102)
    axes[0].legend(frameon=False,fontsize=8)
    save(fig,"02_single_flow")
    fig,axes=plt.subplots(1,4,figsize=(12,3.6),layout="constrained")
    ds=summarize(main[main.unit=="pair"],["method"])
    for ax,k,label in zip(axes,["safe","success","time_s","conflict"],
                          ["Contact-free completion (%)","Both targets reached (%)","Deadline-scored time (s)","Spacing violation (%)"]):
        bars(ax,ds,k,label,k!="time_s")
    save(fig,"03_pair_outcomes")
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.8),layout="constrained")
    for ax,(k,label) in zip(axes,[("recovery_fraction","Forward progress recovered (%)"),("mean_back_mm","Mean maximum setback (mm)")]):
        for i,(u,ls) in enumerate([("single","o-"),("pair","s--")]):
            y=change[change.unit==u].set_index("method")[k].reindex(METHOD)
            ax.plot(range(4),y*(100 if k=="recovery_fraction" else 1),ls,label=u)
        ax.set_xticks(range(4),LABEL,rotation=18,ha="right")
        ax.set_ylabel(label);ax.legend(frameon=False)
    save(fig,"04_flow_step")
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout="constrained")
    bars(axes[0],ds,"released","Mean number released",False)
    axes[0].set_ylim(0,2.1)
    bars(axes[1],solo_pair[solo_pair.both_solo],"success","Pair completion given both solo arrivals (%)")
    classic = METHOD[:2]
    for i,(df,label) in enumerate([(ds,"Shared"),(independent,"Independent")]):
        y = df.set_index("method").loc[classic,"safe"].to_numpy()
        axes[2].bar(np.arange(2)+(i-.5)*.36,100*y,width=.36,label=label)
    axes[2].set_xticks(range(2),LABEL[:2],rotation=15,ha="right")
    axes[2].set_ylim(0,100)
    axes[2].set_ylabel("Contact-free completion (%)")
    axes[2].legend(frameon=False)
    save(fig,"05_shared_drive")
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.8),layout="constrained")
    keys=["none","no_command","no_peer","eight"]
    df=pd.concat([main[(main.team=="pair") & (main.flow=="jump")],abl[abl.team=="pair"]])
    for ax,k,label in zip(axes,["success","conflict"],["Both targets reached (%)","Spacing violation (%)"]):
        for i,m in enumerate(["dqn","ppo"]):
            y=df[df.method==m].groupby("ablation")[k].mean().reindex(keys)
            ax.bar(np.arange(4)+(i-.5)*.38,100*y,width=.38,color=COLORS[i+2],label=LABEL[i+2])
        ax.set_xticks(range(4),["Original","No command","No peer","8 actions"],rotation=15,ha="right")
        ax.set_ylabel(label); ax.set_ylim(0,100); ax.legend(frameon=False)
    save(fig,"06_frozen_ablations")
    collection.close()


def main():
    panel=json.loads((OUT/"panel.json").read_text())
    runs={k:read_run(k) for k in ["classical","validation","test","ablations","transfer"]}
    train=read_run("training")
    test=verify(panel,runs,train)
    grids={"main":["unit","method"],"flow":["unit","flow","method"],"anatomy":["unit","novel","method"],
           "deployment":["unit","deployment","method"],"layout":["unit","kind","method"],
           "task":["task","team","flow","method"]}
    for name,cols in grids.items():
        summarize(test,cols).to_csv(OUT/f"{name}_metrics.csv",index=False)
    single=test[test.unit=="single"].copy()
    single["direction"]=single.up_mm.map(lambda x:"includes upstream" if x[0]>0 else "downstream only")
    summarize(single,["direction","method"]).to_csv(OUT/"direction_metrics.csv",index=False)
    abl=pd.concat([test[test.flow=="jump"],runs["ablations"],runs["transfer"]],ignore_index=True)
    summarize(abl,["unit","method","ablation"]).to_csv(OUT/"jump_comparisons.csv",index=False)
    primary = test[test.deployment=="nearest"].copy()
    summarize(primary,["unit","method"]).to_csv(OUT/"primary_metrics.csv",index=False)
    for col in ("flow","novel","kind"):
        summarize(primary,["unit",col,"method"]).to_csv(OUT/f"primary_{col}.csv",index=False)
    lengths = {r["id"]:r["length_mm"] for r in panel["test"]}
    single["length_mm"] = [lengths[r.task][int(r.team[-1])] for r in single.itertuples()]
    single["remaining_distance"] = pd.cut(single.length_mm,[0,5,20,np.inf],
        labels=["0 to 5 mm","over 5 to 20 mm","over 20 mm"],include_lowest=True).astype(str)
    summarize(single,["deployment","remaining_distance","method"]).to_csv(OUT/"distance_metrics.csv",index=False)
    intervals(primary).to_csv(OUT/"difference_vs_mpc.csv",index=False)
    summarize(abl[abl.deployment=="nearest"],["unit","method","ablation"]).to_csv(
        OUT/"primary_jump_comparisons.csv",index=False)
    pairs=matched_pairs(test)
    pairs.to_csv(OUT/"paired_solo_double.csv",index=False)
    change=jump_stats(test)
    change.to_csv(OUT/"flow_recovery.csv",index=False)
    primary_pairs = matched_pairs(primary)
    primary_pairs.to_csv(OUT/"primary_paired_solo_double.csv",index=False)
    primary_change = jump_stats(primary)
    primary_change.to_csv(OUT/"primary_flow_recovery.csv",index=False)
    independent = read_run("independent_drive")
    shared = runs["classical"].query("team == 'pair'")
    keys = ["task","flow","method"]
    assert len(independent)==96 and set(independent.set_index(keys).index)==set(shared.set_index(keys).index)
    assert np.array_equal(independent.set_index(keys).sort_index().deadline_s,
                          shared.set_index(keys).sort_index().deadline_s)
    drive = summarize(pd.concat([shared, independent]),["deployment","method","ablation"])
    drive.to_csv(OUT/"drive_comparison.csv",index=False)
    summarize(primary, ["unit","method","seed"]).to_csv(OUT/"primary_seeds.csv",index=False)
    figure_set(primary, runs["ablations"].query("deployment == 'nearest'"), primary_change,primary_pairs,panel,
               drive.query("ablation == 'independent' and deployment == 'nearest'"))
    print("Validated all runs, matched deadlines and 432 weak/jump trace prefixes.")


if __name__=="__main__":
    main()
