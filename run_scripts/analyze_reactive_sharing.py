"""Aggregate matched operating points, archived controls and independent audits."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"research/reactive_sharing"
KEY = ["case","scenario","sample"]
TOL = 1e-7


def read(name):
    d=pd.read_csv(OUT/name)
    d["merit"]=d.v+d.q
    return d


def pair(a,b,experiment,label):
    # Invalid AC states, even when the solver returned finite scores, remain failures.
    m=a.merge(b,on=KEY,suffixes=("_a","_b"),validate="one_to_one")
    m["experiment"],m["comparison"]=experiment,label
    valid=m.converged_a & m.converged_b & np.isfinite(m.merit_a) & np.isfinite(m.merit_b)
    delta=m.merit_a-m.merit_b
    m["result"]=np.select([~valid,delta< -TOL,delta>TOL],["unpaired","better","worse"],default="tied")
    return m[KEY+["experiment","comparison","converged_a","converged_b","merit_a","merit_b","result"]]


def main():
    saved=read("saved_runs.csv")
    grid=read("grid_runs.csv")
    policy=read("interleaved_runs.csv")
    holdout=read("holdout_runs.csv")
    long=read("saved_50.csv")
    witness=read("witness_runs.csv")
    optional=read("optional_runs.csv")
    wide=pd.concat([read("greedy72_pilot.csv"),read("greedy72_holdout.csv")],ignore_index=True)
    raw=pd.concat([saved.assign(cohort="saved"),grid.assign(cohort="grid"),policy.assign(cohort="interleaved"),
                   holdout.assign(cohort="holdout"),long.assign(cohort="saved50"),witness.assign(cohort="witness"),
                   wide.assign(cohort="wide_greedy"),optional.assign(cohort="optional")],ignore_index=True)
    assert not raw.duplicated(["cohort",*KEY,"method"]).any()
    assert (raw.pf<=raw.cap).all() and raw.loc[raw.converged,"residual"].max()<1e-6
    audit=raw.dropna(subset=["branch_residual"]).copy()
    assert audit.branch_residual.max()<1e-5
    assert np.allclose(audit.audit_v,audit.v,atol=1e-6) and np.allclose(audit.audit_q,audit.q,atol=1e-6)
    raw["feasible_vq"]=raw.converged & raw.merit.eq(0)
    raw["feasible_full"]=np.where(raw.branch_residual.notna(),(raw.feasible_vq & raw.audit_p.eq(0) &
                                raw.audit_flow.eq(0) & raw.audit_angle.eq(0)),np.nan)
    rows=[]
    for keys,d in raw.groupby(["cohort","case","scenario","method"]):
        ok=d[d.converged]
        rows.append(dict(zip(["cohort","case","scenario","method"],keys),points=len(d),valid=len(ok),
                         feasible_vq=int(ok.feasible_vq.sum()),engineering_audited=int(ok.branch_residual.notna().sum()),
                         feasible_full=int(ok.feasible_full.sum()) if ok.feasible_full.notna().any() else np.nan,
                         mean_v=ok.v.mean(),mean_q=ok.q.mean(),mean_vq=ok.merit.mean(),
                         max_v=ok.max_v.max(),max_q=ok.max_q.max(),median_pf=d.pf.median(),
                         shared_on=int((ok.shared_steps>0).sum()),median_seconds=d.seconds.median()))
    pd.DataFrame(rows).to_csv(OUT/"method_summary.csv",index=False)
    pairs=[]
    base=pd.concat([saved,grid,holdout,witness],ignore_index=True)
    for other in ["single_q","adaptive_q","greedy_sm2"]:
        pairs.append(pair(optional,base[base.method==other],"optional","select_q vs "+other))
    pairs.append(pair(optional,wide,"wide_greedy","select_q vs greedy_sm72"))
    for cohort,frame in [("saved",saved),("grid",grid),("holdout",holdout),("interleaved",policy),("witness",witness)]:
        for first,others in [("adaptive_q",["single_q","equal_q","greedy_sm2"]),
                             ("adaptive_q_interleaved",["single_q_interleaved","equal_q_interleaved","adaptive_q"])]:
            a=frame[frame.method==first]
            for other in others:
                reference=grid if cohort=="interleaved" and other=="adaptive_q" else frame
                b=reference[reference.method==other]
                if len(a) and len(b):pairs.append(pair(a,b,cohort,first+" vs "+other))
    hist=[]
    references=pd.read_csv(OUT/"references/saved_baselines.csv")
    for case in saved.case.unique():
        for filename, records in references.loc[references.case.eq(case)].groupby("source"):
            f=Path(filename)
            old=records.rename(columns={"datapoint":"sample","total_viol_mag":"merit"})
            old["scenario"]="saved";old["converged"]=old["converged"].astype(bool)
            common=saved[saved.method=="adaptive_q"].merge(old[old.acpf=="Baseline"],on=KEY)
            for _,r in common.iterrows():
                hist.append(dict(case=case,sample=r["sample"],source=f.name,delta_v=r.base_v-r.vm_viol_mag,
                                 delta_q=r.base_q-r.q_viol_mag))
            for kind in ("sensitivity","sensitivity_collat","nearest_gen"):
                b=old[old.acpf==kind]
                if len(b):
                    for cohort,a in [("saved",saved[saved.method=="adaptive_q"]),("saved50",long),("optional_saved",optional)]:
                        pairs.append(pair(a,b,cohort,f"{kind} [{f.stem}]"))
    pd.DataFrame(hist).to_csv(OUT/"saved_input_checks.csv",index=False)
    arch=pd.read_csv(OUT/"references/grainger_baselines.csv").rename(columns={"merit_vq":"merit"})
    hashes=grid[grid.method=="adaptive_q"].merge(arch[arch.method=="grainger_alt1"],on=KEY)
    assert len(hashes)==25 and hashes.input_hash.eq(hashes.input_sha256).all()
    for method in ("grainger_alt1","grainger_local","grainger_collateral_warm"):
        pairs.append(pair(grid[grid.method=="adaptive_q"],arch[arch.method==method],"grainger_archive",method))
        pairs.append(pair(optional,arch[arch.method==method],"optional_grainger_archive",method))
    det=pd.read_csv(OUT/"references/seeded_baselines.csv")
    exact=grid[grid.method=="adaptive_q"].merge(det,on=KEY)
    assert len(exact)==41 and exact.input_hash.eq(exact.input_sha256).all()
    exact[KEY+["input_hash","base_v","baseline_mag_v","base_q","baseline_mag_q"]].to_csv(OUT/"seeded_input_checks.csv",index=False)
    controls=pd.concat([pd.read_csv(f) for f in (OUT/"branch_controls").glob("*.csv")],ignore_index=True)
    controls["merit"]=controls.mag_v+controls.mag_q
    controls.to_csv(OUT/"branch_controls.csv",index=False)
    for cohort,frame in [("grid",grid),("holdout",holdout),("witness",witness),("optional",optional)]:
        for a in ["adaptive_q","adaptive_q_interleaved","select_q"]:
            for tag,b in controls.groupby("method"):
                ours=frame[frame.method==a]
                comparable=ours.merge(b,on=KEY)
                if len(comparable):
                    assert comparable.input_hash.eq(comparable.input_file_sha256).all()
                    pairs.append(pair(ours,b,cohort+"_branch",a+" vs "+tag))
    detail=pd.concat(pairs,ignore_index=True)
    detail.to_csv(OUT/"paired_scores.csv",index=False)
    group=["experiment","case","scenario","comparison"]
    counts=detail.groupby(group+["result"]).size().unstack(fill_value=0)
    counts.reindex(columns=["better","tied","worse","unpaired"],fill_value=0).to_csv(OUT/"paired_counts.csv")
    plot(detail)
    print("Unique primary points",len(raw[KEY].drop_duplicates()),"method runs",len(raw),
          "independent branch audits",len(audit),"max residual",audit.branch_residual.max(),
          "branch calls",len(controls),"branch failures",(~controls.converged).sum())


def plot(detail):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    subset=detail[(detail.experiment=="optional") & detail.comparison.eq("select_q vs single_q")]
    panels=[("Saved operating points","saved",["case57","case300","case1354_pegase"]),
            ("Fresh DC dispatches","dc",["case2869_pegase","case7336","case9241_pegase"])]
    colors=["#207567","#9ba9b5","#c76a45","#e1e5e8"]
    fig, axes=plt.subplots(1,2,figsize=(10.6,3.8))
    for ax,(title,scenario,cases) in zip(axes,panels):
        for i,case in enumerate(cases):
            d=subset[(subset.scenario==scenario)&(subset.case==case)]
            left=0
            for label,color in zip(["better","tied","worse","unpaired"],colors):
                count=(d.result==label).sum()
                length=count/len(d)
                ax.barh(i,length,left=left,color=color,height=.57)
                if length>.055:
                    ax.text(left+length/2,i,str(count),va="center",ha="center",fontsize=10,
                            color="white" if color in (colors[0],colors[2]) else "#233344")
                left+=length
        ax.set_yticks(range(len(cases)),[s.replace("case","").replace("_pegase","") for s in cases])
        ax.invert_yaxis(); ax.set_xlim(0,1);ax.set_xticks([0,.5,1],["0%","50%","100%"])
        ax.set_title(title,loc="left",fontsize=12)
        for side in ("top","right","left"): ax.spines[side].set_visible(False)
        ax.tick_params(axis="y",length=0)
    from matplotlib.patches import Patch
    fig.suptitle("Optional second generator versus one generator",x=.075,ha="left",fontweight="bold",fontsize=17)
    fig.legend([Patch(color=c) for c in colors],["Lower V+Q excess","Tied","Higher V+Q excess","Base PF failed"],
               loc="lower center",frameon=False,ncol=4)
    fig.subplots_adjust(left=.09,right=.98,top=.76,bottom=.23,wspace=.29)
    fig.savefig(OUT/"sharing_comparison.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    main()
