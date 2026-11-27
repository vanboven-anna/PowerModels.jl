"""Continue the 9241-bus PV schedules from the audited witness to the original case schedules."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
from compare_reactive_sharing import OUT, inputs, network
from sharing_policies import experiment


def evaluate(job):
    directory,schedules,fraction,anchor,v,it,methods=job
    grid=network(directory);grid.set_point(inputs(directory,"witness",1,grid));grid.vm0=schedules
    baseline=grid.metrics(v,grid.controls()) if v is not None else {}
    rows=[];history=[]
    for method in methods:
        steps=[]
        r=experiment(grid,method,20,(v,it),steps,engineering=True)
        rows.append(dict(fraction=fraction,previous_converged_fraction=anchor,method=method,
                         base_v=baseline.get("v",np.nan),base_q=baseline.get("q",np.nan),**r))
        history.extend(dict(fraction=fraction,method=method,**step) for step in steps)
    return rows,history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", default=["single_q", "equal_q", "adaptive_q", "select_q",
                        "greedy_sm2", "single_q_interleaved", "adaptive_q_interleaved"])
    parser.add_argument("--output", type=Path, default=OUT/"witness_path_9241.csv")
    args = parser.parse_args()
    directory=Path(tempfile.gettempdir())/"powermodels-sharing-inputs-v1"/"case9241_pegase"
    grid=network(directory)
    grid.set_point(inputs(directory,"witness",1,grid))
    phasors=json.loads((directory/"phasors.json").read_bytes())
    vm=np.array(phasors["vm"]); warm=vm*np.exp(1j*np.array(phasors["va"]))
    nominal=grid.vm0.copy()
    pv=grid.kind==2
    jobs=[]; results=[]; history=[]; previous=0.
    for fraction in (0., .125, .25, .375, .5, .625, .75, .875, 1.):
        grid.vm0[pv]=vm[pv]+fraction*(nominal[pv]-vm[pv])
        ctl=grid.controls(); v,it=grid.solve(ctl,warm)
        anchor=previous
        if v is not None:
            warm=v;previous=fraction
        jobs.append((directory,grid.vm0.copy(),fraction,anchor,v,it,args.methods))
        print(fraction, v is not None, flush=True)
    import pandas as pd
    with ProcessPoolExecutor(3) as pool:
        for rows,steps in pool.map(evaluate,jobs):
            results.extend(rows);history.extend(steps)
            pd.DataFrame(results).to_csv(args.output,index=False)
    data=pd.DataFrame(results)
    valid=data[data.converged]
    assert valid.branch_residual.max()<1e-5
    assert np.allclose(valid.v,valid.audit_v,atol=1e-6) and np.allclose(valid.q,valid.audit_q,atol=1e-6)
    data.to_csv(args.output,index=False)
    with args.output.with_suffix(".jsonl").open("w") as f:
        for row in history: f.write(json.dumps(row)+"\n")

if __name__=="__main__": main()
