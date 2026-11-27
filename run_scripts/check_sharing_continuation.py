"""Try a common injection-continuation warm start on operating points whose base PF failed."""
import csv
from pathlib import Path
import tempfile

import numpy as np
from compare_reactive_sharing import OUT, inputs, network


def continue_to_input(grid):
    ctl = grid.controls()
    voltage = grid.initial()
    _, p0, q0 = grid.outputs(voltage)
    scheduled_p = grid.pg.copy()
    scheduled_q = ctl.q.copy()
    level, step = 0., .125
    attempts = newton = 0
    try:
        while level < 1 and step >= 1/2048 and attempts < 100:
            target = min(level + step, 1.)
            grid.pg = p0 + target*(scheduled_p-p0)
            ctl.q = q0 + target*(scheduled_q-q0)
            u, count = grid.solve(ctl,voltage)
            attempts += 1; newton += count
            if u is None:
                step *= .5
                continue
            voltage, level = u, target
            step = min(1-level,step*1.5)
    finally:
        grid.pg = scheduled_p
    return level, voltage, attempts, newton


if __name__ == "__main__":
    cache = Path(tempfile.gettempdir())/"powermodels-sharing-inputs-v1"
    files = [OUT/"grid_runs.csv",OUT/"holdout_runs.csv",OUT/"witness_runs.csv"]
    failed=set()
    for file in files:
        if not file.exists(): continue
        with file.open() as inp:
            for row in csv.DictReader(inp):
                if row["stop"] == "base_failed":
                    failed.add((row["case"],row["scenario"],int(row["sample"])))
    recovered=[]
    with (OUT/"continuation.csv").open("w",newline="") as f:
        wr=csv.writer(f);wr.writerow(["case","scenario","sample","reached_fraction","pf","newton","target_residual"])
        for case,scenario,sample in sorted(failed):
            directory=cache/case
            g=network(directory);g.set_point(inputs(directory,scenario,sample,g))
            level,voltage,calls,iterations=continue_to_input(g)
            res=np.linalg.norm(g.residual(voltage,g.controls()),np.inf)
            wr.writerow([case,scenario,sample,level,calls,iterations,res]); f.flush()
            if level==1.:
                np.save(directory/f"recovered_{scenario}_{sample}.npy", voltage)
                from sharing_policies import METHODS, experiment
                for method in METHODS:
                    metrics=experiment(g,method,20 if g.n>1000 else 30,(voltage,0),engineering=True)
                    recovered.append(dict(case=case,scenario=scenario,sample=sample,method=method,**metrics))
    if recovered:
        import pandas as pd
        pd.DataFrame(recovered).to_csv(OUT/"recovered_runs.csv",index=False)
