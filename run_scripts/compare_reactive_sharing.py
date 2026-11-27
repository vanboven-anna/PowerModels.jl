"""Compare joint Q control, single-target sharing and greedy swaps on matched AC inputs."""
import argparse
import csv
import hashlib
import json
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

# Each sparse PF uses one linear algebra thread. Independent operating points can run in parallel.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
from sharing_ac import Network
from sharing_policies import METHODS, experiment

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/reactive_sharing"


@lru_cache(maxsize=4)
def network(directory):
    return Network(directory)


def legacy_file(name):
    folder = ROOT / "bus_swap_data/results" / name
    extended = folder / f"{name}_samples_batched.csv"
    return extended if extended.is_file() else folder / f"{name}_samples.csv"


@lru_cache(maxsize=2)
def saved_rows(name):
    with legacy_file(name).open(newline="") as handle:
        return {int(float(row["datapoint"])): row for row in csv.DictReader(handle)}


def inputs(directory, scenario, sample, grid):
    name = directory.name
    if scenario != "saved":
        return json.loads((directory / f"{scenario}_{sample}.json").read_bytes())
    data = json.loads((directory / "native_1.json").read_bytes())
    row = saved_rows(name)[sample]
    for key, ids in (("pd", grid.lids), ("qd", grid.lids), ("pg", grid.gids)):
        data[key] = [float(row[f"{key}_{i}"]) for i in ids]
    # Reproduce prepare! in gen_results_csv.jl, including the already-parsed-model rating assignment.
    vmax = np.array(data["vmax"])
    np.maximum.at(vmax, grid.gbus, grid.gen_vg)
    data["vmax"] = vmax.tolist()
    limits = ROOT/"bus_swap_data/test_cases/network_info"/name/"pg_line_limits.txt"
    if limits.is_file():
        data["rate_override"] = [int(x) for x in limits.read_text().split()]
    data["hash"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
    return data


def run_point(job):
    directory, scenario, sample, methods, cap, trace, engineering, nr_cap = job
    name = directory.name
    grid = network(directory)
    grid.nr_cap=nr_cap
    data = inputs(directory, scenario, sample, grid)
    grid.set_point(data)
    start = time.perf_counter()
    base = grid.solve(grid.controls(), grid.initial())
    base_time = time.perf_counter() - start
    base_metrics = grid.metrics(base[0], grid.controls()) if base[0] is not None else {}
    digest = data.get("hash") or hashlib.sha256((directory/f"{scenario}_{sample}.json").read_bytes()).hexdigest()
    result = []
    histories = []
    for method in methods:
        start = time.perf_counter()
        history = [] if trace else None
        row = experiment(grid, method, cap, base, history, engineering)
        if engineering and not row["converged"]:
            row.update({k:np.nan for k in ("branch_residual","audit_v","audit_q","audit_p","audit_flow","audit_angle")})
        if history:
            histories.extend(dict(case=name,scenario=scenario,sample=sample,method=method,**entry) for entry in history)
        row.update(case=name, scenario=scenario, sample=sample, method=method, cap=cap, input_hash=digest,
                   base_v=base_metrics.get("v",np.nan), base_q=base_metrics.get("q",np.nan),
                   seconds=time.perf_counter()-start+base_time)
        result.append(row)
    return result, histories


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,default=Path(tempfile.gettempdir())/"powermodels-sharing-inputs-v1")
    ap.add_argument("--output",type=Path,default=OUT/"runs.csv")
    ap.add_argument("--cases",nargs="*")
    ap.add_argument("--scenarios",nargs="*")
    ap.add_argument("--samples",type=int,nargs="*")
    ap.add_argument("--methods",nargs="+",default=METHODS,
                    help="Policies to run, e.g. select_q global_q global_q_clamped global_q_fallback.")
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--trace",action="store_true",help="save accepted generator/target assignments as JSON lines")
    ap.add_argument("--engineering",action="store_true",help="independently audit branch flows and dispatch")
    ap.add_argument("--max-pf",type=int,help="override the 20/30 nonlinear PF caps")
    ap.add_argument("--max-newton",type=int,default=40)
    args=ap.parse_args()
    jobs=[]
    for directory in sorted(args.cache.iterdir()):
        if not directory.is_dir() or args.cases and directory.name not in args.cases: continue
        points=[(p.stem.split("_")[0],int(p.stem.split("_")[1])) for p in directory.glob("*_*.json")]
        if legacy_file(directory.name).is_file() and (not args.scenarios or "saved" in args.scenarios):
            points += [("saved", i) for i in sorted(saved_rows(directory.name))]
        cap = 20 if len(json.loads((directory/"grid.json").read_bytes())["bus"]["bus_i"])>1000 else 30
        for scenario,sample in sorted(points):
            if args.scenarios and scenario not in args.scenarios: continue
            if args.samples and sample not in args.samples: continue
            jobs.append((directory,scenario,sample,args.methods,args.max_pf or cap,args.trace,args.engineering,args.max_newton))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Choose a new output path: {args.output}")
    print(f"Running {len(jobs)} points with {args.methods}",flush=True)
    from contextlib import nullcontext
    stream = args.output.with_suffix(".jsonl").open("x") if args.trace else nullcontext()
    with args.output.open("x",newline="") as handle, stream as trace_file, ProcessPoolExecutor(args.workers) as pool:
        writer=None
        for idx,(rows,histories) in enumerate(pool.map(run_point,jobs,chunksize=1),1):
            if writer is None:
                writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows); handle.flush()
            if trace_file:
                for entry in histories:
                    trace_file.write(json.dumps(entry)+"\n")
                trace_file.flush()
            if idx%20==0 or idx==len(jobs):
                print(idx,len(jobs),rows[0]["case"],rows[0]["scenario"],flush=True)


if __name__ == "__main__":
    main()
