"""Check matched operating points and summarize joint reactive-control experiments."""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/reactive_sharing"
KEY = ["case", "scenario", "sample"]


def read_runs(filename, audit=True):
    data = pd.read_csv(OUT / filename)
    data["score"] = data.v + data.q
    assert not data.duplicated(KEY + ["method"]).any()
    assert (data.pf <= data.cap).all()
    assert (data.newton <= 40 * data.pf).all()
    if audit:
        valid = data.loc[data.converged]
        assert (valid.residual < 1e-6).all() and (valid.branch_residual < 1e-5).all()
        for control, independent in [("v", "audit_v"), ("q", "audit_q")]:
            np.testing.assert_allclose(valid[control], valid[independent], atol=1e-6, rtol=0)
    return data


def compare(new, old, label, *, complete=False):
    columns = KEY + ["score", "converged"] + [x for x in ["input_hash", "cap"] if x in old]
    matched = new.merge(old[columns], on=KEY, validate="one_to_one", suffixes=("", "_old"))
    assert len(matched) == len(old)
    if complete:
        assert len(matched) == len(new)
        assert matched.converged.eq(matched.converged_old).all()
    if "input_hash_old" in matched:
        assert matched.input_hash.eq(matched.input_hash_old).all()
    if "cap_old" in matched:
        assert matched.cap.eq(matched.cap_old).all()
    rows = []
    def summarize(frame, case, scenario):
        valid = frame.loc[frame.converged & frame.converged_old]
        delta = valid.score - valid.score_old
        return dict(method=new.method.iloc[0], comparator=label, case=case, scenario=scenario,
                    attempted=len(frame), paired=len(valid), better=(delta < -1e-7).sum(),
                    tied=(abs(delta) <= 1e-7).sum(), worse=(delta > 1e-7).sum(),
                    old_clear=(frame.converged_old & frame.score_old.eq(0)).sum(),
                    new_clear=(frame.converged & frame.score.eq(0)).sum(),
                    old_mean=valid.score_old.mean(), new_mean=valid.score.mean(),
                    new_full=(frame.converged & frame.score.eq(0) & frame.audit_p.eq(0)
                              & frame.audit_flow.eq(0) & frame.audit_angle.eq(0)).sum())
    for (case, scenario), group in matched.groupby(["case", "scenario"]):
        rows.append(summarize(group, case, scenario))
    rows.append(summarize(matched, "ALL", "all"))
    return rows


def main():
    joint = pd.concat([read_runs("global_runs.csv"), read_runs("global_fallback.csv")])
    prior = read_runs("optional_runs.csv")
    greedy = pd.concat([read_runs(f"greedy72_{part}.csv", audit=False) for part in ("pilot", "holdout")])
    greedy = greedy.loc[greedy.scenario == "dc"]
    branch = pd.read_csv(OUT / "references/grainger_baselines.csv")
    branch = branch.loc[branch.method == "grainger_alt1"].rename(
        columns={"merit_vq": "score", "input_sha256": "input_hash"})
    historic = []
    saved = pd.read_csv(OUT / "references/saved_baselines.csv")
    for name, suffix in [("case300", "_batched"), ("case1354_pegase", ""), ("case57", "")]:
        records = saved.loc[saved.source.eq(f"{name}_violations{suffix}.csv")]
        records = records.loc[records.acpf == "sensitivity_collat"].rename(
            columns={"datapoint": "sample", "total_viol_mag": "score"})
        historic.append(records.assign(case=name, scenario="saved", converged=records.converged.astype(bool)))
    rows = []
    for method, result in joint.groupby("method"):
        rows.extend(compare(result, prior, "select_q", complete=True))
        if method != "global_q_fallback":
            flat = read_runs("global_uniform_clamped_saved.csv" if method == "global_q_clamped"
                             else "global_uniform_saved.csv")
            rows.extend(compare(result, flat, flat.method.iloc[0]))
        rows.extend(compare(result, greedy, "greedy_sm72"))
        rows.extend(compare(result, branch, "grainger_alt1"))
        rows.extend(compare(result, pd.concat(historic), "archived_sensitivity_collat"))
    pd.DataFrame(rows).to_csv(OUT / "global_comparison.csv", index=False)


if __name__ == "__main__":
    main()
