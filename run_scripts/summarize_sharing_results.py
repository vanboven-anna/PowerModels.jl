"""Build the review table from committed experimental runs and matched comparisons."""
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parents[1] / "research/reactive_sharing"
KEY = ["case", "scenario", "sample"]
LABELS = {
    "single_q": "One generator",
    "equal_q": "Pair, equal shares",
    "adaptive_q": "Pair, fitted shares",
    "select_q": "Optional pair, one target",
    "global_q": "Joint from start",
    "global_q_clamped": "Joint after Q limits",
    "global_q_fallback": "Joint with Q-limit fallback",
    "single_q_interleaved": "One generator, interleaved Q limits",
    "equal_q_interleaved": "Equal pair, interleaved Q limits",
    "adaptive_q_interleaved": "Fitted pair, interleaved Q limits",
    "global_q_uniform": "Joint from start, uniform cost",
    "global_q_clamped_uniform": "Joint after Q limits, uniform cost",
    "greedy_sm2": "Greedy SM, two-pair cap",
    "greedy_sm72": "Greedy SM, 72-pair cap",
    "grainger_alt1": "Alternating single swap (archive)",
    "grainger_local": "Local sensitivity (archive)",
    "grainger_collateral_warm": "Collateral sensitivity, SM warm start (archive)",
    "archived_sensitivity_collat": "Archived collateral sensitivity",
}
COLUMNS = ["Study", "Grid", "Inputs", "Method", "Attempted", "Valid",
           "V/Q clear", "Mean V+Q", "Full clear", "Full audited", "Reference", "Reference clear",
           "Reference mean V+Q", "Lower", "Tied", "Higher", "Unpaired",
           "Mean V", "Mean Q", "Median PF", "Used shared steps", "Source", "Check value", "Unit"]
RUN_FILES = {
    "Primary": ["saved_runs", "grid_runs", "holdout_runs", "interleaved_runs", "witness_runs",
                "optional_runs", "greedy72_pilot", "greedy72_holdout", "global_runs",
                "global_fallback", "global_uniform_saved", "global_uniform_clamped_saved"],
    "50 PF / 50 Newton": ["saved_50"],
    "Voltage schedule path": ["witness_path_9241", "global_witness_path"],
    "Julia branch controls": ["branch_controls"],
}


def load_runs(study, files):
    frames = []
    for name in files:
        d = pd.read_csv(OUT / (name + ".csv"))
        d["source"] = name + ".csv"
        if study == "Voltage schedule path":
            d["case"], d["sample"] = "case9241_pegase", d["fraction"]
            d["scenario"] = d.fraction.map(lambda v: f"{v:.1%} schedule")
        if study == "Julia branch controls":
            d["v"], d["q"] = d.mag_v, d.mag_q
            d["audit_full"] = d.feasible_full.where(d.converged)
        elif "branch_residual" in d:
            audited = d.converged & d.branch_residual.notna()
            components = ["audit_v", "audit_q", "audit_p", "audit_flow", "audit_angle"]
            d["audit_full"] = d[components].eq(0).all(axis=1).where(audited)
        frames.append(d)
    result = pd.concat(frames, ignore_index=True)
    assert not result.duplicated(KEY + ["method"]).any(), study
    return result


def metrics(study, grid, inputs, method, d):
    valid = d.loc[d.converged & np.isfinite(d.v + d.q)]
    score = valid.v + valid.q
    audits = valid.get("audit_full", pd.Series(dtype=float)).dropna()
    return {"Study": study, "Grid": grid, "Inputs": inputs, "Method": LABELS.get(method, method),
            "Attempted": len(d), "Valid": len(valid), "V/Q clear": score.eq(0).sum(),
            "Full clear": int(audits.sum()) if len(audits) else None, "Full audited": len(audits),
            "Mean V+Q": score.mean(), "Mean V": valid.v.mean(), "Mean Q": valid.q.mean(),
            "Median PF": d.pf.median() if "pf" in d else None,
            "Used shared steps": int(valid.shared_steps.gt(0).sum()) if "shared_steps" in d else None,
            "Source": ", ".join(sorted(d.source.unique()))}


def earlier_comparisons():
    pairs = pd.read_csv(OUT / "paired_scores.csv")
    for (experiment, grid, inputs, label), d in pairs.groupby(["experiment", "case", "scenario", "comparison"]):
        if " vs " in label:
            method, reference = label.split(" vs ", 1)
        else:
            method = "select_q" if experiment.startswith("optional") else "adaptive_q"
            reference = label
        valid = d.loc[d.result != "unpaired"]
        counts = d.result.value_counts()
        yield {"Study": "Comparison / " + experiment, "Grid": grid, "Inputs": inputs,
               "Method": LABELS.get(method, method), "Reference": LABELS.get(reference, reference),
               "Attempted": len(d), "Valid": len(valid),
               "V/Q clear": (d.converged_a & d.merit_a.eq(0)).sum(),
               "Reference clear": (d.converged_b & d.merit_b.eq(0)).sum(),
               "Mean V+Q": valid.merit_a.mean(), "Reference mean V+Q": valid.merit_b.mean(),
               "Lower": counts.get("better", 0), "Tied": counts.get("tied", 0),
               "Higher": counts.get("worse", 0), "Unpaired": counts.get("unpaired", 0),
               "Source": "paired_scores.csv"}


def joint_comparisons():
    for r in pd.read_csv(OUT / "global_comparison.csv").itertuples():
        yield {"Study": "Comparison / joint", "Grid": r.case, "Inputs": r.scenario,
               "Method": LABELS[r.method], "Reference": LABELS[r.comparator], "Attempted": r.attempted,
               "Valid": r.paired, "V/Q clear": r.new_clear, "Reference clear": r.old_clear,
               "Mean V+Q": r.new_mean, "Reference mean V+Q": r.old_mean, "Lower": r.better,
               "Tied": r.tied, "Higher": r.worse, "Unpaired": r.attempted - r.paired,
               "Source": "global_comparison.csv"}


def diagnostics():
    checks = [
        ("continuation.csv", {
            "reached_fraction": ("Specified injection reached", "fraction"),
            "pf": ("Continuation PF solves", "solves"),
            "newton": ("Continuation Newton iterations", "iterations"),
            "target_residual": ("Final mismatch at specified injection", "p.u.")}),
        ("derivative_checks.csv", {
            "relative_error_step_1e-3": ("Derivative error at 0.001 p.u.", "relative error"),
            "relative_error_step_1e-4": ("Derivative error at 0.0001 p.u.", "relative error"),
            "pv_replay_residual": ("Restored PV mismatch", "p.u.")}),
    ]
    for filename, columns in checks:
        for item in pd.read_csv(OUT / filename).to_dict("records"):
            inputs = (f"{item['scenario']} sample {item['sample']}" if "sample" in item
                      else f"Target {item['target']}, donors {item['donors']}")
            for key, (label, unit) in columns.items():
                yield {"Study": "Numerical check", "Grid": item["case"], "Inputs": inputs,
                       "Method": label, "Check value": item[key], "Unit": unit, "Source": filename}


def main():
    overview, detail = [], []
    for study, files in RUN_FILES.items():
        runs = load_runs(study, files)
        for method, data in runs.groupby("method", sort=False):
            overall_grid = data.case.iloc[0] if data.case.nunique() == 1 else "ALL"
            overview.append(metrics(study, overall_grid, "All tested", method, data))
            for (grid, inputs), group in data.groupby(["case", "scenario"]):
                detail.append(metrics(study, grid, inputs, method, group))
    overview.sort(key=lambda row: (list(RUN_FILES).index(row["Study"]), -row["Attempted"],
                                   list(LABELS.values()).index(row["Method"]) if row["Method"] in LABELS.values() else 99))
    table = pd.DataFrame([*overview, *detail, *earlier_comparisons(), *joint_comparisons(), *diagnostics()], columns=COLUMNS)
    assert not table.duplicated(["Study", "Grid", "Inputs", "Method", "Reference"]).any()
    outcomes = table.dropna(subset=["Attempted"])
    assert (outcomes["V/Q clear"] <= outcomes.Attempted).all()
    compared = table.loc[table.Reference.notna()]
    assert ((compared.Lower + compared.Tied + compared.Higher) == compared.Valid).all()
    assert ((compared.Valid + compared.Unpaired) == compared.Attempted).all()
    for col in ["Full clear", "Full audited", "Reference clear", "Lower", "Tied",
                "Higher", "Unpaired", "Used shared steps"]:
        table[col] = table[col].astype("Int64")
    table.to_csv(OUT / "all_results.csv", index=False, float_format="%.12g")
    print(f"{len(overview)} method totals, {len(detail)} grid/dispatch rows, {len(compared)} comparisons")


if __name__ == "__main__":
    main()
