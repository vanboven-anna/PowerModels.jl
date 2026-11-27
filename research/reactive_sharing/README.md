# Reactive sharing in AC power flow

The [complete results table](all_results.csv) is also available as a [single filterable Excel table](all_results.xlsx). Start with **Inputs = All tested** for method totals. For the 787-point comparison, filter **Study = Primary** and **Attempted = 787** as well. Case-level rows identify the dispatch family. The 50-PF budget, interleaved controls, uniform movement costs, Julia branch controls, and the nine related voltage schedules have their own denominators. Totals, breakdowns, and pairwise comparisons overlap.

**V/Q clear** counts attempted operating points whose AC solution meets every bus-voltage and generator reactive-power limit within 1e-6 p.u. **Full clear** counts those also meeting active-power, branch-flow and angle limits, among the **Full audited** points. A blank full-clear count means no audit is reported for that row. **Mean V+Q** averages the sum of voltage and generator Q excess over valid AC solutions. On comparison rows, means use valid matched pairs, clear counts use all attempts on each side, and lower/tied/higher compares the named method with its reference at an absolute tolerance of 1e-7. **Used shared steps** counts operating points with at least one accepted shared action. The source column identifies the records behind each row.

To rebuild the CSV from a checkout, run `python run_scripts/summarize_sharing_results.py` from the repository root with pandas and NumPy installed. For an independent rebuild of the underlying comparisons, first run `python run_scripts/analyze_reactive_sharing.py` (also uses Matplotlib), then `python run_scripts/analyze_global_sharing.py`. The [reference extracts](references) contain the archived scores and operating-point fingerprints used by those scripts. Rerunning the physical experiments additionally requires the original external case and dispatch files in `bus_swap_data`, or their prepared input cache as appropriate. The Julia input exporter uses Ipopt. The archived Julia comparator calls use the development solver fingerprints recorded in `configuration.json`.

Greedy recruitment of a second generator improved the result on case300, case1354, and case7336. Keep the single-generator alternative in the candidate set. On case57, simply offering two generators priority over a singleton reduced the number of V/Q-feasible results from 192 to 149 at the same 30-PF budget. On case2869, only three of ten fresh DC dispatches advanced to an accepted voltage correction under the optional policy, and all three used a singleton. Their largest improvement came from the schedule for enforcing Q limits.

The [network-wide experiment](#network-wide-reactive-control) extends these tests to simultaneous corrections at all buses.

## Main matched comparison

Each entry counts physical operating points. Better, tied, and worse compare the nonlinear V+Q excess returned by optional recruitment to the one-generator reactive-control method. Both use the same Q-limit schedule, sparse PF solver, eligible generators, safety checks and work caps. Ties use an absolute tolerance of 1e-7. The last column counts returned states meeting every voltage and reactive limit to 1e-6 p.u. Missing AC roots count against the attempted denominator.

| Network and inputs | Points | Lower | Tied | Higher | Base PF failed | V/Q feasible with optional recruitment |
|---|---:|---:|---:|---:|---:|---:|
| 57, saved | 200 | 8 | 186 | 6 | 0 | 192 |
| 300, saved | 100 | 82 | 14 | 4 | 0 | 0 |
| 1,354, saved | 200 | 26 | 170 | 4 | 0 | 171 |
| 2,869, fresh DC dispatch | 10 | 0 | 10 | 0 | 0 | 0 |
| 7,336, fresh DC dispatch | 10 | 5 | 5 | 0 | 0 | 5 |
| 9,241, fresh DC dispatch | 10 | 0 | 3 | 0 | 7 | 0 |

The 7,336-bus trace shows what an individual coefficient means. On DC dispatch 7, generator buses 50337 and 50439 increased injection by 42.16 and 31.79 MVAr, a 57.0% and 43.0% split. Bus 94666 rose from 0.88401 to 0.89966 p.u. toward its 0.90000 lower bound. Total system V+Q excess fell from 0.26791 to 0.21100 on that accepted step. The share is a fraction of the group's change in MVAr. Each generator's voltage effect also depends on its location. [Accepted actions](optional_runs.jsonl)

## Comparison with the prior implementations

- The 25 inputs from the current Grainger comparison matched by SHA-256. Optional recruitment improved V+Q excess on 12, tied on 9 and worsened it on 4 against the actual collateral-aware, alternating single-swap implementation. It reached V/Q feasibility on 13, versus 9. Against the local-sensitivity implementation the counts were 17/6/2. Against the collateral-aware single swap with the Sherman–Morrison warm start they were 16/7/2. These comparisons include differences in control policy and nonlinear solver.
- Against the recorded collateral-sensitivity runs, optional recruitment won/tied/lost 80/0/20 over the 100 saved case300 inputs and 39/157/4 over the 200 saved case1354 inputs. The corresponding V/Q feasibility counts were 0 versus 0 and 171 versus 160. The 100-point case300 comparator uses the batch-Q run. The separate original 50-point comparison is in the paired tables. These archives use the branch's 50-iteration outer default. The optional run used 30/20. A second 50-PF/50-Newton run of the adaptive pair-first variant is included for the historical-budget comparison.
- On case7336 the two-pair greedy Sherman–Morrison run reached V/Q feasibility on 7/10 DC dispatches, as did the larger batch cap of 72 used in the manuscript. Optional sharing reached 5/10. Against the cap of 72, optional sharing had lower total excess on 2, tied on 5 and higher excess on 3. The wider greedy method left some larger residuals on its unsuccessful points. Method rankings depend on whether the criterion is zero violations or average remaining excess.
- Ten direct runs of the current branch's collateral-sensitivity/SM warm-start method on the case7336 DC inputs failed its independent AC audit. They are retained with their status and excluded from paired quality wins. The current branch's alternating single-swap implementation passed on the three pilot DC inputs. The optional method beat it on two and tied on one. The matched two-pair and 72-pair sparse reconstructions provide additional comparisons on all ten.
- Case2869 primarily tested Q-limit enforcement. The ordinary adaptive method averaged 247.13 V+Q excess on its ten DC dispatches. Interleaving smaller Q adjustments and voltage corrections reduced the mean to 120.89 and improved all ten. The single-donor method using the same interleaving also averaged 120.89. All ten still violated limits. Attributing this gain to optimized sharing would overstate the evidence.
- On case9241 the optional policy accepted zero shared actions on the three converged DC inputs. Seven initial PF solves failed. The initial failures persist in the denominators and the continuation diagnostics report their attempted recovery. The magnitude of the target changes matters even locally. For a tested donor column, central differences at 0.001 p.u. differed from the linear derivative by 4.74%, falling to 0.0404% at 0.0001 p.u.

### A controlled 9,241-bus experiment

An independent AC OPF produced a feasible witness for the tightened case9241 input, with maximum AC imbalance 3.57e-11 p.u. To vary the difficulty while keeping its network, load, fixed non-slack active dispatch and limits constant, we interpolated the generator voltage schedules between that witness and the original case settings. Each baseline PF started at the preceding converged baseline. All methods received the same starting state and 20-PF budget at each fraction. The schedules are related points on one path.

At 12.5% of the way to the original schedules, optional recruitment used a second generator on three steps but returned 14.752 V+Q excess versus 13.988 for the singleton. At 25%, it used a second generator on five steps and improved the score from 96.886 to 94.371. In both examples the returned Q excess of the optional policy was zero and the remaining excess was voltage. The baseline PF converged through 87.5%. The solve at 100% failed even from that warm start. This establishes both a benefit and a cost of sharing on the largest grid under controlled conditions. [Path results](witness_path_9241.csv) and [accepted assignments](witness_path_9241.jsonl).

## Inputs and interpretation

The result files contain 4,838 experimental method runs on the 787 primary points, 79 additional invocations of the actual Julia branch controls, and 63 runs on the nine related case9241 voltage schedules. Of the 79 branch-control calls, 36 returned states that passed the branch runner's independent AC audit. All 12 failed base points in the primary and witnessed cohorts received a separate injection-continuation attempt. None reached the full specified injections by that route. The method summaries include the failed initial solves.

The primary experiment covered 787 points on 12 networks. These comprise 700 saved load/dispatch rows, 41 regenerated points from the historical seeded studies, 5 extra native grids with 3 DC dispatches each, 7 additional DC dispatches on each of the three largest manuscript cases, and 5 tightened inputs independently witnessed by AC OPF. The 41 historical inputs all matched their fingerprints. The 50 points shared by the two case300 CSV archives count once in the 700. DC samples 1–3 were the pilot and 4–10 were added without changing the sharing parameters. PF counts measure work under the imposed budgets. Concurrent jobs make elapsed seconds unsuitable for ranking solver speed.

The manuscript ZIP contains outcome traces, figures and parameter sweeps. It does not supply the original perturbed network snapshots or executable Greedy SM code for the largest cases. The fresh DC series uses the same network files for every method, identical fixed non-slack active dispatch on each point and the repository's seeded load perturbation convention. Transformer taps, shunts and topology stay at their case values. The large-grid results therefore measure a new matched experiment. They cannot be paired by sample ID to the ZIP's original perturbations.

The score is the sum of out-of-band voltage magnitudes in p.u. and generator reactive excess in p.u. on the system MVA base. Contributors below 1e-6 are ignored. The engineering audit independently reconstructs both ends of every AC branch, bus shunts, active and reactive dispatch, thermal overload and angle excess. It includes slack-generator limits. On the saved case1354 inputs, 171 optional results met V/Q limits and zero passed the full engineering audit. On case7336, all ten DC-dispatch optional results had an active-power limit violation and a thermal overload. Feasibility restoration for voltage and Q alone does not settle either issue.

## Control policy

1. Solve AC PF at the fixed dispatch. The standard policy clamps exhausted PV-bus Q capability, tries a smaller set if the nonlinear PF fails, and retains the best converged state visited. The interleaved version tests fractional Q movement, releases the partial clamp at its achieved voltage schedule, and offers a voltage step between accepted Q adjustments.
2. Consider the three largest voltage violations and shortlist up to six available PV generator buses for each via the adjoint voltage-setpoint sensitivity. At a fixed state, let T map donor setpoint changes to all voltages and R map the same changes to generator Q. For group D, the physical MVAr response of voltages is T[:,D] times the inverse of R[D,D], with Q expressed on system base. This accounts for both donors giving up their local voltage constraint. Ill-conditioned blocks are rejected. Fully clamped generators stay at their limit for the remainder of a trajectory.
3. Evaluate a singleton, then a second generator anchored on the best singleton. Equal and fitted sharing rank pair membership using the same screening criterion at a common state. The fitted policy searches seven interior weights and refines the best bracket continuously between 2.5% and 97.5%. Equal sharing uses 50/50. The pair-first policies can fall back to a singleton. The optional policy ranks the available singleton and pair proposals together, with a 1e-7 preference for a singleton at a numerical tie.
4. Bound the signed group command by predicted Q headroom at every generator bus, including slack, and by a 0.04 p.u. voltage trust region. The group can supply a partial correction. Solve the full nonlinear AC equations with the proposed Q commands, check the actual V/Q score and reject new or increased Q excess. Try smaller steps on rejection. Restore participating terminal voltage schedules at their achieved values. The accepted state solves ordinary PV equations at those schedules. This is an outer setpoint-restoration experiment with hard voltage bounds as targets. The experiment does not simulate a finite-slope droop curve or dynamic AVR response.
5. Several machines at one bus share one voltage actuator. The model enforces their aggregate Q interval, reconstructs a bounded individual allocation when possible, and counts unavoidable excess outside that interval. The reported group members are generator buses. The greedy SM comparator uses sequential rank-one row replacements, re-ranks the remaining voltage violations at the updated linear prediction, then solves the nonlinear swapped equations. Its common all-Q phase and donor eligibility rules are stated experimental choices. The manuscript also explored reassigning existing PQV donors.

The 20-PF budget for grids above 1,000 buses and the 30-PF budget for the others include initial, failed, backtracking and Q-limit solves. Each sparse Newton solve allows 40 iterations unless the 50/50 sensitivity run is selected. A method returns the best nonlinear V/Q score it found. Counts of shared steps describe the accepted trajectory, which may extend beyond the best returned state.

## Results and reproduction

[Method summaries](method_summary.csv), [paired counts](paired_counts.csv), [point-level pairs](paired_scores.csv), [actual branch control runs](branch_controls.csv), [case and dispatch checks](seeded_input_checks.csv), [saved baseline checks](saved_input_checks.csv), [finite-difference and PV replay checks](derivative_checks.csv) and [base PF continuation](continuation.csv) are available as CSV. [Optional recruitment results](optional_runs.csv) contain the independent engineering violations and residuals. [Holdout traces](holdout_runs.jsonl) and [assignment traces](optional_runs.jsonl) identify actual donor and recipient IDs. [Comparison figure](sharing_comparison.png).

From the repository root, use the Julia project and Python with NumPy, SciPy, pandas and Matplotlib. The local network and saved-input directory is `bus_swap_data`. The preparation script exports a compact cache in the system temporary directory. The experiment runner accepts an explicit output path and refuses to overwrite existing runs.

```powershell
julia --project=. --compiled-modules=existing run_scripts/prepare_reactive_sharing.jl
$env:SHARE_CASES='case2869_pegase,case7336,case9241_pegase'
$env:SHARE_FIRST_SAMPLE='4'
$env:SHARE_LAST_SAMPLE='10'
julia --project=. --compiled-modules=existing run_scripts/prepare_reactive_sharing.jl
$env:SHARE_CASES='case240,case_ACTIVSg2000,case2869_pegase,case7336,case9241_pegase'
$env:SHARE_FIRST_SAMPLE='1'
$env:SHARE_LAST_SAMPLE='1'
$env:SHARE_WITNESS_ONLY='true'
julia --project=. --compiled-modules=existing run_scripts/prepare_reactive_sharing.jl
python run_scripts/compare_reactive_sharing.py --methods select_q --engineering --trace --output "$env:TEMP/sharing-replay.csv"
```

[PF equations and audit](../../run_scripts/sharing_ac.py), [control policies](../../run_scripts/sharing_policies.py), [comparison runner](../../run_scripts/compare_reactive_sharing.py), [current-branch control runner](../../run_scripts/compare_sharing_branch_controls.jl) and [analysis](../../run_scripts/analyze_reactive_sharing.py) provide the implementation. The experiment is isolated from the library's default solver.

To reproduce the schedule-path diagnostic after generating the witnessed input, run `julia --project=. --compiled-modules=existing run_scripts/export_sharing_witness.jl` followed by `python run_scripts/compare_sharing_witness_path.py`. [Run configuration, witness residuals and source hashes](configuration.json).

## Network-wide reactive control

At a converged dispatch, every eligible non-slack PV generator bus can change Q. For each violated voltage or generator-Q limit, let $d_i$ be its absolute distance to the nearest bound in per unit. Let $S_{ig}$ be the signed first-order change in that quantity per unit of independently commanded Q at generator bus $g$, with all eligible generators released together. Each responsive row distributes its gap in proportion to absolute sensitivity.

$$
a_g=\sum_i d_i\,\frac{|S_{ig}|}{\sum_h |S_{ih}|}.
$$

The code uses this score as a preference when choosing movements. A sparse linear program minimizes the sum of predicted voltage and Q excess plus a small movement cost of $10^{-4}\sum_g |\Delta Q_g|/(1+a_g/\max_h a_h)$. With zero influence all movement costs are equal. The signed AC Jacobian couples all commands to all bus states. The solve limits predicted voltage changes to 0.04 p.u., respects each generator bus's available Q movement and permits residual violations. The slack phasor stays fixed and slack Q is included. Co-located units share one bus actuator.

The implementation factors a sparse AC Jacobian to obtain sensitivities and uses HiGHS for the linear program. SMW appears only in separate bus-swap comparators. Its rank-update formula plays no role in selecting or applying these Q commands.

For each proposed vector the solver verifies the full or a reduced step with a nonlinear AC power flow. Acceptance requires a lower measured V/Q score and no increased Q excess on any generator bus beyond tolerance. The solved terminal voltages become the local PV references for the next step. The target is aggregate improvement, so some voltage violations can worsen while others clear. Each trace reports the number of eligible and moving generator buses, actual MVAr increments, and voltage violations before and after.

- `global_q` applies the joint correction from the starting AC state.
- `global_q_clamped` retains the earlier controller's Q-limit enforcement stage before the joint correction. This gives the closest comparison of simultaneous versus one-target voltage correction.
- `global_q_fallback` starts with the joint correction. If no joint trial is accepted and PV buses still violate Q limits, it enables the earlier Q-limit stage using its remaining PF budget. This variant was added after observing large residuals in some 1,354-bus runs.
- The two `_uniform` controls repeat the direct and clamp-first experiments with a constant Q movement cost. All variables, signed constraints and budgets are otherwise identical. They isolate the effect of the absolute-sensitivity preference on the 300 saved inputs from case300 and case1354.

[Joint linear program](../../run_scripts/sharing_global.py), [nonlinear acceptance and Q-limit handling](../../run_scripts/sharing_policies.py), [paired results by case and dispatch family](global_comparison.csv), [direct and clamp-first runs](global_runs.csv), [fallback runs](global_fallback.csv), and [9,241-bus schedule path](global_witness_path.csv).

### Results on matched inputs

Each entry counts operating scenarios where the returned AC state meets every voltage and generator Q bound to the experiment's 1e-6 p.u. tolerance. The same initial inputs, PF caps (20 or 30), and Newton caps (40) apply. The joint methods also solve linear programs, so equal PF caps do not imply equal runtime.

| Grid and dispatch family | Scenarios | Earlier one-target sharing | Joint from start | Q limits first, then joint | Joint with Q-limit fallback |
|---|---:|---:|---:|---:|---:|
| 300 buses, saved | 100 | 0 | 54 | 54 | 54 |
| 1,354 buses, saved | 200 | 171 | 186 | 196 | 197 |
| 2,869 buses, fresh DC dispatch | 10 | 0 | 7 | 0 | 7 |
| 7,336 buses, fresh DC dispatch | 10 | 5 | 3 | 9 | 10 |
| 9,241 buses, fresh DC dispatch | 10 | 0 | 0 | 0 | 0 |
| All 12 grids and dispatch families | 787 | 434 | 610 | 600 | 629 |

All 200 saved 1,354-bus scenarios converged. With Q limits handled first, 196 met every V/Q limit and the four remaining scenarios had voltage excess only. On all 196, the independent audit also found an active-power limit violation and a thermal overload. On the 300-bus grid all 54 cleared by the fallback method passed the full engineering audit.

For example, on saved 1,354-bus scenario 13, after Q-limit processing the joint controller considered 128 eligible generator buses and changed Q at 30 in one accepted update. Ten increased injection and 20 decreased it. Voltage violations fell from 57 buses to 10 and Q violations from 12 generator buses to zero. Further joint updates cleared the remaining voltages. The one-target controller exhausted its budget with residual voltage and Q violations on this input.

The fallback method lowered V/Q excess on 337 matched scenarios, tied on 436 and increased it on two versus one-target sharing. Twelve initial PF failures count in the 787 attempted scenarios. Against the actual alternating-swap branch on its 25 matched inputs, the fallback rule cleared 23 versus nine (16 lower scores and nine ties). Against the manuscript-style 72-pair greedy SM reconstruction, the fallback cleared ten of ten 7,336-bus dispatches versus seven. The original perturbed snapshots from the manuscript were unavailable for that comparison.

On the 300 saved inputs in the uniform-cost experiment, Q-limit-first joint control cleared 54/100 and 196/200 with either movement cost. Network-wide coordination accounts for the large increase in cleared cases in that comparison. On the 1,354-bus grid, starting jointly with no fallback yielded a much larger mean residual (10.868) than the one-target rule (0.167), despite clearing 186 cases. Restoring the Q-limit stage reduced this mean to 0.00093 with Q limits first and 0.00107 with fallback.

The 9,241-bus fresh dispatch cohort had three converged starting states and seven failures. On the separate path from a known AC-feasible state, the direct joint controller cleared all eight converged schedules, compared with one for the one-target method. The original schedule at the end of this path failed the common starting PF. These nine related schedules are additional diagnostics and are excluded from the 787 scenarios.

To reproduce with prepared inputs, set `SHARE_EDGE_CACHE` to the matching export containing branch and shunt data if the input cache contains older branch-only exports. Run the existing runner with `--methods global_q global_q_clamped --trace --engineering --output research/reactive_sharing/global_runs.csv` and separately with `--methods global_q_fallback` and output `global_fallback.csv`. For each uniform control, use `--cases case300 case1354_pegase --scenarios saved --engineering` and output `global_uniform_saved.csv` or `global_uniform_clamped_saved.csv`, respectively, in the same directory. Use fresh output paths when replaying archived runs. Run `python run_scripts/analyze_global_sharing.py` to verify input hashes, PF budgets, AC residuals, and independently reconstructed V/Q violations and regenerate the comparison.
