# Reproducible AC bus-switching comparison. Run from the repository with:
# julia --project=. --compiled-modules=existing run_scripts/compare_smw_batches.jl
# BATCH_CASES=case14,case57,case300[,case1354_pegase]
# BATCH_SAMPLES=3 BATCH_REPS=2 BATCH_SEEDS=11,29,47 BATCH_SCENARIOS=native,stress
# BATCH_SIZE=2 BATCH_RAW_BUDGET=16 BATCH_NONLINEAR_BUDGET=3
# BATCH_MAX_ACPF=10 BATCH_MAX_NR=40 BATCH_STRESS_WIDTH=0.01
# BATCH_NO_NEW=true (false is an explicitly relaxed V/Q-tradeoff ablation)
# BATCH_OUTPUT=<directory> BATCH_METHODS=<comma-separated method names>
# Each method sees exactly the same operating point; proposal seeds never
# change loads. CSV includes failed calls. OPF preparation is outside timing.

using PowerModels
using Ipopt
using JuMP
using Random
using LinearAlgebra
using Statistics
using Printf
using Dates
using SHA

const BATCH_REPO = abspath(joinpath(@__DIR__, ".."))
const BATCH_STAT_KEYS = [
    "raw_attempts", "subset_evaluations", "deterministic_evaluations", "candidate_rejections", "duplicate_draws", "nonlinear_attempts",
    "nonlinear_rejections", "accepted_batches", "q_limit_events", "jacobian_factorizations",
    "screening_factorizations", "newton_jacobian_evaluations",
    "adjoint_solves", "forward_solves", "factorization_time", "sensitivity_time",
    "selection_time", "predictor_time", "newton_time", "newton_iters",
]

function batch_config()
    ints(key, default) = parse(Int, get(ENV, key, string(default)))
    words(key, default) = strip.(split(get(ENV, key, default), ','; keepempty=false))
    cfg = (
        cases=words("BATCH_CASES", "case14,case57,case300"),
        scenarios=words("BATCH_SCENARIOS", "native,stress"),
        samples=ints("BATCH_SAMPLES", 3), reps=ints("BATCH_REPS", 2),
        seeds=parse.(Int, words("BATCH_SEEDS", "11,29,47")),
        operating_seed=ints("BATCH_OPERATING_SEED", 20260904),
        k=ints("BATCH_SIZE", 2), raw=ints("BATCH_RAW_BUDGET", 16),
        nonlinear=ints("BATCH_NONLINEAR_BUDGET", 3),
        max_acpf=ints("BATCH_MAX_ACPF", 10), max_nr=ints("BATCH_MAX_NR", 40),
        no_new=parse(Bool, get(ENV, "BATCH_NO_NEW", "true")),
        stress_width=parse(Float64, get(ENV, "BATCH_STRESS_WIDTH", "0.01")),
        output=abspath(get(ENV, "BATCH_OUTPUT", joinpath(BATCH_REPO, "bus_swap_data", "results", "batch_comparison"))),
        methods=Set(words("BATCH_METHODS", "")),
    )
    @assert cfg.samples > 0 && cfg.reps > 0 && !isempty(cfg.seeds)
    @assert cfg.k > 0 && cfg.raw >= 0 && cfg.nonlinear > 0 && cfg.stress_width > 0
    @assert all(s -> s in ("native", "stress"), cfg.scenarios)
    return cfg
end

function batch_case_path(name)
    for path in (joinpath(BATCH_REPO, "bus_swap_data", "test_cases", "network_info", name, "$name.m"),
                 joinpath(BATCH_REPO, "test", "data", "matpower", "$name.m"))
        isfile(path) && return path
    end
    return nothing
end

function batch_methods(cfg)
    methods = [
        (name="no_switch", kind=:plain, kwargs=(enforce_q_lims=false,)),
        (name="q_limits", kind=:plain, kwargs=(enforce_q_lims=true,)),
        (name="nearest", kind=:sequential, kwargs=(swap_technique="nearest_gen", use_smw_warmstart=false)),
        (name="nearest_warm", kind=:sequential, kwargs=(swap_technique="nearest_gen", use_smw_warmstart=true)),
        (name="sensitivity", kind=:sequential, kwargs=(swap_technique="sensitivity_score", use_smw_warmstart=false, score_collateral_aware=true)),
        (name="sensitivity_warm", kind=:sequential, kwargs=(swap_technique="sensitivity_score", use_smw_warmstart=true, score_collateral_aware=true)),
        (name="batch_deterministic", kind=:batch, kwargs=(swap_technique="batch_deterministic",)),
        (name="batch_uniform", kind=:batch, kwargs=(swap_technique="batch_uniform",)),
        (name="batch_volume", kind=:batch, kwargs=(swap_technique="batch_volume",)),
    ]
    if !isempty(cfg.methods)
        unknown = setdiff(cfg.methods, Set(m.name for m in methods))
        isempty(unknown) || error("Unknown BATCH_METHODS: $(join(unknown, ','))")
        filter!(m -> m.name in cfg.methods, methods)
    end
    return methods
end

function batch_operating_point(base, name, sample, cfg)
    data = deepcopy(base)
    # Explicit byte sum is stable between Julia processes, unlike hash(name).
    rng = MersenneTwister(cfg.operating_seed + 1009 * sum(codeunits(name)) + sample)
    scale = sample == 1 ? 1.0 : 0.95 + 0.15 * rand(rng)
    for id in sort!(collect(keys(data["load"])); by=x -> parse(Int, x))
        load = data["load"][id]
        factor = sample == 1 ? 1.0 : scale * (0.98 + 0.04 * rand(rng))
        load["pd"] *= factor
        load["qd"] *= factor
    end
    # Unrestricted donor pool, ordered by bus ID, shared by all methods.
    donors = sort!(unique([g["gen_bus"] for g in values(data["gen"]) if g["gen_status"] != 0]))
    data["pv_pairs"] = Dict{Int,Vector{Int}}(b["bus_i"] => copy(donors) for b in values(data["bus"]))
    return data, scale
end

batch_excess(x, lo, hi) = max(lo - x, x - hi, 0.0)

"Audit returned voltages and dispatch against the original input constraints."
function batch_metrics(data, result; tol=1e-6, residual_tol=1e-5)
    failed = (converged=false, feasible_vq=false, feasible_full=false, residual=Inf,
              nv_v=-1, nv_q=-1, nv_p=-1, nv_flow=-1, nv_angle=-1,
              mag_v=Inf, mag_q=Inf, mag_p=Inf, mag_flow=Inf, mag_angle=Inf)
    sol = get(result, "solution", nothing)
    sol isa AbstractDict && haskey(sol, "bus") && haskey(sol, "gen") || return failed
    status = get(result, "termination_status", false)
    status_ok = status === true || string(status) in ("LOCALLY_SOLVED", "OPTIMAL", "ALMOST_LOCALLY_SOLVED")
    status_ok || return failed
    state = deepcopy(data)
    for (id, bus) in data["bus"]
        bus["bus_type"] == 4 && continue
        haskey(sol["bus"], id) || return failed
        sb = sol["bus"][id]
        all(isfinite, (get(sb, "vm", NaN), get(sb, "va", NaN))) && sb["vm"] > 0 || return failed
    end
    for (id, gen) in data["gen"]
        gen["gen_status"] == 0 && continue
        haskey(sol["gen"], id) || return failed
        all(isfinite, (get(sol["gen"][id], "pg", NaN), get(sol["gen"][id], "qg", NaN))) || return failed
    end
    PowerModels.update_data!(state, sol)
    PowerModels.update_data!(state, PowerModels.calc_branch_flow_ac(state))
    balance = PowerModels.calc_power_balance(state)["bus"]
    residual = maximum((max(abs(balance[id]["p_delta"]), abs(balance[id]["q_delta"]))
                        for (id, b) in state["bus"] if b["bus_type"] != 4); init=0.0)
    vv = [batch_excess(b["vm"], data["bus"][id]["vmin"], data["bus"][id]["vmax"])
          for (id, b) in state["bus"] if b["bus_type"] != 4]
    qv = [batch_excess(g["qg"], data["gen"][id]["qmin"], data["gen"][id]["qmax"])
          for (id, g) in state["gen"] if g["gen_status"] != 0]
    pv = [batch_excess(g["pg"], data["gen"][id]["pmin"], data["gen"][id]["pmax"])
          for (id, g) in state["gen"] if g["gen_status"] != 0]
    fv = Float64[]; av = Float64[]
    for (id, br) in state["branch"]
        br["br_status"] == 0 && continue
        limit = get(data["branch"][id], "rate_a", 0.0)
        limit > 0 && push!(fv, max(hypot(br["pf"], br["qf"]), hypot(br["pt"], br["qt"])) - limit)
        diff = state["bus"][string(br["f_bus"])]["va"] - state["bus"][string(br["t_bus"])]["va"]
        push!(av, batch_excess(diff, get(br, "angmin", -Inf), get(br, "angmax", Inf)))
    end
    count_bad(v) = count(x -> x > tol, v)
    total_bad(v) = sum((x for x in v if x > tol); init=0.0)
    converged = isfinite(residual) && residual <= residual_tol
    feasible_vq = converged && count_bad(vv) == 0 && count_bad(qv) == 0
    return (converged=converged, feasible_vq=feasible_vq,
            feasible_full=feasible_vq && count_bad(pv) == 0 && count_bad(fv) == 0 && count_bad(av) == 0,
            residual=residual, nv_v=count_bad(vv), nv_q=count_bad(qv), nv_p=count_bad(pv),
            nv_flow=count_bad(fv), nv_angle=count_bad(av), mag_v=total_bad(vv), mag_q=total_bad(qv),
            mag_p=total_bad(pv), mag_flow=total_bad(fv), mag_angle=total_bad(av))
end

"Construct bounds containing a separately audited ACOPF feasible witness."
function batch_stressed_point(native, cfg)
    t0 = time_ns()
    optimizer = JuMP.optimizer_with_attributes(Ipopt.Optimizer, "print_level" => 0,
        "sb" => "yes", "tol" => 1e-8, "max_iter" => 1000)
    function build_witness(pm)
        PowerModels.build_opf(pm)
        # This checkout deliberately omits slack-Q bounds in its generic
        # variable builder. A full-feasibility witness must include them.
        for (id, gen) in PowerModels.ref(pm, :gen)
            qg = PowerModels.var(pm, :qg, id)
            JuMP.set_lower_bound(qg, gen["qmin"])
            JuMP.set_upper_bound(qg, gen["qmax"])
        end
        # Paired swaps never release the slack voltage. Preserve that control
        # when constructing the separate engineering-feasibility witness.
        for (id, bus) in PowerModels.ref(pm, :bus)
            bus["bus_type"] == 3 || continue
            vm = PowerModels.var(pm, :vm, id)
            fixed_vm = native["bus"][string(id)]["vm"]
            JuMP.@constraint(pm.model, vm == fixed_vm)
        end
    end
    witness = PowerModels.solve_model(deepcopy(native), PowerModels.ACPPowerModel, optimizer, build_witness)
    wm = batch_metrics(native, witness)
    wm.feasible_full || error("ACOPF witness failed independent full-feasibility audit: $wm")
    stressed = deepcopy(native)
    # The witness dispatch makes existence meaningful for this fixed-P PF.
    # Input voltage schedules remain the original case schedules.
    for (id, g) in witness["solution"]["gen"]
        stressed["gen"][id]["pg"] = g["pg"]
    end
    for (id, bus) in stressed["bus"]
        bus["bus_type"] == 1 || continue
        v = witness["solution"]["bus"][id]["vm"]
        bus["vmin"] = max(bus["vmin"], v - cfg.stress_width)
        bus["vmax"] = min(bus["vmax"], v + cfg.stress_width)
        bus["vmin"] <= bus["vmax"] || error("Empty stressed voltage interval at bus $id")
    end
    final_audit = batch_metrics(stressed, witness)
    final_audit.feasible_full || error("Tightened-bound witness failed audit: $final_audit")
    return stressed, (preparation_time=(time_ns()-t0)/1e9, witness_residual=final_audit.residual,
                      witness_feasible=true, witness_status=string(witness["termination_status"]))
end

function batch_call(method, data, seed, cfg)
    sample = deepcopy(data)
    started = time_ns()
    result = Dict{String,Any}()
    failure = ""
    try
        result = if method.kind == :plain
            PowerModels.compute_ac_pf(sample; mapping=true, method.kwargs...)
        elseif method.kind == :batch
            PowerModels.compute_ac_pf_mult_buses(sample; batch_size=cfg.k, batch_raw_budget=cfg.raw,
                batch_nonlinear_budget=cfg.nonlinear, batch_seed=seed,
                batch_no_new_violations=cfg.no_new,
                max_acpf=cfg.max_acpf, max_nr_iters=cfg.max_nr, method.kwargs...)
        else
            PowerModels.compute_ac_pf_mult_buses(sample; obo=true,
                max_acpf=cfg.max_acpf, max_nr_iters=cfg.max_nr, method.kwargs...)
        end
    catch e
        e isa InterruptException && rethrow()
        failure = sprint(showerror, e)
    end
    elapsed = (time_ns() - started) / 1e9
    metrics = try
        batch_metrics(data, result)
    catch e
        e isa InterruptException && rethrow()
        failure *= " metric_audit: " * sprint(showerror, e)
        batch_metrics(data, Dict{String,Any}())
    end
    row = Dict{String,Any}(string(k) => v for (k, v) in pairs(metrics))
    row["wall_time"] = elapsed
    row["error"] = failure
    row["status"] = string(get(result, "termination_status", "exception"))
    row["swap_iters"] = length(get(result, "solution_history", []))
    row["jac_iters"] = count(j -> !(j isa AbstractVector && isempty(j)), get(result, "jacobian_history", []))
    stats = get(result, "batch_stats", Dict())
    for key in BATCH_STAT_KEYS
        row[key] = get(stats, key, missing)
    end
    histories = get(result, "batch_history", [])
    row["batch_selection_calls"] = 0
    row["multi_recipient_selections"] = 0
    row["accepted_raw_draws"] = 0
    row["rejected_raw_draws"] = 0
    row["sampler_failures"] = 0
    singular_values = Float64[]
    for snapshot in histories
        if haskey(snapshot, :accounting)
            row["batch_selection_calls"] += 1
            row["multi_recipient_selections"] += length(get(snapshot, :recipients, [])) > 1
            accounting = snapshot.accounting
            row["accepted_raw_draws"] += accounting.accepted_draws
            row["rejected_raw_draws"] += accounting.rejected_draws
            row["sampler_failures"] += accounting.sampler_failures
        end
        for outcome in get(snapshot, :outcomes, [])
            haskey(outcome, :sigma_min) && push!(singular_values, outcome.sigma_min)
        end
    end
    row["min_sigma_evaluated_finalist"] = isempty(singular_values) ? missing : minimum(singular_values)
    draws = get(row, "raw_attempts", missing)
    row["observed_draw_acceptance"] = ismissing(draws) || draws == 0 ? missing : row["accepted_raw_draws"] / draws
    if method.kind != :batch
        for key in ("batch_selection_calls", "multi_recipient_selections", "accepted_raw_draws", "rejected_raw_draws", "sampler_failures")
            row[key] = missing
        end
    end
    return row, result
end

function batch_state_comparison!(row, result, baseline, data)
    row["new_v_violations"] = missing
    row["new_q_violations"] = missing
    row["donor_voltage_movement"] = missing
    row["state_voltage_movement"] = missing
    sol = get(result, "solution", nothing); ref = get(baseline, "solution", nothing)
    (sol isa AbstractDict && ref isa AbstractDict && haskey(sol, "bus") && haskey(ref, "bus")) || return
    get(row, "converged", false) || return
    isbad(v, b, lo, hi) = batch_excess(v, b[lo], b[hi]) > 1e-6
    try
        row["new_v_violations"] = count(isbad(sol["bus"][id]["vm"], b, "vmin", "vmax") &&
            !isbad(ref["bus"][id]["vm"], b, "vmin", "vmax") for (id,b) in data["bus"] if b["bus_type"] != 4)
        row["new_q_violations"] = count(isbad(sol["gen"][id]["qg"], g, "qmin", "qmax") &&
            !isbad(ref["gen"][id]["qg"], g, "qmin", "qmax") for (id,g) in data["gen"] if g["gen_status"] != 0)
        row["donor_voltage_movement"] = norm([sol["bus"][id]["vm"] - ref["bus"][id]["vm"]
            for (id,b) in data["bus"] if b["bus_type"] == 2])
        row["state_voltage_movement"] = norm([sol["bus"][id]["vm"] - ref["bus"][id]["vm"]
            for (id,b) in data["bus"] if b["bus_type"] != 4])
    catch e
        e isa InterruptException && rethrow()
        # Missing baseline coordinates are explicitly missing, never zero.
    end
end

batch_csv_cell(x) = ismissing(x) ? "" : "\"" * replace(string(x), '"' => "\"\"") * "\""
function batch_write_csv(path, rows)
    isempty(rows) && return
    preferred = ["case", "scenario", "sample", "proposal_seed", "repetition", "method", "converged", "feasible_vq", "feasible_full"]
    present = union((Set(keys(row)) for row in rows)...)
    columns = vcat(filter(k -> k in present, preferred), sort!(collect(setdiff(present, Set(preferred)))))
    open(path, "w") do io
        println(io, join(columns, ','))
        for row in rows
            println(io, join((batch_csv_cell(get(row, c, missing)) for c in columns), ','))
        end
    end
end

batch_average(rows, key) = isempty(rows) ? NaN : mean(Float64(get(r,key,NaN)) for r in rows)
function batch_present_average(rows, key)
    vals = [Float64(r[key]) for r in rows if haskey(r,key) && !ismissing(r[key])]
    return isempty(vals) ? NaN : mean(vals)
end

function batch_report(path, rows, preparation, cfg)
    open(path, "w") do io
        println(io, "# Batch bus-switching comparison\n")
        println(io, "Generated $(Dates.now()); Julia $(VERSION); BLAS threads $(BLAS.get_num_threads()).\n")
        println(io, "Configuration: `$(repr(cfg))`.\n")
        println(io, "All methods share each operating point and an unrestricted, sorted donor pool. Sample 1 uses the original loads; later samples use fixed seeded 0.95–1.10 common scaling and ±2% per-load variation. Native retains original dispatch and bounds. Stress uses separately audited ACOPF dispatch and PQ voltage bands within ±$(cfg.stress_width) pu of its feasible witness, with original slack voltage fixed in the witness model and original PV voltage schedules retained in the PF input. The witness proves engineering feasibility at that dispatch and slack control; it does not guarantee reachability by a particular sequence of paired swaps or unchanged unreleased PV schedules. No samples are selected according to a switching method's outcome. Preparation failures remain in preparation.csv.\n")
        println(io, "Every measured solve is retained, including exceptions and nonconvergence. Convergence requires solver success, finite positive voltage, and independently recomputed AC balance residual ≤1e-5 pu. V/Q feasibility requires all active generator Q and bus V limits within 1e-6; full feasibility also checks active generation, both-end branch MVA and angle-difference limits. Violation means below use converged calls only; failure rates use all calls. Timing includes all solver work, excludes metric audit and input copying, and follows one untimed warmup per method and case/scenario. Execution order rotates across repetitions/seeds/samples. Repetitions are timing observations, not independent load samples.\n")
        println(io, "The sequential methods relinearize after each swap and are a separate baseline. The nearest_warm row enables the existing SMW flag; in the legacy nearest_gen implementation this flag does not compute an SMW predictor, so it is a flag-control measurement. Batch methods use the same recipient size, configured raw proposal cap, nonlinear finalist cap and fallback policy. Actual consumed work can differ. Raw attempts include rejected/duplicate proposals; accepted proposals are not IID from the unrestricted proposal law. A random proposal cap is not a guarantee of that many accepted proposals. Actual counters below distinguish budgets from consumed work. Equal random-draw caps do not imply equal total search work: subset_evaluations and deterministic_evaluations expose that difference. The retained-incumbent guarantee applies at a common snapshot against the shared deterministic incumbent; it does not compare entire deterministic multi-finalist trajectories.\n")
        println(io, "Cross-engine timing also includes different bookkeeping: legacy methods retain full Jacobian/state histories, whereas the batch host retains summaries and solutions. Legacy jac_iters counts Jacobian evaluations, not trust-region iterations. Basic no_switch/q_limits retain the original solver's iteration settings; switching methods use the configured caps. Batch trials guard P/branch limits; the no-new-V/Q policy is $(cfg.no_new ? "enabled" : "disabled for an explicitly relaxed tradeoff ablation"). These policies differ from legacy switching. These differences preclude attributing sequential-versus-batch timings or quality entirely to the update formula. Deterministic, uniform and volume rows share the same batch host and acceptance policy. The witness builder explicitly includes slack-generator Q bounds, which this checkout's generic OPF variable builder omits.\n")
        println(io, "| Case | Scenario | Method | Calls | Conv % | V/Q % | Full % | Mean V excess (conv) | Mean Q excess (conv) | Median ms | Raw/call | Nonlinear/call | Accepted/call |")
        println(io, "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        groups = sort!(unique((r["case"],r["scenario"],r["method"]) for r in rows))
        for (case,scenario,method) in groups
            rs = filter(r -> (r["case"],r["scenario"],r["method"]) == (case,scenario,method), rows)
            cs = filter(r -> r["converged"],rs)
            @printf(io, "| %s | %s | %s | %d | %.1f | %.1f | %.1f | %.6g | %.6g | %.3f | %.2f | %.2f | %.2f |\n",
                case,scenario,method,length(rs),100batch_average(rs,"converged"),100batch_average(rs,"feasible_vq"),
                100batch_average(rs,"feasible_full"),batch_average(cs,"mag_v"),batch_average(cs,"mag_q"),
                1000median(r["wall_time"] for r in rs),batch_present_average(rs,"raw_attempts"),
                batch_present_average(rs,"nonlinear_attempts"),batch_present_average(rs,"accepted_batches"))
        end
        println(io,"\nBatch work per measured call (milliseconds for timings; NaN denotes unavailable instrumentation). Nonlinear time includes trial cloning, active-set refreshes and limit validation.\n")
        println(io,"| Case | Scenario | Method | Subset evaluations | Deterministic evaluations | Rejected sets | Duplicate draws | Rejected nonlinear | Q events | Screening factors | Newton J evals | Newton iterations | Adjoint RHS | Forward RHS | Assembly/factor ms | Sensitivity ms | Selection ms | Predictor ms | Nonlinear + validation ms |")
        println(io,"|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for (case,scenario,method) in groups
            startswith(method,"batch_") || continue
            rs=filter(r -> (r["case"],r["scenario"],r["method"])==(case,scenario,method),rows)
            keys=("subset_evaluations","deterministic_evaluations","candidate_rejections","duplicate_draws","nonlinear_rejections","q_limit_events",
                  "screening_factorizations","newton_jacobian_evaluations","newton_iters",
                  "adjoint_solves","forward_solves","factorization_time",
                  "sensitivity_time","selection_time","predictor_time","newton_time")
            values=[batch_present_average(rs,key)*(endswith(key,"_time") ? 1000 : 1) for key in keys]
            println(io,"| $case | $scenario | $method | " * join((@sprintf("%.3f",x) for x in values)," | ") * " |")
        end
        println(io,"\nProposal-seed variation aggregates timing repetitions within each seed; these are not additional independent operating points.\n")
        println(io,"| Case | Scenario | Method | Seed | V/Q % | Mean V excess (conv) | Mean Q excess (conv) | Median ms |")
        println(io,"|---|---|---|---:|---:|---:|---:|---:|")
        for (case,scenario,method) in groups
            method in ("batch_uniform","batch_volume") || continue
            for seed in cfg.seeds
                rs=filter(r -> (r["case"],r["scenario"],r["method"],r["proposal_seed"])==(case,scenario,method,seed),rows)
                isempty(rs) && continue
                cs=filter(r -> r["converged"],rs)
                @printf(io,"| %s | %s | %s | %d | %.1f | %.6g | %.6g | %.3f |\n",case,scenario,method,seed,
                    100batch_average(rs,"feasible_vq"),batch_average(cs,"mag_v"),batch_average(cs,"mag_q"),
                    1000median(r["wall_time"] for r in rs))
            end
        end
        println(io, "\nPaired random comparisons below match case, scenario, sample, seed and repetition. W/T/L compares convergence first, then total V+Q violation in pu; a failure cannot beat a converged call. This reporting score does not assert the implementation's incumbent guarantee. Timing ratios include failed calls.\n")
        println(io, "| Case | Scenario | Random method | Paired calls | W/T/L vs deterministic | Median time ratio | Δ V/Q feasibility (pp) |")
        println(io, "|---|---|---|---:|---:|---:|---:|")
        matchkey(r) = (r["case"],r["scenario"],r["sample"],r["proposal_seed"],r["repetition"])
        deterministic = Dict(matchkey(r)=>r for r in rows if r["method"]=="batch_deterministic")
        for (case,scenario,method) in groups
            method in ("batch_uniform","batch_volume") || continue
            rs = filter(r -> (r["case"],r["scenario"],r["method"])==(case,scenario,method) && haskey(deterministic,matchkey(r)), rows)
            isempty(rs) && continue
            w=t=l=0; ratios=Float64[]; fd=Float64[]
            for r in rs
                d=deterministic[matchkey(r)]
                score(x)=x["converged"] ? x["mag_v"]+x["mag_q"] : Inf
                if r["converged"] != d["converged"]
                    r["converged"] ? (w+=1) : (l+=1)
                elseif !r["converged"] || abs(score(r)-score(d)) <= 1e-8
                    t+=1
                elseif score(r)<score(d)
                    w+=1
                else
                    l+=1
                end
                push!(ratios,r["wall_time"]/d["wall_time"])
                push!(fd,Float64(r["feasible_vq"])-Float64(d["feasible_vq"]))
            end
            @printf(io,"| %s | %s | %s | %d | %d/%d/%d | %.3f | %+.1f |\n",case,scenario,method,length(rs),w,t,l,median(ratios),100mean(fd))
        end
        println(io,"\nTiming breakdown is available in runs.csv: factorization_time includes embedded-Jacobian assembly and factorization; sensitivity_time, selection_time and predictor_time cover their separate stages; newton_time includes nonlinear trial cloning, active-set refreshes and limit validation. These timed stages are disjoint, with some bookkeeping outside them. Missing values mean uninstrumented, never zero. Small components may round to zero at the host timer's resolution. Screening factorization and Newton Jacobian-evaluation counts are observed; total numeric Newton factorization counts are unavailable and remain missing. Per-seed outcomes, all exceptions, new V/Q violations, donor/state voltage movements and independent residuals are retained there.\n")
        failures=count(p -> !isempty(get(p,"error","")),preparation)
        println(io,"Preparation records: $(length(preparation)); failures: $failures. Study conclusions should separate small exhaustive candidate pools, Q-dominated native cases and actual accepted multi-recipient batches. No general speed or nonlinear-quality claim follows from the sampling identities alone.")
    end
end

function batch_main()
    cfg=batch_config(); methods=batch_methods(cfg)
    mkpath(cfg.output)
    PowerModels.logger_config!("error"); PowerModels.silence()
    BLAS.set_num_threads(1)
    rows=Dict{String,Any}[]; preparation=Dict{String,Any}[]
    println("Batch comparison: $(cfg.output)")
    for name in cfg.cases
        path=batch_case_path(name)
        if path===nothing
            push!(preparation,Dict("case"=>name,"error"=>"Case file unavailable")); continue
        end
        base=PowerModels.parse_file(path)
        checksum=bytes2hex(sha256(read(path)))
        warmed=Set{String}()
        for sample in 1:cfg.samples
            native,scale=batch_operating_point(base,name,sample,cfg)
            for scenario in cfg.scenarios
                prep=Dict{String,Any}("case"=>name,"scenario"=>scenario,"sample"=>sample,"case_sha256"=>checksum,
                    "operating_seed"=>cfg.operating_seed,"common_load_scale"=>scale,"error"=>"")
                data=native
                if scenario=="stress"
                    try
                        data,info=batch_stressed_point(native,cfg)
                        merge!(prep,Dict(string(k)=>v for (k,v) in pairs(info)))
                    catch e
                        e isa InterruptException && rethrow()
                        prep["error"]=sprint(showerror,e)
                        push!(preparation,prep)
                        println("[$name/$scenario/$sample] preparation failed: $(prep["error"])")
                        batch_write_csv(joinpath(cfg.output,"preparation.csv"),preparation)
                        continue
                    end
                end
                push!(preparation,prep)
                baseline_method=(name="reference",kind=:plain,kwargs=(enforce_q_lims=false,))
                _,baseline=batch_call(baseline_method,data,first(cfg.seeds),cfg)
                if !(scenario in warmed)
                    println("[$name/$scenario] warming $(length(methods)) methods")
                    for method in methods
                        row,_=batch_call(method,data,first(cfg.seeds),cfg)
                        isempty(row["error"]) || println("  warmup $(method.name): $(row["error"])")
                    end
                    push!(warmed,scenario)
                end
                for (seed_index,seed) in enumerate(cfg.seeds), rep in 1:cfg.reps
                    order=circshift(methods,mod(sample+seed_index+rep-3,length(methods)))
                    for method in order
                        row,result=batch_call(method,data,seed,cfg)
                        merge!(row,Dict("case"=>name,"scenario"=>scenario,"sample"=>sample,"proposal_seed"=>seed,
                            "repetition"=>rep,"method"=>method.name,"operating_seed"=>cfg.operating_seed,
                            "raw_budget"=>cfg.raw,"nonlinear_budget"=>cfg.nonlinear,"batch_size"=>cfg.k,
                            "case_sha256"=>checksum))
                        batch_state_comparison!(row,result,baseline,data)
                        push!(rows,row)
                        @printf("[%s/%s/%d seed=%d rep=%d] %-20s conv=%s VQ=%s |V|=%.4g |Q|=%.4g %.3fs\n",
                            name,scenario,sample,seed,rep,method.name,row["converged"],row["feasible_vq"],row["mag_v"],row["mag_q"],row["wall_time"])
                    end
                    batch_write_csv(joinpath(cfg.output,"runs.csv"),rows)
                end
                batch_write_csv(joinpath(cfg.output,"preparation.csv"),preparation)
                batch_report(joinpath(cfg.output,"summary.md"),rows,preparation,cfg)
            end
        end
    end
    batch_write_csv(joinpath(cfg.output,"runs.csv"),rows)
    batch_write_csv(joinpath(cfg.output,"preparation.csv"),preparation)
    batch_report(joinpath(cfg.output,"summary.md"),rows,preparation,cfg)
    println("Completed $(length(rows)) measured calls; report: $(joinpath(cfg.output,"summary.md"))")
    return rows,preparation
end

if abspath(PROGRAM_FILE)==@__FILE__
    batch_main()
end
