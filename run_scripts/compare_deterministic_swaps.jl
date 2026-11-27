# Deterministic single-versus-multiple swap experiments. From the repo root:
# julia --project=. --startup-file=no --compiled-modules=existing run_scripts/compare_deterministic_swaps.jl
# DS_CASES=case14,case30,case39,case57,case118,case300,case1354_pegase
# DS_SAMPLES=3 DS_REPS=3 DS_SCENARIOS=native,stress DS_SIZES=1,2,3
# DS_POLICIES=strict,tradeoff DS_MAX_ACPF=50 DS_MAX_NR=40 DS_NONLINEAR=3
# DS_OUTPUT=research/deterministic_comparison DS_STRESS_WIDTH=0.01
# DS_LEGACY=true includes the original sensitivity single swap, with/without SMW.
# DS_* configuration is independent of the older BATCH_* experiment settings.

include(joinpath(@__DIR__, "compare_smw_batches.jl"))

function deterministic_config()
    words(key, default) = strip.(split(get(ENV, key, default), ','; keepempty=false))
    ints(key, default) = parse(Int, get(ENV, key, string(default)))
    cfg = (
        cases=words("DS_CASES", "case14,case30,case39,case57,case118,case300,case1354_pegase"),
        scenarios=words("DS_SCENARIOS", "native,stress"),
        sizes=parse.(Int, words("DS_SIZES", "1,2,3")),
        policies=words("DS_POLICIES", "strict,tradeoff"),
        samples=ints("DS_SAMPLES", 3), reps=ints("DS_REPS", 3),
        operating_seed=ints("DS_OPERATING_SEED", 20260904),
        legacy=parse(Bool, get(ENV, "DS_LEGACY", "true")),
        max_acpf=ints("DS_MAX_ACPF", 50), max_nr=ints("DS_MAX_NR", 40),
        nonlinear=ints("DS_NONLINEAR", 3), raw=0, k=1, no_new=true,
        stress_width=parse(Float64, get(ENV, "DS_STRESS_WIDTH", "0.01")),
        output=abspath(get(ENV, "DS_OUTPUT", joinpath(BATCH_REPO, "research", "deterministic_comparison"))),
    )
    @assert cfg.samples > 0 && cfg.reps > 0 && cfg.max_acpf > 0 && cfg.max_nr > 0
    @assert 1 <= cfg.nonlinear <= 32 && cfg.stress_width > 0
    @assert !isempty(cfg.sizes) && 1 in cfg.sizes && all(>(0), cfg.sizes) && allunique(cfg.sizes)
    @assert !isempty(cfg.policies) && allunique(cfg.policies) && all(p -> p in ("strict", "tradeoff"), cfg.policies)
    @assert !isempty(cfg.cases) && allunique(cfg.cases)
    @assert !isempty(cfg.scenarios) && allunique(cfg.scenarios) && all(s -> s in ("native", "stress"), cfg.scenarios)
    return cfg
end

function deterministic_methods(cfg)
    methods = NamedTuple[]
    if cfg.legacy
        for warm in (false, true)
            push!(methods, (name=warm ? "single_smw" : "single_original", kind=:sequential,
                policy="legacy", k=1, kwargs=(swap_technique="sensitivity_score",
                    use_smw_warmstart=warm, score_collateral_aware=true)))
        end
    end
    for policy in cfg.policies, k in cfg.sizes
        push!(methods, (name="$(policy)_k$k", kind=:batch, policy=policy, k=k,
            kwargs=(swap_technique="batch_deterministic",)))
    end
    return methods
end

# Canonical fingerprints do not depend on dictionary iteration order.
function deterministic_fingerprint(value)
    function canonical(io, x)
        if x isa AbstractDict
            print(io, '{')
            for key in sort!(collect(keys(x)); by=string)
                canonical(io, key); print(io, ':'); canonical(io, x[key]); print(io, ',')
            end
            print(io, '}')
        elseif x isa AbstractArray || x isa Tuple
            print(io, '[')
            for y in x
                canonical(io, y); print(io, ',')
            end
            print(io, ']')
        else
            show(io, x)
        end
    end
    io = IOBuffer(); canonical(io, value)
    return bytes2hex(sha256(take!(io)))
end

function deterministic_diagnostics!(row, result, method, cfg, trace)
    row["merit_vq"] = row["mag_v"] + row["mag_q"]
    row["returned_state_sha256"] = deterministic_fingerprint(get(result, "solution", nothing))
    types = get(result, "bus indices", Int[])
    row["returned_pairs"] = types isa AbstractVector ? count(==(5), types) : missing
    row["returned_pv"] = types isa AbstractVector ? count(==(2), types) : missing
    row["returned_pq"] = types isa AbstractVector ? count(==(1), types) : missing
    if method.kind == :sequential
        row["pf_solves"] = count(j -> j isa AbstractVector && isempty(j), get(result, "jacobian_history", []))
        row["jacobian_evaluations"] = row["jac_iters"]
        row["reached_outer_cap"] = row["pf_solves"] >= cfg.max_acpf
        return
    end
    row["pf_solves"] = row["nonlinear_attempts"]
    row["jacobian_evaluations"] = row["newton_jacobian_evaluations"]
    histories = get(result, "batch_history", [])
    row["last_recorded_outer_iteration"] = maximum((h.iteration for h in histories); init=0)
    row["reached_outer_cap"] = row["last_recorded_outer_iteration"] >= cfg.max_acpf
    row["committed_single_batches"] = 0
    row["committed_multi_batches"] = 0
    row["committed_recipient_total"] = 0
    row["largest_committed_batch"] = 0
    row["fallback_selections"] = 0
    seen_iterations = Set{Int}()
    for h in histories
        get(h, :kind, nothing) == :batch || continue
        k = length(h.recipients)
        row["fallback_selections"] += h.iteration in seen_iterations
        push!(seen_iterations, h.iteration)
        accepted = filter(o -> o.reason == :accepted, h.outcomes)
        chosen = isempty(accepted) ? nothing : accepted[argmin([o.merit for o in accepted])]
        if chosen !== nothing
            row["committed_single_batches"] += k == 1
            row["committed_multi_batches"] += k > 1
            row["committed_recipient_total"] += k
            row["largest_committed_batch"] = max(row["largest_committed_batch"], k)
        end
        # Only repetition 1 is traced. Counts refer to the explored trajectory;
        # the returned saved best state can precede these accepted transitions.
        if row["repetition"] == 1
            outcomes = isempty(h.outcomes) ? [nothing] : h.outcomes
            for o in outcomes
                t = Dict{String,Any}(key => row[key] for key in ("case", "scenario", "sample", "method", "policy"))
                merge!(t, Dict("iteration"=>h.iteration, "recipient_count"=>k,
                    "recipients"=>join(h.recipients, ';'), "remaining_nonlinear"=>h.remaining_nonlinear,
                    "subset_evaluations"=>h.accounting.subset_evaluations,
                    "pool_rank_flag"=>h.accounting.pool_rank_flag,
                    "reason"=>o === nothing ? "no_finalist" : string(o.reason),
                    "chosen_transition"=>o !== nothing && o === chosen))
                if o !== nothing
                    merge!(t, Dict("donors"=>join(o.donors, ';'), "trial_merit"=>o.merit,
                        "trial_pf_solves"=>o.nonlinear_attempts, "sigma_min"=>o.sigma_min))
                end
                push!(trace, t)
            end
        end
    end
    if isempty(row["error"])
        @assert row["raw_attempts"] == 0 "Deterministic comparison consumed random proposals"
        @assert row["committed_single_batches"] + row["committed_multi_batches"] == row["accepted_batches"]
        @assert row["largest_committed_batch"] <= method.k
        for iteration in seen_iterations
            hs = filter(h -> get(h, :kind, nothing) == :batch && h.iteration == iteration, histories)
            @assert sum(o.nonlinear_attempts for h in hs for o in h.outcomes; init=0) <= cfg.nonlinear
        end
    end
end

det_groupkey(r) = (r["case"], r["scenario"], r["sample"])
function deterministic_quality(a, b; tol=1e-7)
    a["converged"] != b["converged"] && return a["converged"] ? :win : :loss
    !a["converged"] && return :tie
    delta = a["merit_vq"] - b["merit_vq"]
    return delta < -tol ? :win : delta > tol ? :loss : :tie
end

function deterministic_report(path, rows, preparation, cfg, methods)
    firsts = filter(r -> r["repetition"] == 1, rows)
    reference = Dict((det_groupkey(r), r["method"]) => r for r in firsts)
    open(path, "w") do io
        println(io, "# Deterministic single versus multiple bus swaps\n")
        println(io, "Generated $(Dates.now()); Julia $(VERSION), $(Sys.KERNEL)/$(Sys.ARCH), $(Threads.nthreads()) Julia thread(s), $(BLAS.get_num_threads()) BLAS thread(s).\n")
        println(io, "Configuration: `$(repr(cfg))`.\n")
        println(io, "Original single swap is `sensitivity_score, obo=true`, with collateral-aware scoring. `single_original` uses the previous converged state; `single_smw` adds the SMW predictor. Matched `strict_k1/k2/k3` and `tradeoff_k1/k2/k3` use the same deterministic batch engine, changing only the maximum recipient count within each policy. k is a maximum: rank/movement rejection, available donors/recipients, and exhausted nonlinear budgets can reduce it. Strict protects previously valid V/Q bounds. Tradeoff allows new V/Q violations only when total V+Q excess decreases; both batch policies guard active generation and branch constraints. Original single swap has different acceptance/active-set handling and retains full Jacobian/state histories, so cross-engine comparisons measure the implementations as a whole.\n")
        println(io, "Each method receives the same frozen operating point. Sample 1 has original loads; later samples use the fixed load-generation seed, a common factor in [0.95,1.10], and per-load factors in [0.98,1.02]. These are load scenarios, not random donor selection. All donor proposals are deterministic; the raw sampling budget is zero. Native keeps case dispatch/bounds. Stress uses an independently audited ACOPF dispatch and PQ voltage bands of witness voltage +/- $(cfg.stress_width) pu, intersected with original bounds, while retaining original PV schedules. The OPF fixes original slack voltage and explicitly enforces every generator's Q limits. A witness establishes engineering feasibility, not reachability with unreleased PV schedules. Preparation failures are retained and skip the entire paired scenario.\n")
        println(io, "All switching calls use max_acpf=$(cfg.max_acpf) and max_nr_iters=$(cfg.max_nr). Legacy max_acpf caps PF calls; batch max_acpf caps outer decisions, and initial PF, reactive refreshes, and up to $(cfg.nonlinear) nonlinear finalist solves per decision add work. This is not an equal total PF-solve budget. k fallback shares its decision's nonlinear budget. Actual PF solves and Jacobian evaluations are reported. Legacy does not expose actual Newton iteration counts. Timing includes solver work but excludes input copying, the independent audit, and OPF preparation. Every method is warmed per case/scenario; measured order rotates; execution is serial. Timing repetitions are not independent load samples.\n")
        println(io, "Independent acceptance audit: successful status, finite positive voltages and AC balance residual <=1e-5 pu; V/Q limits within 1e-6 at every bus and active generator, including slack. Full feasibility additionally checks generator P, both branch-end MVA flows, and branch angle differences. Merit is sum of V and Q bound excess in their per-unit quantities; both components are reported separately. Failed calls remain in timing and convergence denominators, and quality means use only converged points.\n")
        failures = count(r -> !r["converged"], rows)
        exceptions = count(r -> !isempty(r["error"]), rows)
        prep_failures = count(p -> !isempty(p["error"]), preparation)
        points = length(unique(det_groupkey.(firsts)))
        println(io, "Measured calls: **$(length(rows))**; distinct prepared operating points: **$points**; nonconverged calls: **$failures**; caught exceptions: **$exceptions**; preparation failures: **$prep_failures / $(length(preparation))**.\n")
        println(io, "## Final quality and work\n")
        println(io, "Counts and quality use one observation per operating point; runtime uses all repetitions. PF/J columns are means; J means Jacobian evaluations, not factorization or Newton iteration counts.\n")
        println(io, "| Case | Scenario | Method | Points | Conv | V/Q feasible | Full feasible | Mean V excess | Mean Q excess | Median ms | PF solves | J evals | Committed multi batches |")
        println(io, "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name in cfg.cases, scenario in cfg.scenarios, method in methods
            selected = filter(r -> r["case"] == name && r["scenario"] == scenario && r["method"] == method.name, rows)
            isempty(selected) && continue
            fs = filter(r -> r["repetition"] == 1, selected)
            valid = filter(r -> r["converged"], fs)
            @printf(io, "| %s | %s | %s | %d | %d | %d | %d | %.6g | %.6g | %.3f | %.2f | %.2f | %s |\n",
                name, scenario, method.name, length(fs), count(r -> r["converged"], fs),
                count(r -> r["feasible_vq"], fs), count(r -> r["feasible_full"], fs),
                batch_average(valid, "mag_v"), batch_average(valid, "mag_q"),
                1000median(r["wall_time"] for r in selected), batch_present_average(fs, "pf_solves"),
                batch_present_average(fs, "jacobian_evaluations"),
                method.kind == :batch ? @sprintf("%.2f", batch_average(fs, "committed_multi_batches")) : "n/a")
        end
        println(io, "\n## Paired comparisons\n")
        println(io, "W/T/L compares convergence, then final V+Q excess with 1e-7 tolerance, once per operating point. Full feasibility remains separately reported above. Time ratio is the median of per-point median-time ratios; below 1 is faster. PF/J ratios are paired per point. A quality tie plus speedup on an operating point with no accepted multi swap is not evidence for the benefit of a multi swap.\n")
        println(io, "| Policy | Method | Reference | W/T/L | Median time ratio | Median PF ratio | Median J ratio | Points with committed multi swaps |")
        println(io, "|---|---|---|---:|---:|---:|---:|---:|")
        for method in methods
            refs = method.kind == :batch ? ["$(method.policy)_k1", "single_smw"] : ["single_original"]
            for refname in refs
                method.name == refname && continue
                candidates = filter(r -> r["method"] == method.name && haskey(reference, (det_groupkey(r), refname)), firsts)
                isempty(candidates) && continue
                outcomes = [deterministic_quality(r, reference[(det_groupkey(r), refname)]) for r in candidates]
                ratios = Dict(key => Float64[] for key in ("wall_time", "pf_solves", "jacobian_evaluations"))
                for r in candidates
                    key = det_groupkey(r)
                    other = reference[(key, refname)]
                    for metric in keys(ratios)
                        a = median(x[metric] for x in rows if det_groupkey(x) == key && x["method"] == method.name)
                        b = median(x[metric] for x in rows if det_groupkey(x) == key && x["method"] == refname)
                        !ismissing(a) && !ismissing(b) && b > 0 && push!(ratios[metric], a/b)
                    end
                end
                med(key) = isempty(ratios[key]) ? NaN : median(ratios[key])
                @printf(io, "| %s | %s | %s | %d/%d/%d | %.3f | %.3f | %.3f | %d |\n",
                    method.policy, method.name, refname, count(==(:win), outcomes), count(==(:tie), outcomes), count(==(:loss), outcomes),
                    med("wall_time"), med("pf_solves"), med("jacobian_evaluations"),
                    count(r -> get(r, "committed_multi_batches", 0) > 0, candidates))
            end
        end
        println(io, "\nDetailed finalist rejections and chosen transitions are in trace.csv (repetition 1). Committed batch counts describe the explored trajectory; returned_pairs counts the saved best returned state. Cap indicators mean the final allowed iteration was reached, not proof that another iteration would improve the result. runs.csv retains timing components, nonlinear rejections, fallback counts, maximum actual batch sizes, new V/Q violations and exact input/output fingerprints. No pooling of timing repetitions as independent quality evidence is used.\n")
        println(io, "## Repetition and budget checks\n")
        inconsistent = 0; hash_changes = 0
        for r in firsts
            peers = filter(x -> det_groupkey(x) == det_groupkey(r) && x["method"] == r["method"], rows)
            inconsistent += any(x -> deterministic_quality(x, r) != :tie || x["feasible_full"] != r["feasible_full"] || x["feasible_vq"] != r["feasible_vq"], peers)
            hash_changes += any(x -> x["returned_state_sha256"] != r["returned_state_sha256"], peers)
        end
        println(io, "Operating-point/method groups with changed repeated quality: $inconsistent; changed exact returned-state hash: $hash_changes. Every successful batch call asserts zero sampled proposals, committed batch counts matching solver accounting, actual k <= configured k, and nonlinear budget conservation across k fallback.\n")
        println(io, "Source hashes, resolved configuration, and case/input hashes accompany these outputs. This is an exploratory finite benchmark of the current implementations; aggregate speed ratios can mix early rejection, no-swap controls, and successful correction, so inspect the paired case results before interpreting them.")
    end
end

function deterministic_main()
    cfg = deterministic_config(); methods = deterministic_methods(cfg)
    mkpath(cfg.output)
    PowerModels.logger_config!("error"); PowerModels.silence(); BLAS.set_num_threads(1)
    open(joinpath(cfg.output, "source_sha256.txt"), "w") do io
        for path in ("run_scripts/compare_deterministic_swaps.jl", "run_scripts/analyze_deterministic_swaps.py", "run_scripts/compare_smw_batches.jl",
                     "src/prob/pf.jl", "src/prob/pf_smw.jl", "src/prob/pf_smw_batch.jl", "src/prob/pf_smw_batch_core.jl", "Project.toml", "Manifest.toml")
            full = joinpath(BATCH_REPO, path)
            isfile(full) && println(io, bytes2hex(sha256(read(full))), "  ", path)
        end
    end
    write(joinpath(cfg.output, "configuration.txt"), repr(cfg) * "\n" * string(BLAS.get_config()) * "\n")
    rows = Dict{String,Any}[]; preparation = Dict{String,Any}[]; trace = Dict{String,Any}[]
    checkpoint() = begin
        batch_write_csv(joinpath(cfg.output, "runs.csv"), rows)
        batch_write_csv(joinpath(cfg.output, "preparation.csv"), preparation)
        batch_write_csv(joinpath(cfg.output, "trace.csv"), trace)
        deterministic_report(joinpath(cfg.output, "summary.md"), rows, preparation, cfg, methods)
    end
    println("Deterministic comparison: $(cfg.output); $(length(methods)) methods")
    for name in cfg.cases
        path = batch_case_path(name)
        if path === nothing
            push!(preparation, Dict("case"=>name, "error"=>"Case file unavailable")); checkpoint(); continue
        end
        base = PowerModels.parse_file(path); checksum = bytes2hex(sha256(read(path)))
        warmed = Set{String}()
        for sample in 1:cfg.samples
            native, scale = batch_operating_point(base, name, sample, cfg)
            for scenario in cfg.scenarios
                prep = Dict{String,Any}("case"=>name, "scenario"=>scenario, "sample"=>sample,
                    "case_sha256"=>checksum, "operating_seed"=>cfg.operating_seed, "common_load_scale"=>scale, "error"=>"")
                data = native
                if scenario == "stress"
                    try
                        data, info = batch_stressed_point(native, cfg)
                        merge!(prep, Dict(string(k)=>v for (k,v) in pairs(info)))
                    catch e
                        e isa InterruptException && rethrow()
                        prep["error"] = sprint(showerror, e)
                        push!(preparation, prep); checkpoint()
                        println("[$name/$scenario/$sample] preparation failed: $(prep["error"])")
                        continue
                    end
                end
                input_hash = deterministic_fingerprint(data)
                prep["input_sha256"] = input_hash
                refmethod = (name="reference", kind=:plain, kwargs=(enforce_q_lims=false,))
                refrow, baseline = batch_call(refmethod, data, cfg.operating_seed, cfg)
                for key in ("converged", "feasible_vq", "feasible_full", "mag_v", "mag_q", "residual", "error")
                    prep["baseline_"*key] = refrow[key]
                end
                push!(preparation, prep)
                if !(scenario in warmed)
                    println("[$name/$scenario] warming $(length(methods)) methods")
                    for method in methods
                        mc = merge(cfg, (k=method.k, no_new=method.policy == "strict"))
                        row, _ = batch_call(method, data, cfg.operating_seed, mc)
                        isempty(row["error"]) || println("Warmup $(method.name): $(row["error"])")
                    end
                    push!(warmed, scenario)
                end
                for rep in 1:cfg.reps
                    for method in circshift(methods, mod(sample+rep-2, length(methods)))
                        mc = merge(cfg, (k=method.k, no_new=method.policy == "strict"))
                        row, result = batch_call(method, data, cfg.operating_seed, mc)
                        merge!(row, Dict("case"=>name, "scenario"=>scenario, "sample"=>sample, "repetition"=>rep,
                            "method"=>method.name, "policy"=>method.policy, "batch_size"=>method.k,
                            "max_acpf"=>cfg.max_acpf, "max_nr_iters"=>cfg.max_nr, "nonlinear_budget"=>cfg.nonlinear,
                            "raw_budget"=>0, "operating_seed"=>cfg.operating_seed,
                            "case_sha256"=>checksum, "input_sha256"=>input_hash))
                        batch_state_comparison!(row, result, baseline, data)
                        deterministic_diagnostics!(row, result, method, cfg, trace)
                        push!(rows, row)
                        @printf("[%s/%s/%d rep=%d] %-16s conv=%s full=%s V=%.5g Q=%.5g %.3fs PF=%s\n",
                            name, scenario, sample, rep, method.name, row["converged"], row["feasible_full"],
                            row["mag_v"], row["mag_q"], row["wall_time"], row["pf_solves"])
                    end
                    # This also checks that no solver accidentally modified shared input.
                    @assert deterministic_fingerprint(data) == input_hash
                    checkpoint()
                end
            end
        end
    end
    checkpoint()
    println("Completed $(length(rows)) measured calls: $(joinpath(cfg.output, "summary.md"))")
    return rows, preparation, trace
end

if abspath(PROGRAM_FILE) == @__FILE__
    deterministic_main()
end
