# Export physical PowerModels inputs for a sparse, independently audited experiment.
# Run from the repository with julia --project=. --compiled-modules=existing.
include(joinpath(@__DIR__, "compare_deterministic_swaps.jl"))
using SparseArrays, JSON

const SHARE_CASES = split(get(ENV, "SHARE_CASES", "case14,case30,case39,case57,case118,case300,case1354_pegase,case2869_pegase,case7336,case9241_pegase,case_ACTIVSg2000,case240"), ',')
const SHARE_CACHE = get(ENV, "SHARE_CACHE", joinpath(tempdir(), "powermodels-sharing-inputs-v1"))
const PRIOR = Set(["case14","case30","case39","case57","case118","case300","case1354_pegase"])
const SHARE_CFG = (operating_seed=20260904, stress_width=0.01)
sorted_items(d) = sort(collect(values(d)); by=x->x["index"])
function save_json(path, obj)
    open(path * ".partial", "w") do io
        JSON.print(io,obj)
    end
    mv(path * ".partial",path; force=true)
end
function export_inputs(name)
    path = batch_case_path(name)
    data = PowerModels.parse_file(path)
    dir = mkpath(joinpath(SHARE_CACHE,name))
    am = PowerModels.calc_admittance_matrix(data)
    i,j,y = findnz(am.matrix)
    buses = [data["bus"][string(id)] for id in am.idx_to_bus]
    gens = filter(g->g["gen_status"] != 0, sorted_items(data["gen"]))
    loads = filter(l->l["status"] != 0, sorted_items(data["load"]))
    function cols(rows,keys)
        Dict(key=>[x[key] for x in rows] for key in keys)
    end
    grid = Dict("bus"=>cols(buses,["bus_i","bus_type","vm","va","vmin","vmax"]),
        "gen"=>cols(gens,["index","gen_bus","qmin","qmax","pmin","pmax","vg"]),
        "load"=>cols(loads,["index","load_bus"]), "baseMVA"=>data["baseMVA"],
        "y"=>[i.-1,j.-1,real.(y),imag.(y)], "case_hash"=>bytes2hex(sha256(read(path))))
    save_json(joinpath(dir,"grid.json"),grid)
    branches=filter(br->br["br_status"]!=0,sorted_items(data["branch"]))
    edges=Dict{String,Any}(cols(branches,["index","f_bus","t_bus","br_r","br_x","g_fr","b_fr","g_to","b_to","tap","shift","angmin","angmax"]))
    edges["rate_a"]=[get(br,"rate_a",0.) for br in branches]
    edges["shunt"]=cols(filter(s->s["status"]!=0,sorted_items(data["shunt"])),["shunt_bus","gs","bs"])
    save_json(joinpath(dir,"branches.json"),edges)
    get(ENV,"SHARE_GRID_ONLY","false")=="true" && return
    function point(d,scenario,sample,hash="")
        b = [d["bus"][string(id)] for id in am.idx_to_bus]
        l = [d["load"][string(v["index"])] for v in loads]
        g = [d["gen"][string(v["index"])] for v in gens]
        entry=merge(cols(b,["vmin","vmax"]),cols(l,["pd","qd"]),cols(g,["pg","qg"]),Dict("hash"=>hash))
        save_json(joinpath(dir,"$(scenario)_$(sample).json"),entry)
    end
    # Avoid copying the legacy O(number of buses * number of generators) eligibility
    # table on new grids. batch_operating_point is used exactly on prior grids.
    first_sample = parse(Int,get(ENV,"SHARE_FIRST_SAMPLE","1"))
    last_sample = parse(Int,get(ENV,"SHARE_LAST_SAMPLE","3"))
    for sample in first_sample:last_sample
        if name in PRIOR
            d,_ = batch_operating_point(data,name,sample,SHARE_CFG)
            point(d,"native",sample,deterministic_fingerprint(d))
            try
                st,_=batch_stressed_point(d,SHARE_CFG)
                point(st,"stress",sample,deterministic_fingerprint(st))
            catch err
                println("witness failed $name/$sample: ",sprint(showerror,err))
            end
        else
            d=deepcopy(data)
            rng=MersenneTwister(SHARE_CFG.operating_seed+1009*sum(codeunits(name))+sample)
            scale= sample==1 ? 1.0 : 0.95+0.15*rand(rng)
            for l in sorted_items(d["load"])
                f=sample==1 ? 1.0 : scale*(0.98+0.04*rand(rng))
                l["pd"]*=f; l["qd"]*=f
            end
            if get(ENV,"SHARE_WITNESS_ONLY","false")=="true"
                try
                    st,info=batch_stressed_point(d,SHARE_CFG)
                    point(st,"witness",sample)
                    save_json(joinpath(dir,"certificate.json"),Dict("sample"=>sample,"residual"=>info.witness_residual,"full_feasibility"=>info.witness_feasible))
                    println("witness $name/$sample residual ",info.witness_residual)
                catch err
                    println("witness failed $name/$sample: ",sprint(showerror,err))
                end
                flush(stdout)
                continue
            end
            sample==1 && point(d,"native",sample)
            dc=PowerModels.solve_dc_opf(d,JuMP.optimizer_with_attributes(Ipopt.Optimizer,"print_level"=>0,"sb"=>"yes"))
            if dc["termination_status"] in (JuMP.LOCALLY_SOLVED,JuMP.OPTIMAL,JuMP.ALMOST_LOCALLY_SOLVED)
                for (id,g) in dc["solution"]["gen"]
                    d["gen"][id]["pg"]=g["pg"]
                end
                point(d,"dc",sample)
            else
                println("DC OPF failed $name/$sample: ",dc["termination_status"])
            end
        end
    end
    println("exported $name");flush(stdout)
end
if abspath(PROGRAM_FILE)==@__FILE__
    BLAS.set_num_threads(1)
    PowerModels.silence()
    for name in SHARE_CASES
        export_inputs(name)
        GC.gc()
    end
end
