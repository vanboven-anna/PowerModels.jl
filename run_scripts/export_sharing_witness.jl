# Save the voltage phasors of the independently audited witness for case9241.
# Reuse the witness constraints from compare_smw_batches.jl and cross-check its
# dispatch against the already exported tightened operating point.
include(joinpath(@__DIR__, "prepare_reactive_sharing.jl"))
function export_witness_phasors(name)
    d=PowerModels.parse_file(batch_case_path(name))
    function build(pm)
        PowerModels.build_opf(pm)
        for (i,g) in PowerModels.ref(pm,:gen)
            q=PowerModels.var(pm,:qg,i)
            JuMP.set_lower_bound(q,g["qmin"]); JuMP.set_upper_bound(q,g["qmax"])
        end
        for (i,b) in PowerModels.ref(pm,:bus)
            b["bus_type"]==3 || continue
            vref=d["bus"][string(i)]["vm"]
            JuMP.@constraint(pm.model,PowerModels.var(pm,:vm,i)==vref)
        end
    end
    optimizer=JuMP.optimizer_with_attributes(Ipopt.Optimizer,"print_level"=>0,"sb"=>"yes","tol"=>1e-8,"max_iter"=>1000)
    r=PowerModels.solve_model(d,PowerModels.ACPPowerModel,optimizer,build)
    p=JSON.parsefile(joinpath(SHARE_CACHE,name,"witness_1.json"))
    buses=filter(b->b["bus_type"]!=4,sorted_items(d["bus"]))
    gens=filter(g->g["gen_status"]!=0,sorted_items(d["gen"]))
    @assert maximum(abs(p["pg"][i]-r["solution"]["gen"][string(g["index"])]["pg"]) for (i,g) in enumerate(gens))<1e-5
    for (i,b) in enumerate(buses)
        b["vmin"]=p["vmin"][i]; b["vmax"]=p["vmax"][i]
    end
    @assert batch_metrics(d,r).feasible_full
    sol=[r["solution"]["bus"][string(b["bus_i"])] for b in buses]
    save_json(joinpath(SHARE_CACHE,name,"phasors.json"),Dict(k=>[b[k] for b in sol] for k in ("vm","va")))
end
BLAS.set_num_threads(1);PowerModels.silence();export_witness_phasors("case9241_pegase")
