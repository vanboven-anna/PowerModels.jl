# Rerun the branch controls on the fresh large-grid inputs produced by prepare_reactive_sharing.jl.
include(joinpath(@__DIR__, "prepare_reactive_sharing.jl"))
function control_run(name)
    base=PowerModels.parse_file(batch_case_path(name))
    casesdir=joinpath(SHARE_CACHE,name)
    out=mkpath(joinpath(BATCH_REPO,"research","reactive_sharing","branch_controls"))
    cfg=merge(batch_config(),(max_acpf=length(base["bus"])>1000 ? 20 : 30,max_nr=40,k=1,nonlinear=6,no_new=false,))
    donors=sort!(unique(g["gen_bus"] for g in values(base["gen"]) if g["gen_status"]!=0))
    for path in sort(readdir(casesdir;join=true))
        occursin(r"^(native|stress|witness|dc)_\d+\.json$",basename(path)) || continue
        scenario,sample=split(splitext(basename(path))[1],"_")
        parse(Int,sample)<=parse(Int,get(ENV,"SHARE_CONTROL_LAST","10")) || continue
        scenario in split(get(ENV,"SHARE_CONTROL_SCENARIOS","native,dc,stress,witness"),",") || continue
        d=deepcopy(base)
        p=JSON.parsefile(path)
        for (i,l) in enumerate(filter(l->l["status"]!=0, sorted_items(d["load"])))
            l["pd"]=p["pd"][i];l["qd"]=p["qd"][i]
        end
        for (i,g) in enumerate(filter(g->g["gen_status"]!=0, sorted_items(d["gen"])))
            g["pg"]=p["pg"][i];g["qg"]=p["qg"][i]
        end
        for (i,b) in enumerate(filter(b->b["bus_type"]!=4,sorted_items(d["bus"])))
            b["vmin"]=p["vmin"][i];b["vmax"]=p["vmax"][i]
        end
        d["pv_pairs"]=Dict(b["bus_i"]=>donors for b in values(d["bus"]))
        for label in split(get(ENV,"SHARE_CONTROL_METHODS","local,collateral_smw"),",")
            if label=="alternating_k1" && parse(Int,sample)>parse(Int,get(ENV,"SHARE_ALTERNATING_LAST","10"))
                continue
            end
            outfile=joinpath(out,"$(name)_$(scenario)_$(sample)_$(label).csv")
            isfile(outfile) && continue
            method=if label=="alternating_k1"
                (kind=:batch,kwargs=(grainger=true,swap_technique="batch_alternating",batch_subset_budget=512,score_collateral_aware=true))
            elseif label in ("local","collateral_smw")
                (kind=:sequential,kwargs=(grainger=true,swap_technique="sensitivity_score",score_collateral_aware=label!="local",use_smw_warmstart=label=="collateral_smw"))
            else
                error("Unknown branch control $label")
            end
            println("starting $name/$scenario/$sample $label");flush(stdout)
            row,result=batch_call(method,d,SHARE_CFG.operating_seed,cfg)
            row["case"]=name;row["scenario"]=scenario;row["sample"]=sample;row["method"]=label
            row["max_pf"]=cfg.max_acpf;row["input_file_sha256"]=bytes2hex(sha256(read(path)))
            batch_write_csv(outfile*".partial",[row]);mv(outfile*".partial",outfile;force=true)
            println("finished ", row["converged"]," ",row["mag_v"]," ",row["mag_q"]);flush(stdout)
            result=nothing;GC.gc()
        end
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    BLAS.set_num_threads(1);PowerModels.silence()
    foreach(control_run,SHARE_CASES)
end
