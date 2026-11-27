"""Independent numerical checks of the Q sensitivities and post-control PV replay."""
import csv
import tempfile
from pathlib import Path
import numpy as np
from compare_reactive_sharing import OUT, inputs, network


def check(name):
    directory=Path(tempfile.gettempdir())/"powermodels-sharing-inputs-v1"/name
    grid=network(directory); grid.set_point(inputs(directory,"native",1,grid))
    ctl=grid.controls(); v,_=grid.solve(ctl,grid.initial(),tol=1e-10)
    if v is None:
        return (name,"base_failed","","","","","")
    vm,_,q=grid.outputs(v)
    pq=np.flatnonzero(grid.kind==1)
    for target in pq[np.argsort(-abs(vm[pq]-1))][:20]:
        donors,dv,dr=grid.responses(v,ctl,target,limit=4)
        if len(donors)<2: continue
        group=donors[:2]; block=dr[np.ix_(group,[0,1])]
        if np.linalg.cond(block)>1e6: continue
        h=dv[:,:2] @ np.linalg.inv(block)
        errors=[]
        for step in (1e-3,1e-4):
            err=0.
            for i in range(2):
                states=[]
                for sign in (-1.,1.):
                    c=ctl.copy();c.fixed[group]=True;c.q[group]=q[group]
                    c.q[group[i]]+=sign*step
                    u,_=grid.solve(c,v,tol=1e-10); assert u is not None
                    states.append(abs(u))
                fd=(states[1]-states[0])/(2*step)
                err=max(err,np.linalg.norm(fd-h[:,i],np.inf)/max(1e-4,np.linalg.norm(h[:,i],np.inf)))
            errors.append(err)
        c=ctl.copy();c.fixed[group]=True;c.q[group]=q[group]+np.array([.002,.006])
        u,_=grid.solve(c,v); assert u is not None
        actual=grid.outputs(u)[2][group]-q[group]
        c.fixed[group]=False;c.voltage[group]=abs(u[group])
        replay=np.linalg.norm(grid.residual(u,c),np.inf)
        assert err<.005 and np.max(abs(actual-[.002,.006]))<1e-7 and replay<1e-7, (name,target,group,err,actual,replay)
        return name,"pass",grid.ids[target],str(list(grid.ids[group])),*errors,replay
    raise ValueError(f"No regular two-generator check for {name}")


if __name__=="__main__":
    with (OUT/"derivative_checks.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["case","status","target","donors","relative_error_step_1e-3","relative_error_step_1e-4","pv_replay_residual"])
        for case in ("case14","case57","case118","case300","case1354_pegase","case2869_pegase","case7336","case9241_pegase"):
            w.writerow(check(case));f.flush()
