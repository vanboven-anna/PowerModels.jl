"""Sparse polar AC power flow and exact fixed-state control derivatives for the sharing experiment."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import bmat, csc_matrix, coo_matrix, diags
from scipy.sparse.linalg import splu


def excess(value, lower, upper):
    return np.maximum(0, np.maximum(lower - value, value - upper))


@dataclass
class Controls:
    fixed: np.ndarray          # True fixes net generator Q, False fixes a voltage.
    q: np.ndarray
    voltage: np.ndarray
    target: np.ndarray        # Voltage-controlled row i reads |V| at target[i].

    def copy(self):
        return Controls(*(a.copy() for a in (self.fixed, self.q, self.voltage, self.target)))


class Network:
    def __init__(self, directory):
        data = json.loads((Path(directory) / "grid.json").read_text())
        bus, gen, load = (data[k] for k in ("bus", "gen", "load"))
        self.ids = np.array(bus["bus_i"])
        self.n = len(self.ids)
        self.index = {v: i for i, v in enumerate(self.ids)}
        self.gbus = np.array([self.index[i] for i in gen["gen_bus"]])
        self.lbus = np.array([self.index[i] for i in load["load_bus"]])
        self.gids, self.lids = gen["index"], load["index"]
        self.qmin, self.qmax = (self.aggregate(self.gbus, gen[k]) for k in ("qmin", "qmax"))
        self.has_gen = np.bincount(self.gbus, minlength=self.n) > 0
        self.kind = np.asarray(bus["bus_type"])
        self.slack, = np.flatnonzero(self.kind == 3)
        self.ns = np.flatnonzero(self.kind != 3)
        self.pos = np.full(self.n, -1, dtype=int)
        self.pos[self.ns] = np.arange(len(self.ns))
        self.vm0, self.va0 = np.array(bus["vm"]), np.array(bus["va"])
        self.unit_ids = np.arange(self.n)
        i, j, yr, yi = data["y"]
        self.y = coo_matrix((np.array(yr) + 1j*np.array(yi), (i, j)), shape=(self.n, self.n)).tocsc()
        self.gen_vg = np.array(gen["vg"])
        self.base = data["baseMVA"]
        self.directory = Path(directory)
        self.gen_limits = {k:np.asarray(gen[k]) for k in ("qmin","qmax","pmin","pmax")}

    def aggregate(self, indices, vals):
        return np.bincount(indices, weights=vals, minlength=self.n)

    def set_point(self, data):
        self.rate_override = data.get("rate_override")
        self.unit_pg, self.unit_qg = np.asarray(data["pg"]), np.asarray(data["qg"])
        self.pd = self.aggregate(self.lbus, data["pd"])
        self.qd = self.aggregate(self.lbus, data["qd"])
        self.pg = self.aggregate(self.gbus, data["pg"])
        self.q0 = self.aggregate(self.gbus, data["qg"])
        self.vmin, self.vmax = np.array(data["vmin"]), np.array(data["vmax"])

    def controls(self):
        return Controls(self.kind == 1, self.q0.copy(), self.vm0.copy(), self.unit_ids.copy())

    def initial(self):
        return self.vm0 * np.exp(1j*self.va0)

    def outputs(self, v):
        injection = v * (self.y @ v).conj()
        return np.abs(v), injection.real + self.pd, injection.imag + self.qd

    def residual(self, v, ctl):
        vm, pg, qg = self.outputs(v)
        aux = np.where(ctl.fixed, qg - ctl.q, vm[ctl.target] - ctl.voltage)
        return np.r_[pg[self.ns] - self.pg[self.ns], aux[self.ns]]

    def jacobian(self, v, ctl):
        current = self.y @ v
        unit = v / abs(v)
        scaled = diags(v)
        da = 1j * scaled @ (diags(current) - self.y @ scaled).conj()
        dm = scaled @ (self.y @ diags(unit)).conj() + diags(current.conj() * unit)
        ns = self.ns
        qa = da.imag.tocsc()[:, ns]
        qm = dm.imag.tocsc()[:, ns]
        fixed = ctl.fixed[ns].astype(float)
        direct = np.flatnonzero(~ctl.fixed[ns])
        voltage_rows = csc_matrix((np.ones(len(direct)), (direct, self.pos[ctl.target[ns[direct]]])), shape=(len(ns), len(ns)))
        jac = bmat([[da.real.tocsr()[ns][:,ns], dm.real.tocsr()[ns][:,ns]],
                    [diags(fixed) @ qa.tocsr()[ns], diags(fixed) @ qm.tocsr()[ns] + voltage_rows]], format="csc")
        return jac, qa, qm

    def linearize(self, v, ctl):
        jac, qa, qm = self.jacobian(v, ctl)
        return splu(jac), qa, qm

    def solve(self, ctl, start, nr_cap=None, *, tol=1e-8):
        nr_cap = getattr(self,"nr_cap",40) if nr_cap is None else nr_cap
        v = start.copy()
        for iteration in range(nr_cap + 1):
            residual = self.residual(v, ctl)
            norm = np.linalg.norm(residual, np.inf)
            if norm < tol:
                return v, iteration
            if iteration == nr_cap or not np.isfinite(norm):
                break
            try:
                factor, _, _ = self.linearize(v, ctl)
                dx = factor.solve(-residual)
            except RuntimeError:
                break
            dv, dt = dx[len(self.ns):], dx[:len(self.ns)]
            # The slack phasor and scheduled injections stay fixed throughout line search.
            for scale in (1., .5, .25, .125, .0625, .03125, .015625):
                vm = abs(v)
                vm[self.ns] += scale * dv
                if vm.min() <= .08:
                    continue
                angle = np.angle(v)
                angle[self.ns] += scale * dt
                candidate = vm * np.exp(1j * angle)
                if np.linalg.norm(self.residual(candidate, ctl), np.inf) < norm:
                    v = candidate
                    break
            else:
                break
        return None, iteration

    def metrics(self, v, ctl):
        vm, pg, qg = self.outputs(v)
        ve = excess(vm, self.vmin, self.vmax)
        qe = excess(qg, self.qmin, self.qmax) * self.has_gen
        # A bus total within its capability can be split feasibly across its machines.
        # Outside the aggregate interval the unavoidable sum of individual excess is qe.
        mismatch_q = np.where(self.has_gen, 0., qg)
        mismatch_q[ctl.fixed] = qg[ctl.fixed] - ctl.q[ctl.fixed]
        p_res = np.max(np.abs(pg[self.ns] - self.pg[self.ns]))
        res = max(p_res, np.max(np.abs(mismatch_q)), np.max(np.abs(self.residual(v, ctl))))
        return dict(v=float(ve[ve>1e-6].sum()), q=float(qe[qe>1e-6].sum()),
                    max_v=float(ve.max()), max_q=float(qe.max()), slack_q=float(qe[self.slack]), residual=float(res))

    def eligible(self, ctl):
        return np.flatnonzero((self.kind == 2) & self.has_gen & ~ctl.fixed & (ctl.target == self.unit_ids))

    def engineering(self, v, ctl):
        """Independent branch-end calculation, reconstructing individual generator dispatch."""
        if not hasattr(self, "edges"):
            edge_dir = Path(os.environ["SHARE_EDGE_CACHE"])/self.directory.name if "SHARE_EDGE_CACHE" in os.environ else self.directory
            obj=json.loads((edge_dir/"branches.json").read_bytes())
            shunts=obj.pop("shunt")
            self.edges={k:np.asarray(a) for k,a in obj.items()}
            self.edges["f"]=np.array([self.index[b] for b in self.edges["f_bus"]])
            self.edges["t"]=np.array([self.index[b] for b in self.edges["t_bus"]])
            sh_bus=np.array([self.index[b] for b in shunts["shunt_bus"]],dtype=int)
            self.shunts=self.aggregate(sh_bus,shunts["gs"])-1j*self.aggregate(sh_bus,shunts["bs"])
        e=self.edges
        f,t=e["f"],e["t"]
        tap=e["tap"]*np.exp(1j*e["shift"])
        vf,vt=v[f]/tap,v[t]
        series=(vf-vt)/(e["br_r"]+1j*e["br_x"])
        sf=vf*np.conj(series+(e["g_fr"]+1j*e["b_fr"])*vf)
        st=vt*np.conj(-series+(e["g_to"]+1j*e["b_to"])*vt)
        required=(self.pd+1j*self.qd)+self.shunts*abs(v)**2
        np.add.at(required,f,sf);np.add.at(required,t,st)
        _,pg,qg=self.outputs(v)
        def distribute(total, lower, upper):
            lo,hi=self.gen_limits[lower],self.gen_limits[upper]
            width=hi-lo; capacity=self.aggregate(self.gbus,width)
            frac=np.divide(total-self.aggregate(self.gbus,lo),capacity,out=np.zeros_like(total),where=capacity>0)
            dispatch=lo+width*np.clip(frac[self.gbus],0,1)
            unique,first=np.unique(self.gbus,return_index=True)
            dispatch[first]+=(total-self.aggregate(self.gbus,dispatch))[unique]
            return dispatch
        p=self.unit_pg.copy()
        slack=self.gbus==self.slack
        p[slack]=distribute(pg,"pmin","pmax")[slack]
        q=distribute(qg,"qmin","qmax")
        fixed_native=(self.kind[self.gbus]==1) & ctl.fixed[self.gbus]
        q[fixed_native]=self.unit_qg[fixed_native]
        mismatch=self.aggregate(self.gbus,p)+1j*self.aggregate(self.gbus,q)-required
        rate=e["rate_a"]
        if self.rate_override is not None:
            rates=np.asarray(self.rate_override)
            if "index" in e:
                ids=e["index"]-1
                rate=rate.copy()
                use=ids<len(rates)
                rate[use]=rates[ids[use]]
            else:
                assert len(rates)==len(rate)
                rate=rates
        thermal=np.maximum(abs(sf),abs(st))-rate
        # Recover continuous bus phases relative to the input on the same branch used by PF.
        angles=np.angle(v[f])-np.angle(v[t])
        ang=excess(angles,e["angmin"],e["angmax"])
        v_excess=excess(abs(v),self.vmin,self.vmax)
        q_excess=excess(q,self.gen_limits["qmin"],self.gen_limits["qmax"])
        p_excess=excess(p,self.gen_limits["pmin"],self.gen_limits["pmax"])
        total=lambda a: float(np.sum(a[a>1e-6]))
        return dict(branch_residual=float(max(abs(mismatch.real).max(),abs(mismatch.imag).max())),
                    audit_v=total(v_excess),audit_q=total(q_excess),audit_p=total(p_excess),
                    audit_flow=total(thermal[rate>0]),audit_angle=total(ang))

    def responses(self, v, ctl, target, limit=6):
        """Screen by a voltage adjoint, then compute voltage and Q response to candidate schedules.
        Conversion to independent generator Q commands occurs in the selected small group block.
        """
        factor, qa, qm = self.linearize(v, ctl)
        n = len(self.ns)
        rhs = np.zeros(2*n)
        rhs[n+self.pos[target]] = 1
        adj = factor.solve(rhs, trans="T")
        eligible = self.eligible(ctl)
        influence = np.abs(adj[n+self.pos[eligible]])
        order = np.lexsort((eligible, -influence))
        donors = eligible[order[influence[order] > 1e-10][:limit]]
        rhs = np.zeros((2*n, len(donors)))
        rhs[n+self.pos[donors], np.arange(len(donors))] = 1
        if not len(donors):
            return donors, np.empty((self.n, 0)), np.empty((self.n, 0))
        state = factor.solve(rhs)
        vm = np.zeros((self.n, len(donors)))
        vm[self.ns] = state[n:]
        return donors, vm, qa @ state[:n] + qm @ state[n:]
