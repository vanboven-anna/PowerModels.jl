"""Matched control policies. All proposals are verified with a nonlinear AC solve."""
from itertools import combinations
import numpy as np
from scipy.optimize import minimize_scalar
from sharing_ac import excess
from sharing_global import apply_joint_move, joint_move

METHODS = ("single_q", "equal_q", "adaptive_q", "greedy_sm2")
TOL = 1e-6


def merit(metrics):
    return metrics["v"] + metrics["q"]


def target_order(grid, v, ctl):
    vm = np.abs(v)
    delta = np.clip(vm, grid.vmin, grid.vmax) - vm
    delta[grid.slack] = 0
    # Skip targets already assigned to an exact remote voltage equation.
    occupied = np.flatnonzero((~ctl.fixed) & (ctl.target != grid.unit_ids))
    delta[ctl.target[occupied]] = 0
    order = np.argsort(-np.abs(delta), kind="stable")
    return order[np.abs(delta[order]) > TOL], delta


def sharing_options(grid, v, ctl, target, method):
    donors, t, r = grid.responses(v, ctl, target)
    vm, _, q = grid.outputs(v)
    qbus = np.flatnonzero(grid.has_gen)
    qb = q[qbus]
    qlo = np.minimum(qb, grid.qmin[qbus])
    qhi = np.maximum(qb, grid.qmax[qbus])
    gap = np.clip(vm[target], grid.vmin[target], grid.vmax[target]) - vm[target]
    initial = merit(grid.metrics(v, ctl))

    def candidate(indices, optimize=False):
        group = donors[indices]
        block = r[np.ix_(group, indices)]
        if np.linalg.cond(block) > 1e9:
            return None
        inv = np.linalg.inv(block)
        dv = t[:, indices] @ inv
        dq = r[np.ix_(qbus, indices)] @ inv

        def direction(alpha):
            weights = np.array([alpha, 1-alpha]) if len(group)==2 else np.ones(1)
            vm_response, q_response = dv @ weights, dq @ weights
            if abs(vm_response[target]) < 1e-10:
                return initial, np.zeros(len(group))
            total = gap / vm_response[target]
            sign = np.sign(total)
            dq_signed = sign*q_response
            margin = np.where(dq_signed > 0, qhi-qb, qb-qlo)
            nonzero = np.abs(dq_signed) > 1e-8
            q_cap = np.min((margin[nonzero] + 1e-9) / np.abs(dq_signed[nonzero]), initial=np.inf)
            step = sign * min(abs(total), q_cap, .04 / max(np.max(np.abs(vm_response)), 1e-10))
            pred_v = excess(vm + step*vm_response, grid.vmin, grid.vmax)
            pred_q = excess(qb + step*q_response, grid.qmin[qbus], grid.qmax[qbus])
            return pred_v.sum() + pred_q.sum(), step * weights

        alphas = [.5]
        if optimize:
            # Search interior shares and refine the most promising bracket. Single donor
            # comparisons are separate policies with the other generator remaining PV.
            alphas = list(np.linspace(.025, .975, 7))
            values = [direction(a)[0] for a in alphas]
            k = int(np.argmin(values))
            lo, hi = alphas[max(0,k-1)], alphas[min(len(alphas)-1,k+1)]
            sol = minimize_scalar(lambda a: direction(a)[0], bounds=(lo,hi), method="bounded",
                                  options={"xatol": .002, "maxiter": 14})
            alphas.append(sol.x)
        score, movement, share = min(((s, m, a) for a in alphas for s, m in [direction(a)]),
                                     key=lambda item: (item[0], abs(item[2]-.5)))
        if score >= initial - 1e-8 or np.max(abs(movement)) < 1e-8:
            return None
        return score, group, movement, share

    singles = [cand for k in range(len(donors)) if (cand := candidate([k])) is not None]
    singles.sort(key=lambda c: c[0])
    if method == "single_q" or len(donors) < 2:
        return singles
    # Select the same pair for equal and adaptive sharing at a common state. Try adding
    # a second generator to the best singleton, or all shortlisted pairs if none can move.
    if singles:
        anchor = np.where(donors == singles[0][1][0])[0][0]
        pairs = [[min(anchor,j), max(anchor,j)] for j in range(len(donors)) if j != anchor]
    else:
        pairs = list(combinations(range(len(donors)), 2))
    options = [(p, c) for p in pairs if (c := candidate(list(p), optimize=True)) is not None]
    options.sort(key=lambda item:item[1][0])
    # A pair-only proposal is tried before fallback so its incremental value is observable.
    ranked = [candidate(list(p)) if method=="equal_q" else c for p,c in options[:2]]
    ranked = [c for c in ranked if c is not None]
    if method=="select_q":
        # Recruit the second generator only if its predicted network-wide merit
        # improves on the singleton, preferring one unit for a numerical tie.
        return sorted(singles[:2]+ranked,key=lambda c:c[0]+(1e-7 if len(c[1])==2 else 0))
    return ranked + singles[:2]


def greedy_swaps(grid, v, ctl, max_pairs):
    """Greedy rank-one row replacements on a frozen Jacobian, then nonlinear PF."""
    order, _ = target_order(grid, v, ctl)
    available = list(grid.eligible(ctl))
    if not len(order) or not available:
        return []
    factor, _, _ = grid.linearize(v, ctl)
    n = len(grid.ns)
    size = 2*n
    col = lambda i: n + grid.pos[i]
    vm = abs(v)
    prediction = np.zeros(size)
    updates, pairs = [], []
    remaining = [i for i in order if ctl.fixed[i]]
    while remaining and available and len(pairs) < max_pairs:
        gaps = np.array([np.clip(vm[i]+prediction[col(i)], grid.vmin[i], grid.vmax[i])
                         - vm[i]-prediction[col(i)] for i in remaining])
        j = np.argmax(abs(gaps))
        if abs(gaps[j]) < TOL:
            break
        target = remaining.pop(j)
        rhs = np.zeros(size); rhs[col(target)] = 1
        for old, new, z, den in reversed(updates):
            coeff = np.dot(rhs,z) / den
            rhs[new] -= coeff
            rhs[old] += coeff
        sens = factor.solve(rhs,trans="T")[[col(i) for i in available]]
        k = np.argmax(abs(sens))
        if abs(sens[k]) < 1e-6:
            continue
        donor = available.pop(k)
        rhs.fill(0); rhs[col(donor)] = 1
        z = factor.solve(rhs)
        for old,new,prior,den in updates:
            z -= prior * ((z[new]-z[old])/den)
        den = z[col(target)]
        if abs(den)<1e-6:
            continue
        value = np.clip(vm[target]+prediction[col(target)],grid.vmin[target],grid.vmax[target])
        prediction += z * ((value-vm[target]-prediction[col(target)])/den)
        updates.append((col(donor),col(target),z,den))
        pairs.append((donor,target,value))
    return pairs


def experiment(grid, method, max_pf, baseline, history=None, engineering=False):
    v, base_iters = baseline
    ctl = grid.controls()
    interleaved = method.endswith("_interleaved")
    method = method.removesuffix("_interleaved")
    global_control = method in ("global_q", "global_q_clamped", "global_q_fallback",
                                "global_q_uniform", "global_q_clamped_uniform")
    clamp_before_step = not global_control or method.startswith("global_q_clamped")
    offer_voltage = False
    stats = dict(pf=1, newton=base_iters, rejected=0, q_clamps=0, shared_steps=0, voltage_steps=0,
                 min_share=np.nan, max_share=np.nan, stop="budget")
    if v is None:
        return dict(stats, converged=False, stop="base_failed", v=np.nan,q=np.nan,
                    max_v=np.nan,max_q=np.nan,slack_q=np.nan,residual=np.nan)
    best = grid.metrics(v,ctl)
    best_state=(v,ctl)
    def trial(c, start=None):
        u, it = grid.solve(c, v if start is None else start)
        stats["pf"] += 1; stats["newton"] += it
        return u

    while stats["pf"] < max_pf:
        current = grid.metrics(v,ctl)
        if merit(current) < 1e-6:
            stats["stop"]="feasible"; break
        vm, _, q = grid.outputs(v)
        qerr = excess(q, grid.qmin, grid.qmax)
        violated = np.flatnonzero((grid.kind==2) & ~ctl.fixed & (qerr>TOL))
        advanced = False
        if clamp_before_step and len(violated) and not offer_voltage:
            violated = violated[np.argsort(-qerr[violated],kind="stable")]
            k = len(violated)
            if interleaved:
                # Aim for the aggregate nearest bound. A partial move restores the
                # solved terminal-voltage schedules so the remaining Q error can
                # be reduced again. Reject steps that increase total V/Q excess.
                for fraction in (1., .5, .25, .125):
                    if stats["pf"] >= max_pf: break
                    c=ctl.copy()
                    limits=np.clip(q[violated],grid.qmin[violated],grid.qmax[violated])
                    c.fixed[violated]=True
                    c.q[violated]=q[violated]+fraction*(limits-q[violated])
                    c.target[violated]=violated
                    u=trial(c)
                    if u is not None and merit(grid.metrics(u,c)) < merit(current)-1e-8:
                        if fraction < 1:
                            c.fixed[violated]=False
                            c.voltage[violated]=abs(u[violated])
                        else:
                            stats["q_clamps"]+=len(violated)
                        ctl,v=c,u
                        offer_voltage=bool(len(target_order(grid,v,ctl)[0]))
                        advanced=True
                        break
                    stats["rejected"]+=1
                # If whole-set moves fail, try a smaller selection of generators.
                k = 0 if advanced else k//2
            while k and stats["pf"] < max_pf:
                c=ctl.copy(); active=violated[:k]
                c.fixed[active]=True; c.q[active]=np.clip(q[active],grid.qmin[active],grid.qmax[active])
                c.target[active]=active
                u=trial(c)
                if u is not None:
                    ctl,v=c,u
                    stats["q_clamps"]+=k; advanced=True
                    offer_voltage=interleaved and bool(len(target_order(grid,v,ctl)[0]))
                    break
                stats["rejected"]+=1; k//=2
            if advanced:
                updated=grid.metrics(v,ctl)
                if merit(updated)<merit(best):
                    best,best_state=updated,(v,ctl)
                continue
        if global_control:
            move = joint_move(grid, v, ctl, sensitivity_weights=not method.endswith("_uniform"))
            if move is not None:
                for scale in (1., .5, .25, .125):
                    if stats["pf"] >= max_pf:
                        break
                    c, start = apply_joint_move(grid, v, ctl, move, scale)
                    u = trial(c, start)
                    if u is not None:
                        solved_vm, _, solved_q = grid.outputs(u)
                        q_excess = excess(solved_q, grid.qmin, grid.qmax)[grid.has_gen]
                        updated = grid.metrics(u, c)
                        if np.all(q_excess <= qerr[grid.has_gen] + TOL) and merit(updated) < merit(current) - 1e-8:
                            c.fixed[move.donors] = False
                            c.voltage[move.donors] = solved_vm[move.donors]
                            active = move.donors[np.abs(scale * move.delta_q) > 1e-8]
                            if history is not None:
                                before = excess(vm, grid.vmin, grid.vmax)
                                after = excess(solved_vm, grid.vmin, grid.vmax)
                                history.append(dict(pf=stats["pf"], eligible=len(move.donors),
                                    voltage_violated_before=int(np.sum(before > TOL)),
                                    voltage_violated_after=int(np.sum(after > TOL)),
                                    voltage_improved=int(np.sum((before > TOL) & (after < before - TOL))),
                                    q_violated_before=int(np.sum(qerr[grid.has_gen] > TOL)),
                                    q_violated_after=int(np.sum(q_excess > TOL)),
                                    donors=grid.ids[active].tolist(),
                                    delta_q_mvar=((solved_q[active] - q[active])*grid.base).tolist(),
                                    scale=scale, predicted_full_merit=move.predicted_merit,
                                    merit_before=merit(current), merit_after=merit(updated)))
                            ctl, v = c, u
                            advanced = True
                            stats["voltage_steps"] += 1
                            stats["shared_steps"] += int(len(active) > 1)
                            break
                    stats["rejected"] += 1
        elif method.startswith("greedy_sm"):
            pairs=greedy_swaps(grid,v,ctl,int(method.removeprefix("greedy_sm")))
            while pairs and stats["pf"]<max_pf:
                c=ctl.copy()
                for donor,target,value in pairs:
                    c.target[donor]=target; c.voltage[donor]=value
                u=trial(c)
                if u is not None:
                    v,ctl=u,c; stats["voltage_steps"]+=1; advanced=True
                    break
                stats["rejected"]+=1; pairs=pairs[:len(pairs)//2]
        else:
            order,_=target_order(grid,v,ctl)
            for target in order[:3]:
                if advanced or stats["pf"]>=max_pf: break
                for _,group,movement,alpha in sharing_options(grid,v,ctl,target,method):
                    if advanced or stats["pf"]>=max_pf: break
                    for scale in (1.,.5,.25):
                        if stats["pf"]>=max_pf: break
                        c=ctl.copy();c.fixed[group]=True;c.q[group]=q[group]+scale*movement
                        u=trial(c)
                        if u is not None:
                            m=grid.metrics(u,c)
                            _,_,uq=grid.outputs(u)
                            new_q=excess(uq,grid.qmin,grid.qmax)
                            safe=np.all(new_q[grid.has_gen] <= qerr[grid.has_gen]+TOL)
                            if safe and merit(m)<merit(current)-1e-8:
                                if history is not None:
                                    history.append(dict(pf=stats["pf"], target=int(grid.ids[target]),
                                        v_before=float(vm[target]), v_after=float(abs(u[target])),
                                        target_bound=float(np.clip(vm[target],grid.vmin[target],grid.vmax[target])),
                                        donors=[int(x) for x in grid.ids[group]],
                                        delta_q_mvar=((uq[group]-q[group])*grid.base).tolist(),
                                        shares=([alpha,1-alpha] if len(group)==2 else [1.]),
                                        merit_before=merit(current), merit_after=merit(m)))
                                # Converged donor terminal voltages implement the step as ordinary
                                # local references. Restore PV equations here; the same state is a root.
                                c.fixed[group]=False;c.voltage[group]=np.abs(u[group])
                                ctl,v=c,u;advanced=True;stats["voltage_steps"]+=1
                                if len(group)==2:
                                    stats["shared_steps"]+=1
                                    fraction=min(alpha,1-alpha)
                                    stats["min_share"]=np.fmin(fraction,stats["min_share"])
                                    stats["max_share"]=np.fmax(fraction,stats["max_share"])
                                break
                        stats["rejected"]+=1
        if offer_voltage:
            offer_voltage=False
            if not advanced and len(violated) and stats["pf"]<max_pf:
                continue
        if not advanced:
            if method == "global_q_fallback" and not clamp_before_step and len(violated) and stats["pf"] < max_pf:
                # Spend only the remaining budget. The next iteration uses the usual
                # Q-limit phase, then makes joint corrections with the remaining PVs.
                clamp_before_step = True
                continue
            stats["stop"]="budget" if stats["pf"]>=max_pf else "no_accepted_step"
            break
        updated=grid.metrics(v,ctl)
        if merit(updated)<merit(best):
            best,best_state=updated,(v,ctl)
    if engineering:
        best.update(grid.engineering(*best_state))
    return dict(stats, converged=True, **best)
