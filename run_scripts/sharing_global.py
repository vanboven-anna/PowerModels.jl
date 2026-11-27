"""Joint reactive-power corrections using all eligible generators and bus voltage bands."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csc_matrix, eye, hstack, vstack
from scipy.sparse.linalg import splu

from sharing_ac import excess


V_TRUST = 0.04              # max predicted voltage change in p.u. per AC update
MOVEMENT_COST = 1e-4        # V/Q merit per p.u. of aggregate generator Q movement
TOL = 1e-6


def absolute_influence(jac, controls, targets, gaps):
    """Each violated row distributes its gap across generators in proportion to |d row/dQ|."""
    if not len(gaps):
        return np.zeros(len(controls))
    factor = splu(jac)
    sens = np.empty((len(gaps), len(controls)))
    block_size = 32
    if targets.shape[0] <= len(controls):
        for first in range(0, len(gaps), block_size):
            span = slice(first, first + block_size)
            directions = factor.solve(targets[span].T.toarray(), trans="T")
            sens[span] = directions[controls].T
    else:
        for first in range(0, len(controls), block_size):
            span = slice(first, first + block_size)
            cols = controls[span]
            rhs = np.zeros((jac.shape[0], len(cols)))
            rhs[cols, np.arange(len(cols))] = 1
            sens[:, span] = targets @ factor.solve(rhs)
    magnitudes = np.abs(sens)
    totals = magnitudes.sum(axis=1)
    return np.divide(gaps, totals, out=np.zeros_like(gaps), where=totals > 1e-10) @ magnitudes


@dataclass
class JointMove:
    donors: np.ndarray
    delta_q: np.ndarray
    delta_vm: np.ndarray
    delta_angle: np.ndarray
    predicted_merit: float


def joint_move(grid, v, ctl, *, sensitivity_weights=True):
    """Solve the signed, sparse first-order AC equations with simultaneous V and Q bands."""
    donors = grid.eligible(ctl)
    if not len(donors):
        return None
    released = ctl.copy()
    released.fixed[donors] = True
    jac, qa, qm = grid.jacobian(v, released)
    n, g = len(grid.ns), len(donors)
    controls = n + grid.pos[donors]
    qbus = np.flatnonzero(grid.has_gen)
    vm, _, q = grid.outputs(v)
    ve = excess(vm, grid.vmin, grid.vmax)
    qe = excess(q, grid.qmin, grid.qmax)
    q_rows = hstack((qa[qbus], qm[qbus]), format="csr")
    vm_rows = hstack((csc_matrix((n, n)), eye(n)), format="csr")
    v_active = ve[grid.ns] > TOL
    q_active = qe[qbus] > TOL
    targets = vstack((vm_rows[v_active], q_rows[q_active]), format="csr")
    gaps = np.r_[ve[grid.ns][v_active], qe[qbus][q_active]]
    if not len(gaps):
        return None
    influence = np.zeros(g)
    if sensitivity_weights:
        try:
            influence = absolute_influence(jac, controls, targets, gaps)
        except RuntimeError:  # The all-Q linearization has no unique local response.
            return None
        influence /= max(influence.max(), 1e-12)
    cost = MOVEMENT_COST / (1 + influence)

    # Only voltage bounds reachable within the trust region need an excess variable.
    near = (vm[grid.ns] < grid.vmin[grid.ns] + V_TRUST) | (vm[grid.ns] > grid.vmax[grid.ns] - V_TRUST)
    rows = vstack((vm_rows[near], q_rows[q_active]), format="csr")
    lower = np.r_[(grid.vmin - vm)[grid.ns][near], (grid.qmin - q)[qbus][q_active]]
    upper = np.r_[(grid.vmax - vm)[grid.ns][near], (grid.qmax - q)[qbus][q_active]]
    k = len(lower)
    movement = coo_matrix((np.ones(g), (controls, np.arange(g))), shape=(2*n, g))
    equality = hstack((jac, -movement, movement, csc_matrix((2*n, k))))
    bands = vstack((rows, -rows))
    band_lhs = hstack((bands, csc_matrix((2*k, 2*g)), vstack((-eye(k), -eye(k)))))

    # Donor output limits are variable bounds. Other voltage-controlled generators
    # (including slack) need explicit Q constraints. Fixed-Q rows already enforce dQ=0.
    other = ~released.fixed[qbus] | (qbus == grid.slack)
    protected = q_rows[other]
    other_bus = qbus[other]
    hard_q = hstack((vstack((protected, -protected)), csc_matrix((2*len(other_bus), 2*g+k))))
    hard_upper = np.maximum(0, grid.qmax[other_bus] - q[other_bus])
    hard_lower = np.maximum(0, q[other_bus] - grid.qmin[other_bus])
    bounds = ([(None, None)] * n + [(-V_TRUST, V_TRUST)] * n
              + [(0, x) for x in np.maximum(0, grid.qmax[donors] - q[donors])]
              + [(0, x) for x in np.maximum(0, q[donors] - grid.qmin[donors])]
              + [(0, None)] * k)
    solution = linprog(np.r_[np.zeros(2*n), cost, cost, np.ones(k)],
                       A_eq=equality, b_eq=np.zeros(2*n),
                       A_ub=vstack((band_lhs, hard_q)), b_ub=np.r_[upper, -lower, hard_upper, hard_lower],
                       bounds=bounds, method="highs-ipm")
    if not solution.success:
        return None
    angle, magnitude, up, down, _ = np.split(solution.x, [n, 2*n, 2*n+g, 2*n+2*g])
    delta_q = up - down
    pred_vm = vm.copy()
    pred_vm[grid.ns] += magnitude
    pred_q = q[qbus] + q_rows @ solution.x[:2*n]
    pred = (excess(pred_vm, grid.vmin, grid.vmax).sum()
            + excess(pred_q, grid.qmin[qbus], grid.qmax[qbus]).sum())
    if pred >= ve.sum() + qe[qbus].sum() - 1e-8 or np.max(abs(delta_q)) < 1e-10:
        return None
    return JointMove(donors, delta_q, magnitude, angle, float(pred))


def apply_joint_move(grid, v, ctl, move, scale):
    """All eligible Q outputs are commanded together, including any zero increments."""
    candidate = ctl.copy()
    vm, _, q = grid.outputs(v)
    candidate.fixed[move.donors] = True
    candidate.q[move.donors] = q[move.donors] + scale * move.delta_q
    vm[grid.ns] += scale * move.delta_vm
    angle = np.angle(v)
    angle[grid.ns] += scale * move.delta_angle
    return candidate, vm * np.exp(1j * angle)
