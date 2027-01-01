"""Independent weighted flow reconstruction and bounded time-series optimization."""

import numpy as np
import osqp
import pandas as pd
from scipy import sparse


def matrices(data, side="both", switch="2026-03-13 01:00"):
    """Build signed constraints in trace.py order from end-labelled OCCTO observations."""
    # The final three rows represent Chubu export, Hokuriku import and Kansai import.
    times = pd.DatetimeIndex(data["t"])
    before = times < switch
    radial = (~before) & (times < "2026-04-01")
    raw = data["limits"]
    unit = np.eye(10)
    matrix = np.vstack([unit, unit[3] + unit[4], unit[3] - unit[5], unit[4] + unit[5]])
    cap = raw[:, :13].copy()
    cap[:, 6] = {
        "both": np.minimum(raw[:, 6], raw[:, 13]),
        "east": raw[:, 6],
        "west": raw[:, 13],
    }[side]
    cap[~before, 3:6] = np.inf
    cap[radial, 3] = 0
    cap[before, 10] = np.inf
    cap[before, 12] = np.inf
    assert np.all(~np.isnan(cap)) and np.all(np.isfinite(raw[:, [6, 13]]))
    cycles = np.zeros((2, 10))
    cycles[0, 3:6] = [1, -1, 1]
    cycles[1, 6:9] = [1, -1, 1]
    assert np.all(data["B"] @ cycles.T == 0) and np.linalg.matrix_rank(data["B"]) == 8
    assert np.all(matrix[10:] @ cycles.T == 0)
    factors = np.diag(data["weights"])
    mapping = factors @ data["B"].T @ np.linalg.pinv(data["B"] @ factors @ data["B"].T)
    return matrix, -cap[:, :, 1], cap[:, :, 0], cycles, mapping


def solve_fixed(base, matrices_tuple):
    """Solve two independent cycle interval problems and report infeasibility certificates."""
    # Each cycle coordinate has a feasible interval given by three line bounds.
    matrix, lo, hi, cycles, _ = matrices_tuple
    idx = np.array([[3, 4, 5], [6, 7, 8]])
    direction = np.array([1.0, -1.0, 1.0])
    lower = np.where(direction > 0, lo[:, idx], -hi[:, idx]) - direction * base[:, idx]
    upper = np.where(direction > 0, hi[:, idx], -lo[:, idx]) - direction * base[:, idx]
    left = lower.max(2)
    right = upper.min(2)
    fixed = [0, 1, 2, 9, 10, 11, 12]
    through = base @ matrix[fixed].T
    gap = np.maximum(0, np.maximum(lo[:, fixed] - through, through - hi[:, fixed]))
    certificate = np.column_stack([gap, np.maximum(0, left - right)])
    ok = certificate.max(1) < 1e-6
    # The middle pair of six endpoints minimizes total absolute bound excess.
    ordered = np.sort(np.concatenate([lower, upper], axis=2), axis=2)
    move = np.clip(0.0, ordered[:, :, 2], ordered[:, :, 3])
    chosen = base + move @ cycles
    return chosen, ok, certificate


def bounded(data, system):
    """Lexicographically minimize balance residual, then the original weighted flow norm."""
    # Project only infeasible net positions, then re-optimize cycles analytically.
    matrix, lo, hi, _cycles, mapping = system
    incidence = data["B"]
    raw = data["p"]
    base = raw @ mapping.T
    soft, ok, certificate = solve_fixed(base, system)
    projected = base @ incidence.T
    infeasible = np.flatnonzero(~ok)
    if len(infeasible):
        qp = osqp.OSQP()
        qp.setup(
            P=sparse.csc_matrix(incidence.T @ incidence),
            q=np.zeros(10),
            A=sparse.csc_matrix(matrix),
            l=-np.ones(13),
            u=np.ones(13),
            eps_abs=1e-10,
            eps_rel=1e-10,
            verbose=False,
            max_iter=25000,
            check_termination=10,
            adaptive_rho=True,
        )
        for i in infeasible:
            qp.update(q=-incidence.T @ raw[i] / 1000, l=lo[i] / 1000, u=hi[i] / 1000)
            res = qp.solve(raise_error=True)
            if res.info.status != "solved":
                raise ArithmeticError((i, res.info.status))
            projected[i] = incidence @ res.x * 1000
    corrected = projected @ mapping.T
    final, _, gaps = solve_fixed(corrected, system)
    assert gaps.max() < 1e-4
    assert np.max(np.abs(final @ incidence.T - projected)) < 1e-5
    assert np.max(violation(final, system)) < 1e-4
    np.testing.assert_allclose(final[ok], soft[ok], atol=1e-6)
    return base, final, soft, ok, certificate


def violation(flow, system):
    """Return nonnegative excess MW by monitored line or fence."""
    # Never confuse reverse-direction capacity with a signed flow.
    matrix, lo, hi, _, _ = system
    values = flow @ matrix.T
    return np.maximum(0, np.maximum(lo - values, values - hi))


def mix(data, flow):
    """Solve proportional sharing with the exact fuel order and V5 direct emission factors."""
    # Linear combinations of the fuel shares require only two right-hand sides.
    gen = data["g"]
    edges = data["B"]
    amount = np.zeros((len(flow), 9, 9))
    for k, (start, end) in enumerate(zip(edges.argmax(0), edges.argmin(0))):
        amount[:, end, start] = np.maximum(0, flow[:, k])
        amount[:, start, end] = np.maximum(0, -flow[:, k])
    through = amount.sum(2) + gen.sum(2)
    factors = np.array([0.0] * 6 + [395.3, 863.8, 695.1, 695.1, 0.0, 0.0])
    values = np.stack([100 * gen[:, :, :6].sum(2), gen @ factors, gen.sum(2)], axis=2)
    result = np.linalg.solve(through[:, :, None] * np.eye(9) - amount, values)
    np.testing.assert_allclose(result[:, :, 2], 1, atol=1e-10, rtol=0)
    assert result.min() >= -1e-8 and result[:, :, 0].max() <= 100.000001
    return result[:, :, :2]
