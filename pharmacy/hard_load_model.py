"""Hard-load model: loads are hard, access distance is the objective (Section 3.2,
sec:hardload in report/proposal_pharmacy.tex).

Feasible schedules C(D) for a radius D:
    sum_{j in N_i(D)} x_jt >= 1          for all i, t      (eq:hl-cover)
    k_min <= sum_t x_it <= K_max         for all i         (eq:hl-load)
    optional rest g0                                        (eq:hl-rest)
    optional sum_i x_it <= P_max         for all t         (eq:hl-count)

Stage 1 (eq:hl-center): d* = min {D : C(D) nonempty}, by bisection over the sorted
distinct distances d_ij; every step is a feasibility MIP in x alone (no w_ijt).
Stage 2 (eq:hl-obj, eq:hl-level): with radius d*, minimise the total distance to the
nearest on-duty pharmacy in the radius formulation (Elloumi 2010): continuous u_itl >=
1 - sum_{j in N_i(r_l)} x_jt over distance levels r_0 = 0 < ... < r_L = d*. Per-pharmacy
levels at all distinct distances (step=0) give the exact total; a common grid of `step` km
rounds each distance up to the next level.

The cycle length |T| is given, as in the hard-coverage model.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .hard_coverage_model import _model, _solution, _windows, min_cover
from .instance import Instance

EPS = 1e-9


def neighbourhoods(inst: Instance, D: float) -> list[np.ndarray]:
    """N_i(D) = {j : d_ij <= D}."""
    return [np.flatnonzero(row <= D + EPS) for row in inst.dist]


def d_lower_bound(inst: Instance, T: int, K_max: int) -> float:
    """max_i delta_i(ceil(|T|/K_max)): pharmacy i needs at least that many pharmacies
    within d* (itself included), since each of them covers at most K_max of its |T| days."""
    m = math.ceil(T / K_max)
    if m > inst.n:
        return math.inf
    return float(np.sort(inst.dist, axis=1)[:, m - 1].max())


def check_parameters(n: int, T: int, k_min: int, K_max: int, g0: int,
                     P_max: int | None) -> str | None:
    """Necessary conditions for C(D) to be nonempty for some D (remark Feasibility)."""
    if k_min > K_max:
        return f"k_min={k_min} > K_max={K_max}"
    if K_max > T // max(g0, 1):
        return f"K_max={K_max} > floor(|T|/g0) = {T // max(g0, 1)}"
    if n * K_max < T:
        return f"|I| K_max = {n * K_max} < |T| = {T}: some day has no pharmacy on duty"
    if P_max is not None and n * k_min > P_max * T:
        return f"|I| k_min = {n * k_min} > P_max |T| = {P_max * T}"
    return None


def _base(m: gp.Model, inst: Instance, T: int, D: float, k_min: int, K_max: int, g0: int,
          P_max: int | None):
    """x in C(D): variables and constraints shared by both stages."""
    x = m.addVars(inst.n, T, vtype=GRB.BINARY, name="x")
    N = neighbourhoods(inst, D)
    m.addConstrs((gp.quicksum(x[j, t] for j in N[i]) >= 1
                  for i in range(inst.n) for t in range(T)), name="cover")
    m.addConstrs((x.sum(i, "*") >= k_min for i in range(inst.n)), name="kmin")
    m.addConstrs((x.sum(i, "*") <= K_max for i in range(inst.n)), name="Kmax")
    if g0 >= 2:
        _windows(m, x, T, {i: g0 for i in range(inst.n)}, "rest")
    if P_max is not None:
        m.addConstrs((x.sum("*", t) <= P_max for t in range(T)), name="count")
    # Rotational symmetry: some duty of the pharmacy with the smallest N_i(D) is on day 1.
    i0 = min(range(inst.n), key=lambda i: len(N[i]))
    x[i0, 0].LB = 1
    return x, N


def feasible(inst: Instance, T: int, D: float, *, k_min: int, K_max: int, g0: int,
             P_max: int | None, time_limit: float, verbose: bool = False
             ) -> tuple[bool | None, np.ndarray | None]:
    """Is C(D) nonempty? True (with a schedule), False (proven), or None (time limit)."""
    m = _model(f"hl_feas_D{D:.3f}", time_limit, verbose)
    m.Params.SolutionLimit = 1
    m.Params.MIPFocus = 1
    x, _ = _base(m, inst, T, D, k_min, K_max, g0, P_max)
    m.setObjective(0)
    m.optimize()
    if m.SolCount:
        return True, _solution(x, inst.n, T)
    if m.Status == GRB.INFEASIBLE:
        return False, None
    return None, None


@dataclass
class HardLoadResult:
    T: int
    k_min: int
    K_max: int
    g0: int
    P_max: int | None
    d_lb: float | None = None        # lower bound on d*
    d_star: float | None = None      # Stage 1: smallest radius found feasible
    d_proven: bool = False           # every smaller candidate proven infeasible
    stage1_steps: list[tuple[float, str, int]] = field(default_factory=list)
    step: float = 0.0                # level grid in km (0 = exact per-pharmacy levels)
    levels: int = 0                  # number of u-variables per (i, t), max over i
    A: float | None = None           # Stage 2 objective (total rounded access, km)
    A_bound: float | None = None
    A_proven: bool = False
    mip_gap: float | None = None
    X: np.ndarray | None = None
    seconds: int = 0
    log: list[str] = field(default_factory=list)


def stage1(inst: Instance, res: HardLoadResult, *, time_limit: float, verbose: bool
           ) -> np.ndarray | None:
    """Bisection over the sorted distinct distances in [lower bound, max d_ij]."""
    cand = np.unique(np.round(inst.dist[inst.dist >= res.d_lb - EPS], 9))
    lo, hi = 0, len(cand) - 1
    X_hi = None
    # The largest distance is feasible whenever the parameters are; confirm it first.
    ok, X = feasible(inst, res.T, float(cand[hi]), k_min=res.k_min, K_max=res.K_max,
                     g0=res.g0, P_max=res.P_max, time_limit=time_limit, verbose=verbose)
    res.stage1_steps.append((float(cand[hi]), str(ok), 0))
    if not ok:
        res.log.append(f"no feasible schedule even at D = {cand[hi]:.3f} km ({ok})")
        return None
    X_hi, proven = X, True
    while lo < hi:
        mid = (lo + hi) // 2
        t0 = time.time()
        ok, X = feasible(inst, res.T, float(cand[mid]), k_min=res.k_min, K_max=res.K_max,
                         g0=res.g0, P_max=res.P_max, time_limit=time_limit, verbose=verbose)
        res.stage1_steps.append((float(cand[mid]), str(ok), round(time.time() - t0)))
        if ok:
            hi, X_hi = mid, X
        else:
            lo = mid + 1
            proven &= ok is False      # a time-out leaves the smaller radius undecided
    res.d_star, res.d_proven = float(cand[hi]), proven
    return X_hi


def _levels(inst: Instance, d_star: float, step: float) -> list[np.ndarray]:
    """Per pharmacy: r_0 = 0 < r_1 < ... < r_L = d*."""
    if step > 0:
        grid = np.r_[np.arange(0, d_star, step), d_star]
        grid = np.unique(np.round(grid, 9))
        return [grid] * inst.n
    return [np.unique(np.round(np.r_[0.0, row[row <= d_star + EPS], d_star], 9))
            for row in inst.dist]


def stage2(inst: Instance, res: HardLoadResult, X_start: np.ndarray | None, *,
           time_limit: float, mip_gap: float, verbose: bool) -> None:
    T, D = res.T, res.d_star
    m = _model(f"hl_access_T{T}", time_limit, verbose)
    m.Params.MIPGap = mip_gap
    x, N = _base(m, inst, T, D, res.k_min, res.K_max, res.g0, res.P_max)
    # Valid inequality: every day needs a cover of radius d*.
    P_d = min_cover(_with_radius(inst, D))[0]
    m.addConstrs((x.sum("*", t) >= P_d for t in range(T)), name="pstar")
    lev = _levels(inst, D, res.step)
    res.levels = max(len(r) - 1 for r in lev)
    obj = gp.LinExpr()
    for i in range(inst.n):
        r = lev[i]
        order = np.argsort(inst.dist[i], kind="stable")
        di = inst.dist[i][order]
        for l in range(len(r) - 1):          # l = 0..L-1; level L = d* is always met
            within = order[: int(np.searchsorted(di, r[l] + EPS, side="right"))]
            for t in range(T):
                u = m.addVar(lb=0.0, name=f"u[{i},{t},{l}]")
                m.addConstr(u + gp.quicksum(x[j, t] for j in within) >= 1)
                obj.add(u, float(r[l + 1] - r[l]))
    m.setObjective(obj, GRB.MINIMIZE)
    if X_start is not None:
        for i in range(inst.n):
            for t in range(T):
                x[i, t].Start = X_start[i, t]
    m.optimize()
    if not m.SolCount:
        res.log.append(f"Stage 2: no solution (status {m.Status})")
        return
    res.A, res.A_bound = m.ObjVal, m.ObjBound
    res.A_proven = m.Status == GRB.OPTIMAL
    res.mip_gap = m.MIPGap
    res.X = _solution(x, inst.n, T)
    res.log.append(f"Stage 2: P*(d*)={P_d}, {res.levels} levels, total access "
                   f"{res.A:.2f} km (bound {res.A_bound:.2f}, gap {res.mip_gap:.4f}, "
                   f"status {m.Status})")


def _with_radius(inst: Instance, D: float) -> Instance:
    return Instance(inst.name, inst.pharmacies, inst.dist, D)


def solve(inst: Instance, T: int, *, k_min: int = 1, K_max: int, g0: int = 1,
          P_max: int | None = None, step: float = 0.0, feas_time_limit: float = 60,
          time_limit: float = 300, mip_gap: float = 1e-4,
          verbose: bool = False) -> HardLoadResult:
    """Both stages for one cycle length T. `feas_time_limit` bounds every Stage 1
    feasibility MIP, `time_limit` the Stage 2 MIP."""
    res = HardLoadResult(T, k_min, K_max, g0, P_max, step=step)
    t0 = time.time()
    why = check_parameters(inst.n, T, k_min, K_max, g0, P_max)
    if why:
        res.log.append(f"infeasible parameters: {why}")
        return res
    res.d_lb = d_lower_bound(inst, T, K_max)
    X1 = stage1(inst, res, time_limit=feas_time_limit, verbose=verbose)
    if X1 is None:
        res.seconds = round(time.time() - t0)
        return res
    res.log.append(f"Stage 1: d* = {res.d_star:.3f} km (lower bound {res.d_lb:.3f}, "
                   f"{'proven' if res.d_proven else 'NOT proven: a smaller radius timed out'}"
                   f", {len(res.stage1_steps)} feasibility MIPs)")
    stage2(inst, res, X1, time_limit=time_limit, mip_gap=mip_gap, verbose=verbose)
    if res.X is None:
        res.X = X1
    res.seconds = round(time.time() - t0)
    loads = res.X.sum(axis=1)
    counts = res.X.sum(axis=0)
    res.log.append(f"P̄={counts.sum() / T:.3f}, P_t in [{counts.min()}, {counts.max()}], "
                   f"loads {np.bincount(loads).tolist()} (count by load), {res.seconds}s")
    return res
