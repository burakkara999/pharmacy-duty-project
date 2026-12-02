"""Model 2: burden-balanced cyclic duty model (sec:model2 in report/proposal_pharmacy.tex).

Coverage is hard as in Model 1 (archive.draft_models.draft_model1). On every day the number of on-duty
pharmacies is p or p+1 (P_t, eq:m2-count), and every pharmacy gets a minimum rest of g0
days between duties (eq:m2-rest). Equity is measured on the duty loads
k_i = sum_t x_it, treated as a burden:

Stage 1  min F^max = L^max / |T| over the cycle length         (eq:m2-f1)
         -> the cycles whose F^max is within `tol` duties/year of the best
Stage 2  min D = sum_t P_t (total duties), i.e. min P̄ = D/|T|   (eq:m2-f2)
         -> the cycles whose P̄ is within `tol_p` of the best
Stage 3  min sum_i k_i^2 with D fixed, for each remaining cycle (eq:m2-f3) -> loads k*;
         keep the cycle with the smallest coefficient of variation of the loads
Stage 4  max alpha: every gap of i >= alpha |T| / k_i*          (eq:m2-f4)
Stage 5  min access distance s.t. all of the above             (eq:f2)

Two modes:
* endogenous (Pbar=None): P̄ is an output of Stage 2 (the chamber's efficiency);
* given P̄ (sweep): P_t in {floor(P̄), ceil(P̄)} and D = ceil(P̄|T|) are fixed, Stage 2
  is skipped. Used for the trade-off curve and the equal-P comparison with the real plan.

Lower bound: F^max >= 1 / min_i |N_i| for every P̄ (pharmacy i needs an on-duty
neighbour every day). Equal loads need P̄ >= |I| / min_i |N_i|.

Always-needed pharmacies (N_i = {i}) are on duty every day and are left out of the load
and gap measures.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from fractions import Fraction

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from pharmacy.evaluate import gaps
from pharmacy.instance import Instance
from .draft_model1 import _model, _solution, gap_upper_bound

EPS = 1e-9


# --------------------------------------------------------------------------- helpers

def as_fraction(Pbar) -> Fraction:
    """P̄ as an exact fraction: 6, 5.77, "75/13" or Fraction(75, 13)."""
    return Fraction(str(Pbar)) if isinstance(Pbar, (float, str)) else Fraction(Pbar)


def daily_counts(Pbar, T: int) -> tuple[int, int, int]:
    """Given P̄: (lo, hi, D) with P_t in {lo, hi} and D = sum_t P_t = ceil(P̄ |T|)."""
    P = as_fraction(Pbar)
    return math.floor(P), math.ceil(P), math.ceil(P * T)


def balanced(inst: Instance) -> list[int]:
    exempt = set(inst.always_needed)
    return [i for i in range(inst.n) if i not in exempt]


def mean_load(inst: Instance, D: int, T: int) -> float:
    """mu = average duties per cycle of a pharmacy that is not always needed."""
    bal = balanced(inst)
    return (D - T * (inst.n - len(bal))) / len(bal)


def lmax_lower_bound(inst: Instance, Pbar, T: int) -> int:
    """L^max >= ceil(|T| / min_i |N_i|), and L^max >= ceil(mu) if P̄ is given."""
    lb = max(1, math.ceil(T / gap_upper_bound(inst) - EPS))
    if Pbar is not None:
        lb = max(lb, math.ceil(mean_load(inst, daily_counts(Pbar, T)[2], T) - EPS))
    return lb


def cycle_candidates(inst: Instance, Pbar, factor: float = 3.0,
                     P_once: int | None = None) -> list[int]:
    """Cycle lengths coprime to 7 (weekday rotation).

    Given P̄: ceil(n/P̄) .. factor*ceil(n/P̄). Endogenous P̄: from min_i |N_i| (shorter
    cycles mean P̄ above the equal-load threshold n/min|N_i|) to factor*ceil(n/P^once).
    """
    if Pbar is not None:
        T0 = math.ceil(inst.n / as_fraction(Pbar))
        lo, hi = T0, int(factor * T0)
    else:
        lo = min(gap_upper_bound(inst), inst.n)
        hi = int(factor * math.ceil(inst.n / P_once))
    return [T for T in range(lo, hi + 1) if math.gcd(T, 7) == 1]


def per_year(L: int, T: int) -> float:
    return 365.0 * L / T


def relative_regularity(inst: Instance, X: np.ndarray) -> Fraction:
    """alpha(X) = min_i (shortest gap of i) * k_i / |T|  (1 = every pharmacy evenly spaced)."""
    T = X.shape[1]
    out = Fraction(1)
    for i in balanced(inst):
        g = gaps(X[i], cyclic=True)
        out = min(out, Fraction(min(g) * len(g), T))
    return out


def _windows(m: gp.Model, x, T: int, w: dict[int, int], name: str) -> None:
    """At most one duty of i in every (wrapping) window of w[i] days: all gaps >= w[i]."""
    for i, wi in w.items():
        wi = min(wi, T)
        if wi > 1:
            m.addConstrs((gp.quicksum(x[i, (t + s) % T] for s in range(wi)) <= 1
                          for t in range(T)), name=f"{name}[{i}]")


def _base(inst: Instance, Pbar, T: int, name: str, time_limit: float | None,
          verbose: bool, g0: int, D: int | None = None, P_star: int = 1):
    """x, k and the hard constraints eq:m-cover, eq:m2-count, eq:m2-load (k_i >= 1),
    eq:m2-rest. Returns (m, x, k, total) with total = sum_t P_t as a linear expression.

    Given P̄: P_t in {floor P̄, ceil P̄}, D = ceil(P̄|T|). Endogenous (Pbar=None):
    P_t = p + y_t with integer p >= P*, and total = D if D is given.
    """
    m = _model(name, time_limit, verbose)
    x = m.addVars(inst.n, T, vtype=GRB.BINARY, name="x")
    m.addConstrs((gp.quicksum(x[j, t] for j in inst.N[i]) >= 1
                  for i in range(inst.n) for t in range(T)), name="cover")
    total = x.sum()
    if Pbar is not None:
        lo, hi, D = daily_counts(Pbar, T)
        if lo == hi:
            m.addConstrs((x.sum("*", t) == lo for t in range(T)), name="count")
        else:
            y = m.addVars(T, vtype=GRB.BINARY, name="y")      # P_t = lo + y_t
            m.addConstrs((x.sum("*", t) == lo + y[t] for t in range(T)), name="count")
            m.addConstr(y.sum() == D - lo * T, name="total")
    else:
        p = m.addVar(lb=P_star, ub=inst.n, vtype=GRB.INTEGER, name="p")
        y = m.addVars(T, vtype=GRB.BINARY, name="y")          # P_t = p + y_t
        m.addConstrs((x.sum("*", t) == p + y[t] for t in range(T)), name="count")
        if D is not None:
            m.addConstr(total == D, name="total")
    bal = balanced(inst)
    k = m.addVars(bal, lb=1, ub=T, vtype=GRB.INTEGER, name="k")
    m.addConstrs((k[i] == x.sum(i, "*") for i in bal), name="load")
    for i in inst.always_needed:
        for t in range(T):
            x[i, t].LB = 1
    # Rotational symmetry of a cyclic plan without exceptions.
    i0 = min(range(inst.n), key=lambda i: len(inst.N[i]))
    x[i0, 0].LB = 1
    _windows(m, x, T, {i: g0 for i in bal}, "rest")
    return m, x, k, total


def _start(x, X: np.ndarray | None) -> None:
    if X is not None:
        for (i, t), v in x.items():
            v.Start = X[i, t]


def _status_ok(m: gp.Model) -> bool:
    return m.Status in (GRB.OPTIMAL, GRB.INFEASIBLE, GRB.INF_OR_UNBD)


# --------------------------------------------------------------------------- stages

@dataclass
class Cycle:
    T: int
    L: int                         # Stage 1: least L^max
    X: np.ndarray
    D: int | None = None           # Stage 2 (or fixed by P̄)

    @property
    def Pbar(self) -> Fraction | None:
        return Fraction(self.D, self.T) if self.D is not None else None


@dataclass
class Model2Result:
    Pbar_given: Fraction | None    # None = endogenous
    P_star: int = 1
    T: int | None = None
    L_max: int | None = None
    D: int | None = None
    F_proven: bool = True          # False if a Stage-1 solve hit its time limit
    D_proven: bool = True
    S: float | None = None         # Stage 3: sum_i k_i^2 at the chosen cycle
    S_proven: bool = True
    cv: float | None = None        # coefficient of variation of k* (scale-free)
    cycles: list = field(default_factory=list)
    loads: np.ndarray | None = None
    alpha: Fraction | None = None  # Stage 4
    alpha_proven: bool = True
    X: np.ndarray | None = None
    access: float | None = None
    access_gap: float | None = None
    log: list[str] = field(default_factory=list)
    seconds: dict = field(default_factory=dict)

    @property
    def F_max_per_year(self) -> float | None:
        return per_year(self.L_max, self.T) if self.T else None

    @property
    def Pbar(self) -> Fraction | None:
        return Fraction(self.D, self.T) if self.T and self.D is not None else None


def stage1_max_load(inst: Instance, res: Model2Result, cands_T: list[int], tol: float,
                    time_limit: float, verbose: bool, g0: int) -> None:
    """min L^max/|T| over the candidate cycles; keep all within `tol` duties/year.

    Cycles are visited in order of the lower bound lmax_lower_bound/|T|; once that bound
    exceeds the best value found plus the tolerance, no later cycle can qualify.
    """
    t0 = time.time()
    Pbar = res.Pbar_given
    cands = sorted((Fraction(lmax_lower_bound(inst, Pbar, T), T), T) for T in cands_T)
    solved: dict[int, Cycle] = {}
    best = None
    for lb, T in cands:
        if best is not None and 365 * float(lb - best) > tol + EPS:
            break
        m, x, k, _ = _base(inst, Pbar, T, f"m2_fmax_T{T}", time_limit, verbose, g0,
                           P_star=res.P_star)
        Lmax = m.addVar(lb=1, ub=T, vtype=GRB.INTEGER, name="Lmax")
        m.addConstrs((k[i] <= Lmax for i in k), name="lmax")
        m.setObjective(Lmax, GRB.MINIMIZE)
        m.optimize()
        res.F_proven &= _status_ok(m)
        if not m.SolCount:
            continue
        X = _solution(x, inst.n, T)
        D = daily_counts(Pbar, T)[2] if Pbar is not None else None
        solved[T] = Cycle(T, round(Lmax.X), X, D)
        f = Fraction(solved[T].L, T)
        best = f if best is None else min(best, f)
    res.seconds["stage1"] = round(time.time() - t0)
    if best is None:
        res.log.append(f"stage1: no feasible cycle among {len(cands)} candidates")
        return
    res.cycles = [c for _, c in sorted(solved.items())
                  if 365 * float(Fraction(c.L, c.T) - best) <= tol + EPS]
    res.log.append(
        f"stage1: best F^max {365 * float(best):.1f}/year; within tol: "
        + ", ".join(f"T={c.T} (L^max={c.L})" for c in res.cycles)
        + f"; {len(solved)} cycles solved of {len(cands)}")


def stage2_min_duties(inst: Instance, res: Model2Result, tol_p: float, time_limit: float,
                      verbose: bool, g0: int) -> None:
    """Endogenous P̄ only: min D = sum_t P_t with k_i <= L^max*, per Stage-1 cycle;
    keep the cycles whose P̄ = D/|T| is within `tol_p` of the smallest."""
    t0 = time.time()
    # D >= P*|T| (each day needs a cover) and D >= n (everyone at least once)
    order = sorted(res.cycles, key=lambda c: (max(res.P_star, inst.n / c.T), c.T))
    best, done, log = None, [], []
    for c in order:
        if best is not None and max(res.P_star, inst.n / c.T) > best + tol_p + EPS:
            break
        m, x, k, total = _base(inst, None, c.T, f"m2_duties_T{c.T}", time_limit, verbose,
                               g0, P_star=res.P_star)
        for v in k.values():
            v.UB = c.L
        m.setObjective(total, GRB.MINIMIZE)
        _start(x, c.X)
        m.optimize()
        res.D_proven &= m.Status == GRB.OPTIMAL
        if not m.SolCount:
            continue
        c.X = _solution(x, inst.n, c.T)
        c.D = int(c.X.sum())
        done.append(c)
        log.append(f"T={c.T}: D={c.D} P̄={float(c.Pbar):.3f}")
        best = float(c.Pbar) if best is None else min(best, float(c.Pbar))
    res.seconds["stage2"] = round(time.time() - t0)
    if best is None:
        res.cycles = []
        res.log.append("stage2: no schedule found within the time limits")
        return
    res.cycles = [c for c in done if float(c.Pbar) <= best + tol_p + EPS]
    res.log.append(f"stage2: min P̄={best:.3f}; kept T={[c.T for c in res.cycles]}; "
                   + "; ".join(log))


def stage3_spread(inst: Instance, res: Model2Result, time_limit: float, verbose: bool,
                  g0: int) -> None:
    """For every remaining cycle: min sum_i k_i^2 (= variance at fixed total D) with
    k_i <= L^max* (convex MIQP). sum k^2 grows with |T|, so cycles are compared by the
    coefficient of variation of the loads; the smallest wins, ties -> shorter cycle."""
    t0 = time.time()
    bal = balanced(inst)
    best, log = None, []
    for c in res.cycles:
        m, x, k, _ = _base(inst, res.Pbar_given, c.T, f"m2_spread_T{c.T}", time_limit,
                           verbose, g0, D=c.D, P_star=res.P_star)
        for v in k.values():
            v.UB = c.L
        m.setObjective(gp.quicksum(v * v for v in k.values()), GRB.MINIMIZE)
        _start(x, c.X)
        m.optimize()
        X = _solution(x, inst.n, c.T)
        loads = X.sum(axis=1)
        cv = float(loads[bal].std() / loads[bal].mean())
        log.append(f"T={c.T}: sum k^2={m.ObjVal:.0f} cv={cv:.3f} "
                   f"loads {np.bincount(loads[bal]).tolist()}")
        if best is None or cv < best[0] - 1e-9:
            best = (cv, c, X, m.ObjVal, m.Status == GRB.OPTIMAL)
    res.cv, c, res.X, res.S, res.S_proven = best
    res.T, res.L_max, res.D = c.T, c.L, int(res.X.sum())
    res.loads = res.X.sum(axis=1)
    res.seconds["stage3"] = round(time.time() - t0)
    res.log.append(f"stage3: T={res.T} chosen (cv={res.cv:.3f}); " + "; ".join(log))


def _rest_windows(inst: Instance, res: Model2Result, alpha: Fraction, g0: int) -> dict[int, int]:
    """w_i(alpha) = max(g0, ceil(alpha |T| / k_i*))."""
    return {i: max(g0, math.ceil(alpha * res.T / int(res.loads[i])))
            for i in balanced(inst)}


def _fixed(inst: Instance, res: Model2Result, name: str, time_limit: float, verbose: bool,
           g0: int, alpha: Fraction | None):
    """Stage-1..3 optima fixed: loads k = k* (hence D) and, if given, windows w_i(alpha)."""
    m, x, k, _ = _base(inst, res.Pbar_given, res.T, name, time_limit, verbose, g0,
                       D=res.D, P_star=res.P_star)
    for i, v in k.items():
        v.LB = v.UB = int(res.loads[i])
    if alpha is not None:
        _windows(m, x, res.T, _rest_windows(inst, res, alpha, g0), "reg")
    return m, x


def stage4_regularity(inst: Instance, res: Model2Result, time_limit: float, verbose: bool,
                      g0: int) -> None:
    """Largest alpha such that every gap of i is >= alpha |T| / k_i*, loads fixed to k*.

    Feasibility only changes where alpha |T| / k crosses an integer, so alpha is searched
    by bisection over the sorted values g k / |T|.
    """
    t0 = time.time()
    T = res.T
    bal = balanced(inst)
    lo = relative_regularity(inst, res.X)          # attained by the Stage-3 schedule
    hi = min(Fraction((T // int(res.loads[i])) * int(res.loads[i]), T) for i in bal)
    levels = sorted({Fraction(g * k, T) for k in set(int(v) for v in res.loads[bal])
                     for g in range(1, T // k + 1)})
    cand = [a for a in levels if lo < a <= hi]
    best, log = res.X, [f"alpha={float(lo):.3f}: start"]
    a, b = 0, len(cand)                             # answer is lo or one of cand[:b]
    alpha = lo
    while a < b:
        mid = (a + b + 1) // 2
        trial = cand[mid - 1]
        m, x = _fixed(inst, res, f"m2_reg_{float(trial):.3f}", time_limit, verbose, g0, trial)
        m.Params.SolutionLimit = 1
        m.Params.MIPFocus = 1
        m.optimize()
        ok = True if m.SolCount else (False if m.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD)
                                       else None)
        log.append(f"alpha={float(trial):.3f}: {ok}")
        if ok is None:
            res.alpha_proven = False
        if ok:
            a, alpha, best = mid, trial, _solution(x, inst.n, T)
        else:
            b = mid - 1
    res.alpha, res.X = alpha, best
    res.seconds["stage4"] = round(time.time() - t0)
    res.log.append("stage4: " + " ".join(log))


def stage5_access(inst: Instance, res: Model2Result, time_limit: float, mip_gap: float,
                  verbose: bool, g0: int) -> None:
    t0 = time.time()
    T = res.T
    m, x = _fixed(inst, res, "m2_access", time_limit, verbose, g0, res.alpha)
    m.Params.MIPGap = mip_gap
    idx = [(i, int(j), t) for i, Ni in enumerate(inst.N) for j in Ni for t in range(T)]
    w = m.addVars(idx, lb=0.0, ub=1.0, name="w")
    m.addConstrs((gp.quicksum(w[i, j, t] for j in inst.N[i]) == 1
                  for i in range(inst.n) for t in range(T)), name="assign")
    m.addConstrs((w[i, j, t] <= x[j, t] for (i, j, t) in idx), name="open")
    m.setObjective(gp.quicksum(inst.dist[i, j] * w[i, j, t] for (i, j, t) in idx),
                   GRB.MINIMIZE)
    _start(x, res.X)
    m.optimize()
    res.seconds["stage5"] = round(time.time() - t0)
    if m.SolCount:
        res.X = _solution(x, inst.n, T)
        res.access = m.ObjVal / (inst.n * T)
        res.access_gap = m.MIPGap
    res.log.append(f"stage5: status={m.Status} gap={res.access_gap}")


def solve(inst: Instance, Pbar=None, *, P_star: int, P_once: int, factor: float = 3.0,
          tol: float = 1.0, tol_p: float = 0.0, g0: int = 2, t_load: float = 60,
          t_reg: float = 60, t_access: float = 300, mip_gap: float = 0.01,
          access: bool = True, verbose: bool = False) -> Model2Result:
    """Stages 1-5 of Model 2. Pbar=None: P̄ is chosen by Stage 2 (min total duties);
    otherwise P̄ is fixed and Stage 2 is skipped. The cycle length is always chosen."""
    res = Model2Result(None if Pbar is None else as_fraction(Pbar), P_star=P_star)
    cands = cycle_candidates(inst, res.Pbar_given, factor, P_once)
    stage1_max_load(inst, res, cands, tol, t_load, verbose, g0)
    if not res.cycles:
        return res
    if res.Pbar_given is None:
        stage2_min_duties(inst, res, tol_p, t_load, verbose, g0)
        if not res.cycles:
            return res
    stage3_spread(inst, res, t_load, verbose, g0)
    stage4_regularity(inst, res, t_reg, verbose, g0)
    if access:
        stage5_access(inst, res, t_access, mip_gap, verbose, g0)
    return res
