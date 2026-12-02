"""Hard-coverage model: minimum sum of squared loads for a given cycle length (Section 3.1,
sec:hardcov in report/proposal_pharmacy.tex).

    min  sum_i k_i^2                                    (eq:hc-obj)
    s.t. k_i = sum_t x_it                               (eq:hc-load)
         sum_{j in N_i} x_jt >= 1   for all i, t        (eq:hc-cover)
         k_i >= k^min                                   (eq:hc-min)
         optional rest g0                               (eq:hc-rest)

A single convex MIQP per cycle length. The cycle length |T| is given, and the daily number
of on-duty pharmacies P_t is free (an output). Cycles of different length are compared by
the RMS of the yearly duty counts.

Always-needed pharmacies (N_i = {i}) are on duty every day; their load is fixed at |T|
and left out of the objective and of the reported load measures.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .instance import Instance


# --- helpers (formerly shared with the draft models, now archived) ------------------

def _model(name: str, time_limit: float | None, verbose: bool) -> gp.Model:
    m = gp.Model(name)
    m.Params.OutputFlag = int(verbose)
    if time_limit:
        m.Params.TimeLimit = time_limit
    return m


def _solution(x, n: int, T: int) -> np.ndarray:
    return np.array([[round(x[i, t].X) for t in range(T)] for i in range(n)], dtype=int)


def _windows(m: gp.Model, x, T: int, w: dict[int, int], name: str) -> None:
    """At most one duty of i in every (wrapping) window of w[i] days: all gaps >= w[i]."""
    for i, wi in w.items():
        wi = min(wi, T)
        if wi > 1:
            m.addConstrs((gp.quicksum(x[i, (t + s) % T] for s in range(wi)) <= 1
                          for t in range(T)), name=f"{name}[{i}]")


def balanced(inst: Instance) -> list[int]:
    """Pharmacies that are not always needed (their loads enter the objective)."""
    exempt = set(inst.always_needed)
    return [i for i in range(inst.n) if i not in exempt]


def min_cover(inst: Instance, verbose: bool = False) -> tuple[int, list[int]]:
    """P* and one minimum cover (static location set covering, eq:pstar)."""
    m = _model("pstar", None, verbose)
    u = m.addVars(inst.n, vtype=GRB.BINARY, name="u")
    m.addConstrs((gp.quicksum(u[j] for j in inst.N[i]) >= 1 for i in range(inst.n)), name="cover")
    m.setObjective(u.sum(), GRB.MINIMIZE)
    m.optimize()
    return round(m.ObjVal), [j for j in range(inst.n) if u[j].X > 0.5]


def gap_upper_bound(inst: Instance) -> int:
    """min_i |N_i| over pharmacies not covered by an always-needed pharmacy.

    If every gap is at least g, each pharmacy is on duty at most once in any window of g
    days, but pharmacy i needs an on-duty pharmacy in N_i on each of those g days, so
    |N_i| >= g.
    """
    always = set(inst.always_needed)
    sizes = [len(Ni) for Ni in inst.N if not always.intersection(Ni)]
    return min(sizes) if sizes else 10**9


# --- model ---------------------------------------------------------------------------


def rms_per_year(S: float, nb: int, T: int) -> float:
    """Root mean square of the yearly duty counts 365 k_i / |T| (sec:hardcov, remarks)."""
    return 365.0 * math.sqrt(S / nb) / T


@dataclass
class HardCoverageResult:
    T: int
    k_min: int
    g0: int
    S: float | None = None          # best sum_i k_i^2 found
    S_bound: float | None = None    # Gurobi's lower bound
    S_proven: bool = False
    mip_gap: float | None = None
    rms: float | None = None        # RMS of the yearly duty counts at S
    X: np.ndarray | None = None
    seconds: int = 0
    log: list[str] = field(default_factory=list)


def solve(inst: Instance, T: int, *, P_star: int, k_min: int = 1, g0: int = 1,
          time_limit: float = 300, mip_gap: float = 1e-4,
          verbose: bool = False) -> HardCoverageResult:
    """Solve the hard-coverage model for one given cycle length T. Gurobi stops at whichever of
    the MIP gap and the time limit is reached first."""
    res = HardCoverageResult(T, k_min, g0)
    t0 = time.time()
    m = _model(f"hard_coverage_T{T}", time_limit, verbose)
    m.Params.MIPGap = mip_gap
    x = m.addVars(inst.n, T, vtype=GRB.BINARY, name="x")
    m.addConstrs((gp.quicksum(x[j, t] for j in inst.N[i]) >= 1
                  for i in range(inst.n) for t in range(T)), name="cover")
    # Valid inequality: every day needs a cover of size >= P*.
    m.addConstrs((x.sum("*", t) >= P_star for t in range(T)), name="pstar")
    bal = balanced(inst)
    k_ub = T if g0 <= 1 else T // g0
    if k_min > k_ub:
        raise ValueError(f"k_min={k_min} > {k_ub} duties possible in T={T} with g0={g0}")
    k = m.addVars(bal, lb=k_min, ub=k_ub, vtype=GRB.INTEGER, name="k")
    m.addConstrs((k[i] == x.sum(i, "*") for i in bal), name="load")
    for i in inst.always_needed:
        for t in range(T):
            x[i, t].LB = 1
    if g0 >= 2:
        _windows(m, x, T, {i: g0 for i in bal}, "rest")
    # Rotational symmetry (any cyclic shift of a schedule is a schedule): some duty of
    # the pharmacy with the smallest N_i can be moved to day 1.
    i0 = min(range(inst.n), key=lambda i: len(inst.N[i]))
    x[i0, 0].LB = 1

    m.setObjective(gp.quicksum(v * v for v in k.values()), GRB.MINIMIZE)
    m.optimize()
    res.seconds = round(time.time() - t0)
    if not m.SolCount:
        res.log.append(f"no solution (status {m.Status})")
        return res
    res.S, res.S_bound = round(m.ObjVal), m.ObjBound
    res.S_proven = m.Status == GRB.OPTIMAL
    res.mip_gap = m.MIPGap
    res.X = _solution(x, inst.n, T)
    res.rms = rms_per_year(res.S, len(bal), T)
    loads = res.X.sum(axis=1)[bal]
    counts = res.X.sum(axis=0)
    res.log.append(
        f"sum k^2={res.S} (bound {res.S_bound:.1f}, gap {res.mip_gap:.4f}, "
        f"status {m.Status}), RMS {res.rms:.2f}/year, "
        f"P̄={counts.sum() / T:.3f}, P_t in [{counts.min()}, {counts.max()}], "
        f"loads {np.bincount(loads).tolist()} (count by load), {res.seconds}s")
    return res
