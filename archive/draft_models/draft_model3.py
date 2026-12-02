"""Model 3: convex-burden cyclic duty model (sec:model3 in report/proposal_pharmacy.tex).

Same hard constraints as Model 2 (archive.draft_models.draft_model2): coverage, P_t = p + y_t (daily
counts differ by at most one), k_i >= 1, minimum rest g0. One equity objective replaces
Model 2's three load stages:

Stage 1  min sum_i k_i^2 over the cycle length, with the total D free   (eq:m3-f1)
Stage 2  max alpha (relative regularity), loads fixed to k*            (as Model 2, Stage 4)
Stage 3  min access distance                                            (as Model 2, Stage 5)

sum_i k_i^2 = |I| (mu^2 + sigma^2): it penalises the total burden (mu, the chamber's P̄)
and its spread (sigma) at once, and a duty added to a pharmacy with load k costs 2k+1, so
loaded pharmacies are expensive. It never rewards giving everyone more duties.

Cycles are compared by the root mean square of the yearly duty counts,
RMS = 365 * sqrt(sum_i k_i^2 / |I|) / |T|, which is sum k^2 normalised for |T|; the
shortest cycle within `tol` duties/year of the best is kept.

As in Model 2, P̄ can also be given (sweep / equal-P comparison); then D is fixed and
Stage 1 minimises the variance of the loads only.
"""

from __future__ import annotations

import math
import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from pharmacy.instance import Instance
from .draft_model1 import _solution, gap_upper_bound
from .draft_model2 import (EPS, Model2Result, _base, _start, as_fraction, balanced,
                     cycle_candidates, daily_counts, stage4_regularity, stage5_access)


def rms_per_year(S: float, nb: int, T: int) -> float:
    """Root mean square of the yearly duty counts 365 k_i / |T|."""
    return 365.0 * math.sqrt(S / nb) / T


def sq_lower_bound(inst: Instance, Pbar, T: int, P_star: int) -> float:
    """Lower bound on sum_i k_i^2 (pharmacies that are not always needed).

    Total of their loads: D_b = D - |T| * #always-needed, with D = ceil(P̄|T|) if P̄ is
    given, else D >= max(P*|T|, n). Some pharmacy has k >= L0 = ceil(|T| / min_i |N_i|)
    and every load is >= 1; sum k^2 is convex, so the rest is best spread evenly.
    """
    nb = len(balanced(inst))
    n_always = inst.n - nb
    D = daily_counts(Pbar, T)[2] if Pbar is not None else max(P_star * T, inst.n)
    Db = max(D - T * n_always, nb)
    L0 = max(1, math.ceil(T / gap_upper_bound(inst) - EPS))
    if L0 * nb <= Db:
        return Db * Db / nb
    rest = max(Db - L0, nb - 1)
    return L0 * L0 + rest * rest / (nb - 1)


def stage1_sum_squares(inst: Instance, res: Model2Result, cands_T: list[int], tol: float,
                       time_limit: float, verbose: bool, g0: int) -> None:
    """min sum_i k_i^2 per cycle (convex MIQP, D free unless P̄ is given); keep the
    shortest cycle whose RMS of yearly duties is within `tol` of the best.

    Cycles are visited in order of the RMS lower bound from sq_lower_bound; the search
    stops once that bound exceeds the best RMS found plus the tolerance.
    """
    t0 = time.time()
    nb = len(balanced(inst))
    order = sorted((rms_per_year(sq_lower_bound(inst, res.Pbar_given, T, res.P_star), nb, T), T)
                   for T in cands_T)
    found, best = {}, None
    for lb, T in order:
        if best is not None and lb > best + tol + EPS:
            break
        m, x, k, _ = _base(inst, res.Pbar_given, T, f"m3_sq_T{T}", time_limit, verbose, g0,
                           P_star=res.P_star)
        m.setObjective(gp.quicksum(v * v for v in k.values()), GRB.MINIMIZE)
        m.optimize()
        if m.Status not in (GRB.OPTIMAL, GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            res.S_proven = False
        if not m.SolCount:
            continue
        rms = rms_per_year(m.ObjVal, nb, T)
        found[T] = (rms, m.ObjVal, _solution(x, inst.n, T))
        best = rms if best is None else min(best, rms)
    res.seconds["stage1"] = round(time.time() - t0)
    if best is None:
        res.log.append(f"stage1: no feasible cycle among {len(order)} candidates")
        return
    T = min(T for T, (rms, _, _) in found.items() if rms <= best + tol + EPS)
    rms, res.S, res.X = found[T]
    bal = balanced(inst)
    loads = res.X.sum(axis=1)
    res.T, res.loads, res.D = T, loads, int(res.X.sum())
    res.L_max = int(loads[bal].max())
    res.cv = float(loads[bal].std() / loads[bal].mean())
    res.log.append(
        f"stage1: T={T}, sum k^2={res.S:.0f}, RMS {rms:.2f}/year (best {best:.2f}), "
        f"P̄={res.D / T:.3f}, loads {np.bincount(loads[bal]).tolist()} (count by load); "
        f"{len(found)} cycles solved of {len(order)}: "
        + " ".join(f"{T}:{v[0]:.2f}" for T, v in sorted(found.items())))


def solve(inst: Instance, Pbar=None, *, P_star: int, P_once: int, factor: float = 3.0,
          tol: float = 0.1, g0: int = 2, t_load: float = 60, t_reg: float = 60,
          t_access: float = 300, mip_gap: float = 0.01, access: bool = True,
          verbose: bool = False) -> Model2Result:
    """Stages 1-3 of Model 3. Pbar=None: the total number of duties is free (P̄ is an
    output); otherwise P̄ is fixed. The cycle length is always chosen."""
    res = Model2Result(None if Pbar is None else as_fraction(Pbar), P_star=P_star)
    cands = cycle_candidates(inst, res.Pbar_given, factor, P_once)
    stage1_sum_squares(inst, res, cands, tol, t_load, verbose, g0)
    if res.T is None:
        return res
    stage4_regularity(inst, res, t_reg, verbose, g0)      # Model 3, Stage 2
    if access:
        stage5_access(inst, res, t_access, mip_gap, verbose, g0)   # Model 3, Stage 3
    # Model 2's stage names -> Model 3's
    rename = {"stage4": "stage2", "stage5": "stage3"}
    res.seconds = {rename.get(k, k): v for k, v in res.seconds.items()}
    res.log = [next((new + line[len(old):] for old, new in rename.items()
                     if line.startswith(old + ":")), line) for line in res.log]
    return res
