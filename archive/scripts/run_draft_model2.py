"""Solve Model 2 (burden-balanced), with P̄ chosen by the model and/or for given P̄.

Examples:
    python archive/scripts/run_draft_model2.py --regions "BALÇOVA,BALÇOVA 2,NARLIDERE" \
        --R 1.5 --name balcova                       # P̄ chosen by the model (min total duties)
    python archive/scripts/run_draft_model2.py --regions "BORNOVA 1,BORNOVA 2,BORNOVA 3,BORNOVA 4" \
        --R 2 --name bornova --P auto 4 5 6          # model's P̄ plus a sweep

--P takes "auto" (P̄ = output of Stage 2, min total duties), integers (fixed daily
count) or fractions such as 75/13 (P_t alternates between floor and ceil). Default: auto.
The cycle length is always chosen by the model.
Writes archive/results/draft_model2/<name>_R<R>/{meta.json, sweep.csv, real.json, schedule_P<label>.csv};
the decimal point of R is written as "p". sweep.csv is rewritten after every P̄.
"""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pharmacy.evaluate import evaluate  # noqa: E402
from pharmacy.instance import (ROOT, build_instance, load_real_schedule,  # noqa: E402
                               result_dir_name)
from archive.draft_models.draft_model1 import gap_upper_bound, min_cover, min_cover_containing  # noqa: E402
from archive.draft_models.draft_model2 import mean_load, solve  # noqa: E402


def _py(d: dict) -> dict:
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--regions", required=True, help="comma-separated İzmir duty regions")
    p.add_argument("--R", type=float, required=True, help="service radius in km")
    p.add_argument("--name", required=True)
    p.add_argument("--P", nargs="*", default=["auto"],
                   help='"auto" and/or average daily counts P̄ such as 6 or 75/13 (default auto)')
    p.add_argument("--factor", type=float, default=3.0,
                   help="longest cycle tried = factor * ceil(n/P̄), or factor * ceil(n/P^once) "
                        "for auto (default 3)")
    p.add_argument("--tol", type=float, default=1.0,
                   help="Stage 1 keeps the cycles whose F^max is within this many duties/year "
                        "of the best (default 1)")
    p.add_argument("--tol-p", type=float, default=0.0,
                   help="auto: Stage 2 keeps the cycles whose P̄ is within this of the best "
                        "(default 0)")
    p.add_argument("--g0", type=int, default=2,
                   help="minimum gap between two duties of a pharmacy (default 2: no "
                        "duties on consecutive days)")
    p.add_argument("--t-load", type=float, default=60, help="time limit per Stage-1/2/3 solve (s)")
    p.add_argument("--t-reg", type=float, default=60, help="time limit per Stage-4 feasibility solve (s)")
    p.add_argument("--t-access", type=float, default=300, help="time limit, Stage 5 (s)")
    p.add_argument("--no-access", action="store_true")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()

    regions = [r.strip() for r in a.regions.split(",")]
    inst = build_instance(regions, a.R, a.name)
    out = ROOT / "archive" / "results" / "draft_model2" / result_dir_name(a.name, a.R)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(
        {"name": a.name, "regions": regions, "R": a.R, "clean": True, "model": "draft_model2", "factor": a.factor,
         "tol": a.tol, "tol_p": a.tol_p, "g0": a.g0}, ensure_ascii=False, indent=2))

    min_N = gap_upper_bound(inst)
    print(f"{inst.name}: n={inst.n}, R={a.R} km, min|N_i|={min_N}, "
          f"always needed={inst.always_needed}")
    print(f"  F^max >= 1/min|N_i| = {365 / min_N:.1f} duties/year for every P̄; "
          f"equal loads need P̄ >= n/min|N_i| = {inst.n / min_N:.2f}")
    X_real, _, unmatched = load_real_schedule(inst)
    real = _py(evaluate(inst, X_real, cyclic=False))
    real["unmatched_rows"] = unmatched
    (out / "real.json").write_text(json.dumps(real, indent=2))

    P_star, _ = min_cover(inst)
    P_once = max(min_cover_containing(inst))
    Ps = [None if v.lower() == "auto" else Fraction(v) for v in a.P]
    print(f"P* = {P_star}, P^once = {P_once}; solving P̄ = "
          f"{['auto' if P is None else str(P) for P in Ps]}")

    rows = []
    for Pbar in Ps:
        label = "auto" if Pbar is None else str(Pbar)
        if Pbar is not None and (math.ceil(Pbar) < P_once or math.floor(Pbar) < P_star):
            print(f"P̄={Pbar}: needs ceil(P̄) >= P^once={P_once} and floor(P̄) >= P*={P_star}; skipped")
            continue
        r = solve(inst, Pbar, P_star=P_star, P_once=P_once, factor=a.factor, tol=a.tol,
                  tol_p=a.tol_p, g0=a.g0, t_load=a.t_load, t_reg=a.t_reg,
                  t_access=a.t_access, access=not a.no_access, verbose=a.verbose)
        print(f"P̄={label}: " + "\n   ".join(r.log), flush=True)
        if r.X is None or r.alpha is None:
            rows.append({"Pbar": label})
            continue
        ev = _py(evaluate(inst, r.X, cyclic=True))
        rows.append({"Pbar": label, "Pbar_value": round(float(r.Pbar), 3), "T": r.T, "D": r.D,
                     "P_star": P_star, "P_once": P_once,
                     "mu": round(mean_load(inst, r.D, r.T), 3),
                     "L_max": r.L_max, "F_max_per_year": round(r.F_max_per_year, 1),
                     "F_proven": r.F_proven, "D_proven": r.D_proven if Pbar is None else None,
                     "S_star": round(r.S), "S_proven": r.S_proven, "cv_star": round(r.cv, 3),
                     "alpha_star": round(float(r.alpha), 3), "alpha_proven": r.alpha_proven,
                     "stage5_mip_gap": r.access_gap,
                     **{f"{k}_seconds": v for k, v in r.seconds.items()}, **ev})
        sched = pd.DataFrame(r.X, columns=[f"d{t + 1}" for t in range(r.T)])
        sched.insert(0, "name", inst.pharmacies["name"])
        sched.insert(0, "pharmacy_id", inst.pharmacies["pharmacy_id"])
        sched.to_csv(out / f"schedule_P{label.replace('/', 'over')}.csv", index=False)
        pd.DataFrame(rows).to_csv(out / "sweep.csv", index=False)

    df = pd.DataFrame(rows)
    cols = [c for c in ["Pbar", "Pbar_value", "T", "L_max", "F_max_per_year",
                        "duties_per_year_min", "cv_star", "load_gini", "alpha_star", "G_min",
                        "access_mean_km", "stage5_mip_gap"] if c in df]
    print(df[cols].to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
