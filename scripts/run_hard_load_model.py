"""Solve the hard-load model (min worst-case, then total access distance under hard load
bounds) for one or more given cycle lengths.

Examples:
    python scripts/run_hard_load_model.py --regions "BALÇOVA,BALÇOVA 2,NARLIDERE" \
        --name balcova --T 52 --kmin 2 --Kmax 3
    python scripts/run_hard_load_model.py --regions "BORNOVA 1,BORNOVA 2,BORNOVA 3,BORNOVA 4" \
        --name bornova --T 39 --kmin 1 --Kmax 2 --g0 2 --Pmax 4

--kmin/--Kmax bound every pharmacy's duties per cycle, --g0 is the optional minimum rest
(default 1 = off), --Pmax the optional daily limit on on-duty pharmacies. --step is the
grid of distance levels in km for Stage 2 (default 0 = exact per-pharmacy levels).
--R is only a reference radius for reporting (uncovered pharmacy-days, maps) and for
comparison with the hard-coverage model; the model itself chooses the radius d*.
Writes results/hard_load_model/<name>_k<kmin>-<Kmax>[_g<g0>][_P<Pmax>]/{meta.json,
sweep.csv, real.json, schedule_T<T>.csv, schedule_T<T>.xlsx, cleaning.csv}.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pharmacy.evaluate import evaluate  # noqa: E402
from pharmacy.export import schedule_to_xlsx  # noqa: E402
from pharmacy.hard_load_model import solve  # noqa: E402
from pharmacy.instance import ROOT, build_instance, load_real_schedule  # noqa: E402


def _py(d: dict) -> dict:
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--regions", required=True, help="comma-separated İzmir duty regions")
    p.add_argument("--name", required=True)
    p.add_argument("--T", type=int, nargs="+", required=True, help="cycle length(s) in days")
    p.add_argument("--kmin", type=int, default=1, help="minimum duties per cycle (default 1)")
    p.add_argument("--Kmax", type=int, required=True, help="maximum duties per cycle")
    p.add_argument("--g0", type=int, default=1, help="minimum gap between duties (1 = off)")
    p.add_argument("--Pmax", type=int, default=None, help="daily limit on on-duty pharmacies")
    p.add_argument("--step", type=float, default=0.0,
                   help="Stage 2 distance-level grid in km (default 0 = exact)")
    p.add_argument("--R", type=float, default=1.5,
                   help="reference radius for reporting only (default 1.5 km)")
    p.add_argument("--feas-time-limit", type=float, default=60,
                   help="time limit per Stage 1 feasibility MIP (s, default 60)")
    p.add_argument("--time-limit", type=float, default=300,
                   help="Stage 2 time limit per cycle length (s, default 300)")
    p.add_argument("--gap", type=float, default=1e-4, help="Stage 2 relative MIP gap")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()

    regions = [r.strip() for r in a.regions.split(",")]
    inst = build_instance(regions, a.R, a.name)
    tag = f"{a.name}_k{a.kmin}-{a.Kmax}" + (f"_g{a.g0}" if a.g0 > 1 else "") \
        + (f"_P{a.Pmax}" if a.Pmax else "")
    out = ROOT / "results" / "hard_load_model" / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(
        {"name": a.name, "regions": regions, "R": a.R, "R_role": "reference only",
         "model": "hard_load_model", "clean": True, "kmin": a.kmin, "Kmax": a.Kmax,
         "g0": a.g0, "Pmax": a.Pmax, "step": a.step, "feas_time_limit": a.feas_time_limit,
         "time_limit": a.time_limit, "gap": a.gap},
        ensure_ascii=False, indent=2))
    inst.cleaning.to_csv(out / "cleaning.csv", index=False)
    print(f"{inst.name}: n={inst.n}, k in [{a.kmin}, {a.Kmax}], g0={a.g0}, Pmax={a.Pmax}")

    X_real, _, unmatched = load_real_schedule(inst)
    real = _py(evaluate(inst, X_real, cyclic=False))
    real["unmatched_rows"] = unmatched
    (out / "real.json").write_text(json.dumps(real, indent=2))

    rows = []
    for T in a.T:
        if math.gcd(T, 7) != 1:
            print(f"T={T}: multiple of 7, duties will not rotate through the weekdays")
        r = solve(inst, T, k_min=a.kmin, K_max=a.Kmax, g0=a.g0, P_max=a.Pmax, step=a.step,
                  feas_time_limit=a.feas_time_limit, time_limit=a.time_limit,
                  mip_gap=a.gap, verbose=a.verbose)
        print(f"T={T}: " + "\n   ".join(r.log), flush=True)
        if r.X is None:
            rows.append({"T": T})
            continue
        ev = _py(evaluate(inst, r.X, cyclic=True))
        rows.append({"T": T, "kmin": a.kmin, "Kmax": a.Kmax, "g0": a.g0, "Pmax": a.Pmax,
                     "d_lb": round(r.d_lb, 3), "d_star": round(r.d_star, 3),
                     "d_proven": r.d_proven, "stage1_mips": len(r.stage1_steps),
                     "levels": r.levels, "A": round(r.A, 2) if r.A is not None else None,
                     "A_bound": round(r.A_bound, 2) if r.A_bound is not None else None,
                     "A_proven": r.A_proven,
                     "mip_gap": round(r.mip_gap, 4) if r.mip_gap is not None else None,
                     "Pbar": round(float(r.X.sum()) / T, 3), "seconds": r.seconds,
                     "R_ref": a.R, **ev})
        sched = pd.DataFrame(r.X, columns=[f"d{t + 1}" for t in range(T)])
        sched.insert(0, "name", inst.pharmacies["name"])
        sched.insert(0, "pharmacy_id", inst.pharmacies["pharmacy_id"])
        sched.to_csv(out / f"schedule_T{T}.csv", index=False)
        schedule_to_xlsx(out / f"schedule_T{T}.csv")
        pd.DataFrame(rows).to_csv(out / "sweep.csv", index=False)

    df = pd.DataFrame(rows)
    cols = [c for c in ["T", "d_lb", "d_star", "d_proven", "A", "A_proven", "Pbar",
                        "load_min", "load_max", "load_cv", "access_mean_km",
                        "access_worst_km", "uncovered_pharmacy_days", "G_min", "seconds"]
            if c in df]
    print(df[cols].to_string(index=False))
    print(f"real schedule: P={real['P_mean']}, uncovered pharmacy-days at R={a.R}: "
          f"{real['uncovered_pharmacy_days']}, access {real['access_mean_km']} km")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
