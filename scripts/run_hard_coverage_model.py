"""Solve the hard-coverage model (min sum of squared loads) for one or more given cycle lengths.

Examples:
    python scripts/run_hard_coverage_model.py --regions "BALÇOVA,BALÇOVA 2,NARLIDERE" \
        --R 1.5 --name balcova --T 26 39 52
    python scripts/run_hard_coverage_model.py --regions "BORNOVA 1,BORNOVA 2,BORNOVA 3,BORNOVA 4" \
        --R 2 --name bornova --T 55 365 --g0 2

--T is the cycle length (given, not searched); several values are solved one after the
other and compared by the RMS of the yearly duty counts. --kmin is the minimum number of
duties of every pharmacy per cycle (default 1), --g0 the optional minimum rest between two
duties of a pharmacy (default 1 = off; 2 forbids duties on consecutive days).
Writes results/hard_coverage_model/<name>_R<R>_kmin<kmin>/{meta.json, sweep.csv, real.json,
schedule_T<T>.csv, schedule_T<T>.xlsx, cleaning.csv}; the decimal point of R is written as "p" (balcova_R1p5_kmin1). sweep.csv is rewritten after every |T|.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pharmacy.hard_coverage_model import gap_upper_bound, min_cover, solve  # noqa: E402
from pharmacy.evaluate import evaluate  # noqa: E402
from pharmacy.export import schedule_to_xlsx  # noqa: E402
from pharmacy.instance import (ROOT, build_instance, load_real_schedule,  # noqa: E402
                               result_dir_name)


def _py(d: dict) -> dict:
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--regions", required=True, help="comma-separated İzmir duty regions")
    p.add_argument("--R", type=float, required=True, help="service radius in km")
    p.add_argument("--name", required=True)
    p.add_argument("--T", type=int, nargs="+", required=True, help="cycle length(s) in days")
    p.add_argument("--kmin", type=int, default=1,
                   help="minimum duties of every pharmacy per cycle (default 1)")
    p.add_argument("--g0", type=int, default=1,
                   help="minimum gap between two duties of a pharmacy (default 1 = no rest "
                        "rule; 2 = no duties on consecutive days)")
    p.add_argument("--time-limit", type=float, default=300,
                   help="time limit per cycle length (s, default 300)")
    p.add_argument("--gap", type=float, default=1e-4,
                   help="relative MIP gap (default 1e-4 = Gurobi's default); the solve stops "
                        "at whichever of gap or time limit is reached first")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()

    regions = [r.strip() for r in a.regions.split(",")]
    inst = build_instance(regions, a.R, a.name)
    out = ROOT / "results" / "hard_coverage_model" / f"{result_dir_name(a.name, a.R)}_kmin{a.kmin}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(
        {"name": a.name, "regions": regions, "R": a.R, "model": "hard_coverage_model",
         "clean": True, "kmin": a.kmin,
         "g0": a.g0, "time_limit": a.time_limit, "gap": a.gap},
        ensure_ascii=False, indent=2))

    inst.cleaning.to_csv(out / "cleaning.csv", index=False)
    print(f"cleaning: {inst.cleaning['action'].value_counts().to_dict()} (-> cleaning.csv)")

    P_star, _ = min_cover(inst)
    min_N = gap_upper_bound(inst)
    print(f"{inst.name}: n={inst.n}, R={a.R} km, P*={P_star}, min|N_i|={min_N}, "
          f"always needed={inst.always_needed}; n/P* = {inst.n / P_star:.1f} days")
    X_real, _, unmatched = load_real_schedule(inst)
    real = _py(evaluate(inst, X_real, cyclic=False))
    real["unmatched_rows"] = unmatched
    (out / "real.json").write_text(json.dumps(real, indent=2))

    rows = []
    for T in a.T:
        if math.gcd(T, 7) != 1:
            print(f"T={T}: multiple of 7, duties will not rotate through the weekdays")
        r = solve(inst, T, P_star=P_star, k_min=a.kmin, g0=a.g0, time_limit=a.time_limit,
                  mip_gap=a.gap, verbose=a.verbose)
        print(f"T={T}: " + "\n   ".join(r.log), flush=True)
        if r.X is None:
            rows.append({"T": T})
            continue
        ev = _py(evaluate(inst, r.X, cyclic=True))
        rows.append({"T": T, "kmin": a.kmin, "g0": a.g0, "P_star": P_star,
                     "Pbar": round(float(r.X.sum()) / T, 3),
                     "S_star": r.S, "S_bound": round(r.S_bound, 1), "S_proven": r.S_proven,
                     "mip_gap": round(r.mip_gap, 4), "rms_per_year": round(r.rms, 2),
                     "seconds": r.seconds, **ev})
        sched = pd.DataFrame(r.X, columns=[f"d{t + 1}" for t in range(T)])
        sched.insert(0, "name", inst.pharmacies["name"])
        sched.insert(0, "pharmacy_id", inst.pharmacies["pharmacy_id"])
        sched.to_csv(out / f"schedule_T{T}.csv", index=False)
        schedule_to_xlsx(out / f"schedule_T{T}.csv")
        pd.DataFrame(rows).to_csv(out / "sweep.csv", index=False)

    df = pd.DataFrame(rows)
    cols = [c for c in ["T", "Pbar", "P_min", "P_max", "S_star", "S_proven", "rms_per_year",
                        "duties_per_year_min", "duties_per_year_max", "load_cv", "G_min",
                        "alpha_rel", "access_mean_km", "mip_gap", "seconds"] if c in df]
    print(df[cols].to_string(index=False))
    print(f"real schedule: P={real['P_mean']}, uncovered pharmacy-days at R={a.R}: "
          f"{real['uncovered_pharmacy_days']}, access {real['access_mean_km']} km")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
