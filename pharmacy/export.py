"""Excel copy of a schedule CSV (schedule_*.csv -> schedule_*.xlsx), written by run_hard_coverage_model.py.

Two sheets:
* "Çizelge": one row per pharmacy, one column per cycle day (1 = on duty, highlighted),
  plus the pharmacy's number of duties per cycle; header and names are frozen.
* "Günlere göre": one row per day with the number and the names of the on-duty pharmacies.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ON_DUTY = PatternFill("solid", start_color="2A78D6", end_color="2A78D6")
HEADER = Font(bold=True)


def schedule_to_xlsx(csv_path: Path, xlsx_path: Path | None = None) -> Path:
    df = pd.read_csv(csv_path, dtype={"pharmacy_id": str})
    days = [c for c in df.columns if c.startswith("d") and c[1:].isdigit()]
    sched = df[["pharmacy_id", "name"]].copy()
    sched["nöbet sayısı"] = df[days].sum(axis=1)
    sched = pd.concat([sched, df[days].rename(columns=lambda c: int(c[1:]))], axis=1)

    by_day = pd.DataFrame({
        "gün": [int(c[1:]) for c in days],
        "nöbetçi sayısı": [int(df[c].sum()) for c in days],
        "nöbetçi eczaneler": [", ".join(df.loc[df[c] == 1, "name"]) for c in days],
    })

    out = xlsx_path or csv_path.with_suffix(".xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        sched.to_excel(xw, sheet_name="Çizelge", index=False)
        by_day.to_excel(xw, sheet_name="Günlere göre", index=False)

        ws = xw.sheets["Çizelge"]
        ws.freeze_panes = "D2"
        ws.column_dimensions["A"].width = 12
        ws.column_dimensions["B"].width = 34
        ws.column_dimensions["C"].width = 12
        for j in range(4, 4 + len(days)):
            ws.column_dimensions[get_column_letter(j)].width = 4
        for cell in ws[1]:
            cell.font = HEADER
            cell.alignment = Alignment(horizontal="center")
        if days:
            rng = f"D2:{get_column_letter(3 + len(days))}{len(sched) + 1}"
            ws.conditional_formatting.add(
                rng, CellIsRule(operator="equal", formula=["1"], fill=ON_DUTY,
                                font=Font(color="FFFFFF", bold=True)))

        ws = xw.sheets["Günlere göre"]
        ws.freeze_panes = "A2"
        ws.column_dimensions["A"].width = 6
        ws.column_dimensions["B"].width = 15
        ws.column_dimensions["C"].width = 120
        for cell in ws[1]:
            cell.font = HEADER
    return out
