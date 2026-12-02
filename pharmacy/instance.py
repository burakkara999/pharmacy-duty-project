"""Problem instances: pharmacies, distances, neighbourhoods N_i, and the real schedule.

Notation follows Section 3 of report/proposal_pharmacy.tex.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
EARTH_KM = 6371.0


def haversine_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Great-circle distances in km between all pairs of points (symmetric)."""
    la, lo = np.radians(lat)[:, None], np.radians(lon)[:, None]
    h = (np.sin((la.T - la) / 2) ** 2
         + np.cos(la) * np.cos(la.T) * np.sin((lo.T - lo) / 2) ** 2)
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


@dataclass
class Instance:
    name: str
    pharmacies: pd.DataFrame          # one row per i, index 0..n-1
    dist: np.ndarray                  # d_ij in km
    R: float                          # service radius in km
    N: list[list[int]] = field(init=False)   # N_i, sorted by distance (i first)
    dropped: pd.DataFrame = field(default_factory=pd.DataFrame)
    cleaning: pd.DataFrame = field(default_factory=pd.DataFrame)   # see clean_pharmacies

    def __post_init__(self) -> None:
        self.N = [list(np.argsort(row, kind="stable")[: int((row <= self.R).sum())])
                  for row in self.dist]

    @property
    def n(self) -> int:
        return len(self.pharmacies)

    @property
    def always_needed(self) -> list[int]:
        """Pharmacies with N_i = {i}: on duty every day, exempt from the gap constraints."""
        return [i for i, Ni in enumerate(self.N) if len(Ni) == 1]


def result_dir_name(name: str, R: float) -> str:
    """Results folder name, e.g. ("bornova", 1.5) -> "bornova_R1p5" (no dots in paths)."""
    return f"{name}_R{R:g}".replace(".", "p")


def latest_pharmacy_file() -> Path:
    files = sorted(RAW.glob("izmir_pharmacies_*.csv"))
    if not files:
        raise FileNotFoundError("run scripts/fetch_izmir_data.py pharmacies first")
    return files[-1]


PLACEHOLDER = (38.0, 27.0)     # coordinates the city API gives when geocoding failed
SAME_PLACE_KM = 0.1            # same normalised name within this distance: one pharmacy
SAME_DOOR_KM = 0.03            # same door number within this distance: one shop
_ASCII = str.maketrans("İIŞĞÜÖÇışğüöç", "IISGUOCisguoc")


def _door(address: str) -> str:
    """Last house-number token of an address, e.g. 'MİTHATPAŞA CAD. NO:291/B' -> '291B'."""
    s = re.sub(r"\(.*?\)", " ", str(address).upper().translate(_ASCII))
    toks = re.findall(r"\d+(?:\s*[/-]\s*[0-9A-Z]+)*", s)
    return re.sub(r"[\s/-]", "", toks[-1]) if toks else ""


def clean_pharmacies(df: pd.DataFrame, duty: pd.DataFrame | None
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean the city's pharmacy list (whole province) against the chamber's duty list.

    The city API carries stale records: an older batch (name without "ECZANESİ", 7-digit
    phone, mixed-case address) that never appears in the duty list, the same pharmacy
    under several ids, old names of renamed pharmacies, placeholder coordinates, and
    regions the chamber does not use (İNCİRALTI). In order:

    1. placeholder/missing coordinates are taken from the duty list (same name and
       region); records still without coordinates are dropped;
    2. a record is "on duty" if a duty row has its normalised name within 300 m (the
       rule of ``load_real_schedule``); its region is set to the chamber's region;
    3. old-batch records that are never on duty are dropped;
    4. records with the same normalised name within ``SAME_PLACE_KM`` are one pharmacy:
       the one with the most duty days is kept (then the newer format, then lowest id);
    5. records with the same door number within ``SAME_DOOR_KM`` but different names are
       one shop under an old and a new name if exactly one of them is on duty: the
       others are dropped. Neighbouring shops (285/1A, 285/1B) are kept.

    Returns the cleaned list and a log with one row per change.
    """
    df = df.copy().reset_index(drop=True)
    df["region"] = df["region"].str.strip()
    df["nn"] = df["name"].map(_norm)
    log: list[dict] = []

    def note(i, action, detail="", region_from=None):
        log.append({"action": action, "pharmacy_id": df.at[i, "pharmacy_id"],
                    "name": df.at[i, "name"], "region": df.at[i, "region"],
                    "region_from": region_from or df.at[i, "region"], "detail": detail})

    # 1. coordinates
    ph_lat, ph_lon = PLACEHOLDER
    bad = (df["lat"].isna() | df["lon"].isna()
           | (np.isclose(df["lat"], ph_lat) & np.isclose(df["lon"], ph_lon)))
    if duty is not None:
        duty = duty.assign(nn=duty["name"].map(_norm), region=duty["region"].str.strip())
        for i in np.where(bad)[0]:
            m = duty[(duty["nn"] == df.at[i, "nn"]) & (duty["region"] == df.at[i, "region"])]
            if len(m):
                df.loc[i, ["lat", "lon"]] = m[["lat", "lon"]].mode().iloc[0].to_numpy()
                bad[i] = False
                note(i, "coords_from_duty_list", f"{df.at[i, 'lat']:.5f}, {df.at[i, 'lon']:.5f}")
    for i in np.where(bad)[0]:
        note(i, "dropped_no_coords")
    df = df[~bad].reset_index(drop=True)

    # 2. duty days and the chamber's region
    df["duty_days"] = 0
    if duty is not None:
        by_name = {k: g for k, g in duty.groupby("nn")}
        for i in range(len(df)):
            m = by_name.get(df.at[i, "nn"])
            if m is None:
                continue
            d = haversine_matrix(np.r_[df.at[i, "lat"], m["lat"].to_numpy()],
                                 np.r_[df.at[i, "lon"], m["lon"].to_numpy()])[0, 1:]
            m = m[d <= 0.3]
            if not len(m):
                continue
            df.at[i, "duty_days"] = m["date"].nunique()
            reg = m["region"].mode().iloc[0]
            if reg != df.at[i, "region"]:
                old = df.at[i, "region"]
                df.at[i, "region"] = reg
                note(i, "region_from_duty_list", f"{old} -> {reg}", region_from=old)

    # 3. old batch, never on duty
    df["modern"] = df["name"].str.contains("ECZANES", na=False)
    legacy = ~df["modern"] & (df["duty_days"] == 0)
    for i in np.where(legacy)[0]:
        note(i, "dropped_old_record", "old-format record, never on duty")
    df = df[~legacy].reset_index(drop=True)

    D = haversine_matrix(df["lat"].to_numpy(), df["lon"].to_numpy())
    rank = sorted(range(len(df)), key=lambda i: (-df.at[i, "duty_days"], not df.at[i, "modern"],
                                                 int(df.at[i, "pharmacy_id"])))
    pos = {i: r for r, i in enumerate(rank)}

    # 4. same name, same place (single linkage)
    parent = list(range(len(df)))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for _, g in df.groupby("nn"):
        idx = g.index.to_numpy()
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if D[idx[a], idx[b]] <= SAME_PLACE_KM:
                    parent[root(idx[a])] = root(idx[b])
    drop = set()
    clusters: dict[int, list[int]] = {}
    for i in range(len(df)):
        clusters.setdefault(root(i), []).append(i)
    for members in clusters.values():
        if len(members) > 1:
            keep = min(members, key=pos.get)
            for i in members:
                if i != keep:
                    drop.add(i)
                    note(i, "dropped_duplicate", f"same pharmacy as id {df.at[keep, 'pharmacy_id']}")

    # 5. same door, different name: old name of a renamed shop
    door = df["address"].map(_door).to_numpy()
    for a, b in zip(*np.where(np.triu(D <= SAME_DOOR_KM, 1))):
        if a in drop or b in drop or not door[a] or door[a] != door[b] or df.at[a, "nn"] == df.at[b, "nn"]:
            continue
        on_a, on_b = df.at[a, "duty_days"] > 0, df.at[b, "duty_days"] > 0
        if on_a != on_b:
            old, new = (b, a) if on_a else (a, b)
            drop.add(old)
            note(old, "dropped_old_name", f"same shop (door {door[old]}) as on-duty "
                                          f"{df.at[new, 'name']} (id {df.at[new, 'pharmacy_id']})")
    df = df.drop(index=sorted(drop)).reset_index(drop=True)
    cols = ["action", "pharmacy_id", "name", "region", "region_from", "detail"]
    return df.drop(columns=["nn", "modern"]), pd.DataFrame(log, columns=cols)


def build_instance(regions: list[str], R: float, name: str | None = None,
                   outlier_km: float = 6.0, path: Path | None = None,
                   clean: bool = True, duty_path: Path | None = None) -> Instance:
    """Pharmacies of the given İzmir duty regions.

    With ``clean`` (default) the city's list is first cleaned against the duty list
    (``clean_pharmacies``; changes touching these regions in ``Instance.cleaning``).
    ``clean=False`` gives the raw list, which result folders written before the cleaning
    (meta.json without ``"clean": true``) were solved on.
    Pharmacies farther than ``outlier_km`` from the cluster's median location are
    treated as geocoding errors and dropped (reported in ``Instance.dropped``).
    """
    df = pd.read_csv(path or latest_pharmacy_file(), dtype={"pharmacy_id": str})
    df["region"] = df["region"].str.strip()
    cleaning = pd.DataFrame()
    if clean:
        dp = duty_path or RAW / "izmir_duty.csv"
        duty = pd.read_csv(dp) if dp.exists() else None
        df, log = clean_pharmacies(df, duty)
        cleaning = log[log["region"].isin(regions) | log["region_from"].isin(regions)]
    df = df[df["region"].isin(regions) & df["lat"].notna() & df["lon"].notna()]
    missing = set(regions) - set(df["region"])
    if missing:
        raise ValueError(f"unknown regions: {sorted(missing)}")
    centre = haversine_matrix(
        np.r_[df["lat"].median(), df["lat"].to_numpy()],
        np.r_[df["lon"].median(), df["lon"].to_numpy()])[0, 1:]
    keep = centre <= outlier_km
    ph = df[keep].reset_index(drop=True)
    dist = haversine_matrix(ph["lat"].to_numpy(), ph["lon"].to_numpy())
    return Instance(name or "+".join(regions), ph, dist, R, dropped=df[~keep],
                    cleaning=cleaning.reset_index(drop=True))


_norm_re = re.compile(r"[^A-ZÇĞİÖŞÜ0-9]")


def _norm(s: str) -> str:
    return _norm_re.sub("", str(s).upper().replace("ECZANESİ", ""))


def load_real_schedule(inst: Instance, path: Path | None = None
                       ) -> tuple[np.ndarray, list[str], int]:
    """Real duty schedule restricted to the instance's pharmacies.

    Returns ``(X, days, n_unmatched)`` where ``X[i, t] = 1`` if pharmacy i was on duty
    on ``days[t]``. A duty row is matched to an instance pharmacy by normalised name
    within 300 m, or by location alone within 50 m. Rows of the instance's regions that
    cannot be matched (e.g. a dropped outlier) are counted in ``n_unmatched``.
    """
    duty = pd.read_csv(path or RAW / "izmir_duty.csv")
    days = sorted(duty["date"].unique())
    day_idx = {d: t for t, d in enumerate(days)}
    ph = inst.pharmacies
    names = ph["name"].map(_norm).to_numpy()
    regions = set(ph["region"])
    X = np.zeros((inst.n, len(days)), dtype=int)
    unmatched = 0
    for r in duty.itertuples():
        d = haversine_matrix(np.r_[r.lat, ph["lat"].to_numpy()],
                             np.r_[r.lon, ph["lon"].to_numpy()])[0, 1:]
        same = names == _norm(r.name)
        cand = np.where(same & (d <= 0.3))[0]
        if not len(cand):
            cand = np.where(d <= 0.05)[0]
        if len(cand):
            X[cand[np.argmin(d[cand])], day_idx[r.date]] = 1
        elif r.region.strip() in regions:
            unmatched += 1
    return X, days, unmatched
