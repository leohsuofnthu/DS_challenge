"""Parsing, cleaning and data-trap fixes for the two STM open-data files.

The two raw files are named ``.xls`` but are plain-text CSVs (Trap 1 / Trap 6).
Every fix below is tagged with the trap number used in the README data audit.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
INCIDENTS_FILE = DATA_DIR / "incidents_metro_20260707.xls"
KM_FILE = DATA_DIR / "kilometrage_metro_planifie_20260707.xls"

# Trap 4: duration is one of 8 ordered text bins, not a number.
DURATION_BINS = [
    "02 min et moins", "03 à 04 min", "05 à 09 min", "10 à 14 min",
    "15 à 19 min", "20 à 24 min", "25 à 29 min", "30 min et plus",
]
DURATION_ORD = {b: i for i, b in enumerate(DURATION_BINS)}
MAJOR_10_ORD = 3   # '10 à 14 min' and above  -> primary target
MAJOR_5_ORD = 2    # '05 à 09 min' and above  -> industry-benchmark sensitivity target

LINE_NAMES = {"1": "Verte", "2": "Orange", "4": "Jaune", "5": "Bleue"}
SINGLE_LINES = ["Verte", "Orange", "Bleue", "Jaune"]
MATERIEL_MAP = {"73": "MR-73", "10": "MPM-10", "Non affecté": "Autre/NA"}

# Window where both files overlap (Trap 7).
KM_WINDOW = (pd.Period("2019-01", "M"), pd.Period("2023-09", "M"))

# Fields assigned AFTER the incident (post-hoc) -> never used as predictors.
POST_HOC_COLS = [
    "cause_primaire", "cause_secondaire", "heure_reprise",
    "evacuation", "dommage_materiel", "urgence_metro",
]


def clean_ligne(raw) -> tuple[str, str | None]:
    """Standardise the dirty ``Ligne`` field (Trap 3).

    Returns ``(ligne_clean, ligne_set)``:
      * ligne_clean in {Verte, Orange, Jaune, Bleue, Multi-ligne, Inconnue}
      * ligne_set   canonical sorted set of line numbers, e.g. ``'1+2'`` for both
        ``'Ligne 1, 2'`` and ``'Ligne 2, 1'``.

    ``'02-avr'`` is an Excel artefact: the original text ``'2-4'`` was read as the date
    2 April. It is a multi-line incident whose exact set cannot be recovered.
    """
    if pd.isna(raw) or str(raw).strip() in {"Non affecté", "#"}:
        return "Inconnue", None
    s = str(raw).strip()
    if s == "02-avr":
        return "Multi-ligne", None
    m = re.fullmatch(r"Ligne (\d(?:\s*,\s*\d)*)", s)
    if m:
        nums = sorted({n.strip() for n in m.group(1).split(",")})
        return ("Multi-ligne" if len(nums) > 1 else LINE_NAMES[nums[0]]), "+".join(nums)
    name = s.replace("Ligne ", "").strip().capitalize()
    if name in SINGLE_LINES:
        return name, {v: k for k, v in LINE_NAMES.items()}[name]
    return "Inconnue", None


def load_incidents_raw(path: Path = INCIDENTS_FILE) -> pd.DataFrame:
    """Read the incidents file: ';'-separated, UTF-8 BOM, '#' means missing (Trap 1, 3)."""
    return pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype=str,
                       na_values=["#"], keep_default_na=False)


def clean_incidents(raw: pd.DataFrame) -> pd.DataFrame:
    """Return all incidents (Train and Station) with typed, standardised columns."""
    r = raw.replace({"": np.nan})

    # Time: hours run past midnight (24:xx, 25:xx = service day) and the format drifts
    # between 'HH:MM' and 'HH:MM:SS'. 'Jour calendaire' is already the real calendar
    # date, so hour % 24 on that date gives the true timestamp.
    t = r["Heure de l'incident"].str.extract(r"^(\d+):(\d+)").astype(int)
    hour = t[0] % 24
    ts = (pd.to_datetime(r["Jour calendaire"]) + pd.to_timedelta(hour, unit="h")
          + pd.to_timedelta(t[1], unit="m"))

    lig = r["Ligne"].map(clean_ligne)
    dur_ord = r["Incident en minutes"].map(DURATION_ORD)
    if dur_ord.isna().any():
        raise ValueError("Unknown duration bin: "
                         f"{r.loc[dur_ord.isna(), 'Incident en minutes'].unique()}")

    out = pd.DataFrame({
        "incident_id": r["Numero d'incident"],
        "incident_type": r["Type d'incident"],
        "ts": ts,
        "date": ts.dt.normalize(),
        "year_month": ts.dt.to_period("M"),
        "hour_raw": t[0],
        "time_has_seconds": r["Heure de l'incident"].str.len() > 5,
        "ligne_raw": r["Ligne"],
        "ligne_clean": lig.str[0],
        "ligne_set": lig.str[1],
        "symptome": r["Symptome"].fillna("Inconnu"),
        "type_materiel": r["Type de matériel"].map(MATERIEL_MAP).fillna("Autre/NA"),
        "station": r["Code de lieu"].fillna("Inconnu"),
        "kfs": r["KFS"].astype(int),
        "porte": r["Porte"].astype(int),
        "cat": r["CAT"].astype(int),
        "duration_bin": r["Incident en minutes"],
        "duration_ord": dur_ord.astype(int),
        # post-hoc fields: kept ONLY for the data audit, excluded from features
        "cause_primaire": r["Cause primaire"],
        "cause_secondaire": r["Cause secondaire"],
        "heure_reprise": r["Heure de reprise"],
        "evacuation": r["Évacuation"],
        "dommage_materiel": r["Dommage matériel"].astype(int),
        "urgence_metro": r["Urgence métro"].astype(int),
    })
    out["major_10"] = (out["duration_ord"] >= MAJOR_10_ORD).astype(int)
    out["major_5"] = (out["duration_ord"] >= MAJOR_5_ORD).astype(int)
    return out.sort_values(["ts", "incident_id"]).reset_index(drop=True)


def load_train_incidents() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return ``(raw, all_incidents, train_incidents)``.

    Trap 2: Station ('S') incidents do not affect metro service and use different
    start/end definitions, so modelling is restricted to Train ('T') incidents.
    """
    raw = load_incidents_raw()
    allinc = clean_incidents(raw)
    return raw, allinc, allinc[allinc["incident_type"] == "T"].reset_index(drop=True)


def _read_km_raw(path: Path = KM_FILE) -> pd.DataFrame:
    k = pd.read_csv(path, sep=",", dtype=str, encoding="utf-8-sig")
    k["km"] = k["KM planifié"].str.replace(",", ".", regex=False).astype(float)  # Trap 6
    k["ligne_clean"] = k["Ligne"].str.replace("Ligne ", "", regex=False).str.capitalize()
    k["year_month"] = pd.PeriodIndex(k["Année civile/mois"], freq="M")
    return k


def load_planned_km(path: Path = KM_FILE) -> pd.DataFrame:
    """Planned KM aggregated to ONE row per line x month.

    The raw file has several rows per (line, calendar day) (one per run/``Tournée``),
    including 1,536 rows with ``km == 0``. Joining incidents to the raw rows on
    (date, line) would fan-out and double-count incidents, so we always aggregate first
    and join on the aggregated key. The assert below guards the key.
    """
    out = _read_km_raw(path).groupby(["ligne_clean", "year_month"], as_index=False)["km"].sum()
    assert not out.duplicated(["ligne_clean", "year_month"]).any()
    return out


def _clock_minutes(s: pd.Series) -> pd.Series:
    p = s.str.extract(r"^(\d+):(\d+)").astype(float)
    return p[0] * 60 + p[1]


def audit_summary(raw: pd.DataFrame, allinc: pd.DataFrame, km: pd.DataFrame) -> dict:
    """Counts quoted in the README data-audit section (one entry per trap)."""
    t = allinc[allinc["incident_type"] == "T"]
    s_inc = allinc[allinc["incident_type"] == "S"]
    raw_t = raw[raw["Type d'incident"] == "T"]
    monthly = t.groupby("year_month").size()
    kr = _read_km_raw()
    days = (KM_WINDOW[1].end_time.normalize() - KM_WINDOW[0].start_time).days + 1
    multi, single = t[t["ligne_clean"] == "Multi-ligne"], t[t["ligne_clean"].isin(SINGLE_LINES)]
    # naive end-start difference vs the published duration bin (Trap 4 cross-check)
    diff = _clock_minutes(raw_t["Heure de reprise"]) - _clock_minutes(raw_t["Heure de l'incident"])
    le2 = raw_t["Incident en minutes"] == "02 min et moins"
    odd_place = t["station"].str.contains(r"/|Garage|Atelier|Tunnel", case=False, regex=True)
    return {
        "station_S_share_le2min": float((s_inc["duration_ord"] == 0).mean()),
        "km_raw_rows_per_line": int(len(kr) // kr["ligne_clean"].nunique()),
        "km_calendar_days_in_window": int(days),
        "km_zero_rows": int((kr["km"] == 0).sum()),
        "km_duplicate_line_day_rows": int(kr.duplicated(["Ligne", "Jour calendaire"]).sum()),
        "km_duplicate_line_day_rows_after_dropping_zero": int(
            kr[kr["km"] > 0].duplicated(["Ligne", "Jour calendaire"]).sum()),
        "multiline_n_T": int(len(multi)),
        "multiline_major10_rate": float(multi["major_10"].mean()),
        "singleline_major10_rate": float(single["major_10"].mean()),
        "multiline_rate_ratio": float(multi["major_10"].mean() / single["major_10"].mean()),
        "missing_start_time_T": int(raw_t["Heure de l'incident"].isna().sum()),
        "missing_end_time_T": int(raw_t["Heure de reprise"].isna().sum()),
        "le2min_bin_rows_with_clock_diff_gt_2": int((diff[le2].abs() > 2).sum()),
        "le2min_bin_max_clock_diff_min": float(diff[le2].max()),
        "code_lieu_distinct_T": int(t["station"].nunique()),
        "code_lieu_distinct_S": int(s_inc["station"].nunique()),
        "code_lieu_tunnel_garage_atelier_distinct_T": int(t.loc[odd_place, "station"].nunique()),
        # date fields disagree because of the service-day vs calendar-day convention;
        # we use 'Jour calendaire' only (ts is built from it).
        "year_field_vs_calendar_mismatch_T": int(
            (raw_t["Année civile"].astype(int) != pd.to_datetime(raw_t["Jour calendaire"]).dt.year).sum()),
        "month_field_vs_calendar_mismatch_T": int(
            (raw_t["Mois calendrier"].astype(int) != pd.to_datetime(raw_t["Jour calendaire"]).dt.month).sum()),
        "night_02_to_05h_rows_T": int(t["ts"].dt.hour.between(2, 4).sum()),
        "night_02_to_05h_major10_rate": float(t.loc[t["ts"].dt.hour.between(2, 4), "major_10"].mean()),
        # Porte flag vs Porte de voiture (door number) contradict each other
        "porte0_but_door_number_filled": int(((raw_t["Porte"] == "0") & raw_t["Porte de voiture"].notna()).sum()),
        "porte1_but_no_door_number": int(((raw_t["Porte"] == "1") & raw_t["Porte de voiture"].isna()).sum()),
        # why post-hoc fields are excluded: major-incident rate when the flag is set
        "posthoc_major10_rate_when_set": {
            "urgence_metro=1": float(t.loc[t["urgence_metro"] == 1, "major_10"].mean()),
            "evacuation!=#": float(t.loc[t["evacuation"].notna(), "major_10"].mean()),
            "dommage_materiel=1": float(t.loc[t["dommage_materiel"] == 1, "major_10"].mean())},
        "early_flag_major10_rate_1_vs_0": {
            c: [float(t.loc[t[c] == 1, "major_10"].mean()), float(t.loc[t[c] == 0, "major_10"].mean())]
            for c in ("cat", "kfs", "porte")},
        "rows_total": int(len(raw)),
        "rows_train_T": int(len(t)),
        "rows_station_S": int((allinc["incident_type"] == "S").sum()),
        "date_min": str(allinc["date"].min().date()),
        "date_max": str(allinc["date"].max().date()),
        "raw_ligne_distinct_labels_T": int(raw_t["Ligne"].nunique()),
        "clean_ligne_distinct_labels_T": int(t["ligne_clean"].nunique()),
        "ligne_02_avr_rows_T": int((raw_t["Ligne"] == "02-avr").sum()),
        "ligne_inconnue_T": int((t["ligne_clean"] == "Inconnue").sum()),
        "ligne_multi_T": int((t["ligne_clean"] == "Multi-ligne").sum()),
        "rows_hour_ge_24_T": int((t["hour_raw"] >= 24).sum()),
        "rows_time_with_seconds_T": int(t["time_has_seconds"].sum()),
        "duration_bin_counts_T": {k: int(v) for k, v in
                                  t["duration_bin"].value_counts().reindex(DURATION_BINS).items()},
        "monthly_T_counts_2025": {str(k): int(v) for k, v in monthly.loc["2025-01":].items()},
        "monthly_T_counts_2024_same_months": {str(k): int(v) for k, v in
                                              monthly.loc["2024-04":"2024-09"].items()},
        "type_materiel_T": {k: int(v) for k, v in t["type_materiel"].value_counts().items()},
        "km_rows": int(len(km)),
        "km_month_min": str(km["year_month"].min()),
        "km_month_max": str(km["year_month"].max()),
    }
