"""Leakage-free feature engineering.

Two feature tiers (ablation):
  * Tier 1 - strict t=0: knowable the moment the delay starts.
  * Tier 2 - Tier 1 + early operational flags (KFS / Porte / CAT).

Post-hoc fields (cause primaire/secondaire, heure de reprise, evacuation, dommage
materiel, urgence metro) are never used; ``assert_no_post_hoc`` enforces it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_loader import POST_HOC_COLS

RUSH_HOURS = {6, 7, 8, 15, 16, 17, 18}   # weekday morning / evening peaks
PRIOR_STRENGTH = 20                       # pseudo-count for smoothing historical rates

CAT_COLS = ["ligne_clean", "symptome", "type_materiel"]
TIME_COLS = ["hour", "dow", "month", "is_rush_hour", "is_weekend"]
HIST_COLS = ["station_prior_rate", "station_prior_n", "line_prior_rate"]
EARLY_FLAGS = ["kfs", "porte", "cat"]

TIER1 = CAT_COLS + TIME_COLS + HIST_COLS
TIER2 = TIER1 + EARLY_FLAGS
TIERS = {"tier1": TIER1, "tier2": TIER2}


def assert_no_post_hoc(cols: list[str]) -> None:
    bad = set(cols) & set(POST_HOC_COLS)
    if bad:
        raise AssertionError(f"Post-hoc (leaky) columns in feature set: {bad}")


def _past_only_rate(df: pd.DataFrame, key: str, target: str) -> pd.DataFrame:
    """Smoothed historical positive rate per ``key`` using ONLY earlier calendar days.

    Daily counts are cumulated and the current day is subtracted, so an incident never
    sees its own outcome nor any same-day outcome. The smoothing prior is the
    network-wide past-only rate (also strictly earlier days).
    """
    daily = (df.groupby([key, "date"])[target].agg(n="size", m="sum")
             .reset_index().sort_values([key, "date"]))
    daily["n_prior"] = daily.groupby(key)["n"].cumsum() - daily["n"]
    daily["m_prior"] = daily.groupby(key)["m"].cumsum() - daily["m"]

    glob = df.groupby("date")[target].agg(n="size", m="sum").sort_index()
    glob["g_rate"] = ((glob["m"].cumsum() - glob["m"])
                      / (glob["n"].cumsum() - glob["n"]).replace(0, np.nan)).fillna(0.0)

    daily = daily.merge(glob[["g_rate"]], left_on="date", right_index=True)
    daily["rate"] = ((daily["m_prior"] + PRIOR_STRENGTH * daily["g_rate"])
                     / (daily["n_prior"] + PRIOR_STRENGTH))
    return daily[[key, "date", "rate", "n_prior"]]


def build_features(t: pd.DataFrame, target: str = "major_10") -> pd.DataFrame:
    """Feature matrix (all tiers) + target + timestamp for each Train incident."""
    t = t.reset_index(drop=True)
    X = pd.DataFrame(index=t.index)
    X["ligne_clean"] = t["ligne_clean"]
    X["symptome"] = t["symptome"]
    X["type_materiel"] = t["type_materiel"]

    X["hour"] = t["ts"].dt.hour
    X["dow"] = t["ts"].dt.dayofweek
    X["month"] = t["ts"].dt.month
    X["is_weekend"] = (X["dow"] >= 5).astype(int)
    X["is_rush_hour"] = ((X["dow"] < 5) & X["hour"].isin(RUSH_HOURS)).astype(int)

    st = _past_only_rate(t, "station", target)
    ln = _past_only_rate(t, "ligne_clean", target)
    key = t[["station", "ligne_clean", "date"]]
    X["station_prior_rate"] = key.merge(st, on=["station", "date"], how="left")["rate"].values
    X["station_prior_n"] = np.log1p(
        key.merge(st, on=["station", "date"], how="left")["n_prior"].values)
    X["line_prior_rate"] = key.merge(ln, on=["ligne_clean", "date"], how="left")["rate"].values

    for c in EARLY_FLAGS:
        X[c] = t[c].values

    assert_no_post_hoc(list(X.columns))
    X["y"] = t[target].values
    X["ts"] = t["ts"].values
    return X


def verify_past_only(t: pd.DataFrame, X: pd.DataFrame, target: str = "major_10",
                     n_check: int = 300, seed: int = 0) -> dict:
    """Brute-force leakage test of the historical-rate features.

    For random incidents, recompute the station prior count/rate straight from the
    rows with ``date < incident date`` and compare with the vectorised feature.
    """
    t = t.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(t), size=n_check, replace=False)
    glob_cache: dict = {}
    max_n_err = max_rate_err = 0.0
    for i in idx:
        d, s = t.at[i, "date"], t.at[i, "station"]
        past = t[t["date"] < d]
        if d not in glob_cache:
            glob_cache[d] = past[target].mean() if len(past) else 0.0
        ps = past[past["station"] == s]
        rate = (ps[target].sum() + PRIOR_STRENGTH * glob_cache[d]) / (len(ps) + PRIOR_STRENGTH)
        max_n_err = max(max_n_err, abs(np.log1p(len(ps)) - X.at[i, "station_prior_n"]))
        max_rate_err = max(max_rate_err, abs(rate - X.at[i, "station_prior_rate"]))
    return {"n_checked": int(n_check), "max_abs_err_prior_n": float(max_n_err),
            "max_abs_err_prior_rate": float(max_rate_err),
            "passed": bool(max_n_err < 1e-9 and max_rate_err < 1e-9)}
