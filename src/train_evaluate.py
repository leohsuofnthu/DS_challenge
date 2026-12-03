"""Reliability analysis, time-based modelling, metrics and figures.

Run from the repo root:  ``python src/train_evaluate.py``
Outputs: ``outputs/metrics.json``, ``outputs/tables/*.csv``, ``outputs/figures/*.png``.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import (DURATION_BINS, KM_WINDOW, SINGLE_LINES, audit_summary,  # noqa: E402
                         load_planned_km, load_train_incidents)
from features import (CAT_COLS, EARLY_FLAGS, HIST_COLS, TIERS, build_features,  # noqa: E402
                      verify_past_only)

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG, TAB = ROOT / "outputs", ROOT / "outputs" / "figures", ROOT / "outputs" / "tables"
SEED = 42
TOP_FRAC = 0.10
LINE_COLORS = {"Verte": "#1a9850", "Orange": "#f28e2b", "Bleue": "#3b6fb6", "Jaune": "#e6b800"}
# lower bound (minutes) of each duration bin -> conservative "delay-minutes" proxy
BIN_LOWER_MIN = dict(zip(DURATION_BINS, [0, 3, 5, 10, 15, 20, 25, 30]))

plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11})


# ----------------------------------------------------------------------------------
# 1. Reliability analysis (service volume vs reliability vs reporting consistency)
# ----------------------------------------------------------------------------------
def reliability_tables(t: pd.DataFrame, km: pd.DataFrame, allinc: pd.DataFrame) -> dict:
    """All tables restricted to the 2019-01..2023-09 window where planned KM exists (Trap 7)."""
    lo, hi = KM_WINDOW
    w = t[(t["year_month"] >= lo) & (t["year_month"] <= hi) & t["ligne_clean"].isin(SINGLE_LINES)]
    kmw = km[(km["year_month"] >= lo) & (km["year_month"] <= hi)]

    by_line = (w.groupby("ligne_clean").agg(n_train=("major_10", "size"), n_major10=("major_10", "sum"),
                                            n_major5=("major_5", "sum"))
               .join(kmw.groupby("ligne_clean")["km"].sum().rename("planned_km")).loc[SINGLE_LINES])
    by_line["planned_km_M"] = by_line["planned_km"] / 1e6
    by_line["major10_per_1M_km"] = by_line["n_major10"] / by_line["planned_km_M"]
    by_line["train_per_1M_km"] = by_line["n_train"] / by_line["planned_km_M"]
    by_line["major5_per_1M_km"] = by_line["n_major5"] / by_line["planned_km_M"]
    by_line["share_major10"] = by_line["n_major10"] / by_line["n_train"]
    by_line["share_of_major10_counts"] = by_line["n_major10"] / by_line["n_major10"].sum()
    by_line["share_of_planned_km"] = by_line["planned_km"] / by_line["planned_km"].sum()
    # lower-bound delay minutes (illustrative severity proxy, NOT a cost)
    w = w.assign(delay_min_lb=w["duration_bin"].map(BIN_LOWER_MIN))
    by_line["delay_min_lb_per_1M_km"] = w.groupby("ligne_clean")["delay_min_lb"].sum() / by_line["planned_km_M"]

    wy = w.assign(year=w["ts"].dt.year)
    kmy = kmw.assign(year=kmw["year_month"].dt.year)
    line_year = (wy.groupby(["year", "ligne_clean"])["major_10"].agg(n_major10="sum", n_train="size")
                 .join(kmy.groupby(["year", "ligne_clean"])["km"].sum()).reset_index())
    line_year["major10_per_1M_km"] = line_year["n_major10"] / (line_year["km"] / 1e6)

    tw = t[(t["year_month"] >= lo) & (t["year_month"] <= hi)].assign(year=lambda d: d["ts"].dt.year)
    sw = allinc[(allinc["incident_type"] == "S") & (allinc["year_month"] >= lo)
                & (allinc["year_month"] <= hi)].assign(year=lambda d: d["ts"].dt.year)
    system = (tw.groupby("year").agg(n_train=("major_10", "size"), n_major10=("major_10", "sum"))
              .join(kmy.groupby("year")["km"].sum()).join(sw.groupby("year").size().rename("n_station")))
    system["months_covered"] = kmy.groupby("year")["year_month"].nunique()
    system["planned_km_M"] = system["km"] / 1e6
    system["train_per_1M_km"] = system["n_train"] / system["planned_km_M"]
    system["major10_per_1M_km"] = system["n_major10"] / system["planned_km_M"]
    system["share_major10"] = system["n_major10"] / system["n_train"]
    system = system.drop(columns="km")

    # reporting / classification consistency, all years (Train incidents)
    ta = t.assign(year=t["ts"].dt.year)
    sa = allinc[allinc["incident_type"] == "S"].assign(year=lambda d: d["ts"].dt.year)
    rep = ta.groupby("year").agg(
        n_train=("major_10", "size"),
        pct_major10=("major_10", "mean"), pct_major5=("major_5", "mean"),
        pct_le2min=("duration_ord", lambda s: (s == 0).mean()),
        pct_symptome_missing=("symptome", lambda s: (s == "Inconnu").mean()),
        pct_materiel_NA=("type_materiel", lambda s: (s == "Autre/NA").mean()),
        pct_line_multi_or_unknown=("ligne_clean", lambda s: s.isin(["Multi-ligne", "Inconnue"]).mean()),
        pct_cause_primaire_missing=("cause_primaire", lambda s: s.isna().mean()),
        pct_cat=("cat", "mean"), pct_kfs=("kfs", "mean"), pct_porte=("porte", "mean"),
        pct_urgence=("urgence_metro", "mean"))
    rep["n_station"] = sa.groupby("year").size()
    monthly = (t.assign(m=t["year_month"].astype(str)).groupby("m")
               .agg(n_train=("major_10", "size"), n_major10=("major_10", "sum"),
                    pct_cause_primaire_missing=("cause_primaire", lambda s: s.isna().mean())))
    return {"by_line": by_line, "line_year": line_year, "system_year": system,
            "reporting": rep, "monthly": monthly, "window_train": w}


def plot_reliability(tabs: dict) -> None:
    bl, ly = tabs["by_line"], tabs["line_year"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    cols = [LINE_COLORS[l] for l in bl.index]
    ax[0].bar(bl.index, bl["n_major10"], color=cols)
    ax[0].set_title("Raw major incidents (>=10 min)\n2019-01 to 2023-09")
    ax[0].set_ylabel("Count")
    for i, v in enumerate(bl["n_major10"]):
        ax[0].text(i, v, f"{int(v)}", ha="center", va="bottom")
    ax[1].bar(bl.index, bl["major10_per_1M_km"], color=cols)
    ax[1].set_title("Normalized: major incidents per 1M planned km")
    ax[1].set_ylabel("Incidents per 1M planned km")
    for i, v in enumerate(bl["major10_per_1M_km"]):
        ax[1].text(i, v, f"{v:.2f}", ha="center", va="bottom")
    for l in SINGLE_LINES:
        d = ly[ly["ligne_clean"] == l]
        ax[2].plot(d["year"], d["major10_per_1M_km"], marker="o", color=LINE_COLORS[l], label=l)
    ax[2].set_title("Yearly rate by line (2023 = Jan-Sep)")
    ax[2].set_ylabel("Incidents per 1M planned km")
    ax[2].set_xticks(sorted(ly["year"].unique()))
    ax[2].legend(frameon=False)
    fig.suptitle("Train incidents on the four single lines; multi-line / unknown-line incidents excluded",
                 y=0.02, fontsize=9, color="gray")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "fig1_counts_vs_normalized_rate.png")
    plt.close(fig)


def plot_duration_heatmap(t: pd.DataFrame) -> dict:
    fig, ax = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={"width_ratios": [1, 1.5]})
    counts = t["duration_bin"].value_counts().reindex(DURATION_BINS)
    colors = ["#bdbdbd"] * 2 + ["#fdae6b"] + ["#d94801"] * 5
    ax[0].bar(range(8), counts.values, color=colors)
    ax[0].set_yscale("log")
    ax[0].set_xticks(range(8))
    ax[0].set_xticklabels(["<=2", "3-4", "5-9", "10-14", "15-19", "20-24", "25-29", "30+"], fontsize=9)
    ax[0].set_xlabel("Duration bin (minutes)")
    for i, v in enumerate(counts.values):
        ax[0].text(i, v, f"{v:,}\n{v / len(t):.1%}", ha="center", va="bottom", fontsize=8)
    ax[0].set_ylim(50, counts.max() * 6)
    ax[0].set_title("Train incident duration (8 text bins, log scale)")
    ax[0].set_ylabel("Incidents")
    ax[0].text(0.98, 0.95, "dark orange = major (>=10 min)\nlight orange = adds the >=5 min benchmark",
               transform=ax[0].transAxes, ha="right", va="top", fontsize=8)

    grid = t.assign(hour=t["ts"].dt.hour, dow=t["ts"].dt.dayofweek).groupby(["dow", "hour"])["major_10"].agg(["mean", "size"])
    rate = grid["mean"].unstack().reindex(index=range(7), columns=range(24))
    n = grid["size"].unstack().reindex(index=range(7), columns=range(24))
    masked = np.ma.masked_where((n < 20).values | n.isna().values, rate.values * 100)
    im = ax[1].imshow(masked, aspect="auto", cmap="YlOrRd")
    ax[1].set_xticks(range(24))
    ax[1].set_yticks(range(7))
    ax[1].set_yticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax[1].set_xlabel("Hour of day (incident start)")
    ax[1].set_title("Major-incident rate (% of Train incidents >=10 min), day x hour")
    ax[1].spines[["left", "bottom"]].set_visible(False)
    plt.colorbar(im, ax=ax[1], label="% major")
    ax[1].text(0, 7.35, "Cells with <20 incidents are left blank.", fontsize=8, color="gray")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_duration_and_dow_hour_heatmap.png")
    plt.close(fig)
    by_hour = t.groupby(t["ts"].dt.hour)["major_10"].agg(["mean", "size"])
    return {"peak_rate_hour": int(by_hour[by_hour["size"] >= 100]["mean"].idxmax()),
            "peak_rate_hour_value": float(by_hour[by_hour["size"] >= 100]["mean"].max())}


# ----------------------------------------------------------------------------------
# 2. Models
# ----------------------------------------------------------------------------------
def make_pipeline(kind: str, cols: list[str], **p) -> Pipeline:
    flags = [c for c in ["is_weekend", "is_rush_hour"] + EARLY_FLAGS if c in cols]
    hist = [c for c in HIST_COLS if c in cols]
    if kind == "logreg":
        # transparent baseline: one-hot for hour/dow/month so cyclic effects are not forced linear
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS + ["hour", "dow", "month"]),
            ("num", StandardScaler(), hist), ("flag", "passthrough", flags)])
        model = LogisticRegression(C=p["C"], max_iter=3000)
    else:
        pre = ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), CAT_COLS),
            ("num", "passthrough", ["hour", "dow", "month"] + hist + flags)])
        model = HistGradientBoostingClassifier(
            learning_rate=p["learning_rate"], max_iter=p["max_iter"], max_leaf_nodes=p["max_leaf_nodes"],
            min_samples_leaf=p["min_samples_leaf"], l2_regularization=1.0,
            categorical_features=[0, 1, 2],
            early_stopping=False,  # sklearn's default would use a RANDOM validation split
            random_state=SEED)
    return Pipeline([("pre", pre), ("clf", model)])


GRIDS = {
    "logreg": [{"C": c} for c in (0.01, 0.03, 0.1, 0.3, 1.0)],
    "hgb": [dict(zip(("learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf"), v))
            for v in itertools.product((0.03, 0.06), (100, 300), (8, 16), (50, 100))],
}


def topk_metrics(y: np.ndarray, p: np.ndarray, frac: float = TOP_FRAC) -> dict:
    k = int(np.ceil(frac * len(y)))
    top = y[np.argsort(-p, kind="mergesort")[:k]]
    prec = top.mean()
    return {"precision_at_top": float(prec), "recall_at_top": float(top.sum() / y.sum()),
            "lift_at_top": float(prec / y.mean()), "n_flagged": int(k)}


def evaluate(y: np.ndarray, p: np.ndarray, ref_prev: float) -> dict:
    brier = brier_score_loss(y, p)
    return {"n": int(len(y)), "prevalence": float(y.mean()), "n_pos": int(y.sum()),
            "pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "brier": float(brier),
            "brier_skill_vs_train_prevalence": float(1 - brier / brier_score_loss(y, np.full(len(y), ref_prev))),
            "mean_pred": float(p.mean()),
            **{k.replace("_at_top", "_at_10pct"): v for k, v in topk_metrics(y, p).items()}}


def fit_select(kind: str, cols: list[str], Xtr, ytr, Xva, yva):
    best = None
    for params in GRIDS[kind]:
        pipe = make_pipeline(kind, cols, **params).fit(Xtr[cols], ytr)
        ap = average_precision_score(yva, pipe.predict_proba(Xva[cols])[:, 1])
        if best is None or ap > best[0]:
            best = (ap, params, pipe)
    return best[2], best[1], best[0]


def run_models(X: pd.DataFrame, label: str) -> dict:
    """Train 2019-2023 | validate 2024 | test 2025. Returns metrics + fitted objects."""
    year = pd.DatetimeIndex(X["ts"]).year
    tr, va, te = year <= 2023, year == 2024, year == 2025
    ref_prev = X.loc[tr, "y"].mean()
    res = {"split": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()),
                     "prev_train": float(ref_prev), "prev_val": float(X.loc[va, "y"].mean()),
                     "prev_test": float(X.loc[te, "y"].mean())}, "models": {}, "_obj": {}}
    for tier, cols in TIERS.items():
        for kind in ("logreg", "hgb"):
            pipe, params, val_ap = fit_select(kind, cols, X[tr], X.loc[tr, "y"], X[va], X.loc[va, "y"])
            pva, pte = pipe.predict_proba(X.loc[va, cols])[:, 1], pipe.predict_proba(X.loc[te, cols])[:, 1]
            name = f"{tier}_{kind}"
            res["models"][name] = {"best_params": params, "val": evaluate(X.loc[va, "y"].values, pva, ref_prev),
                                   "test": evaluate(X.loc[te, "y"].values, pte, ref_prev)}
            res["_obj"][name] = {"pipe": pipe, "pva": pva, "pte": pte, "cols": cols}
    return res


def bootstrap(res: dict, X: pd.DataFrame, B: int = 500) -> dict:
    """Test-set bootstrap: CIs for PR-AUC and Tier2-minus-Tier1 PR-AUC (paired resamples)."""
    yte = X.loc[pd.DatetimeIndex(X["ts"]).year == 2025, "y"].values
    rng = np.random.default_rng(SEED)
    names = list(res["_obj"])
    aps = {n: [] for n in names}
    for _ in range(B):
        i = rng.integers(0, len(yte), len(yte))
        if yte[i].sum() == 0:
            continue
        for n in names:
            aps[n].append(average_precision_score(yte[i], res["_obj"][n]["pte"][i]))
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    out = {"pr_auc_ci95": {n: ci(aps[n]) for n in names}, "n_boot": B, "delta_tier2_minus_tier1": {}}
    for kind in ("logreg", "hgb"):
        d = np.array(aps[f"tier2_{kind}"]) - np.array(aps[f"tier1_{kind}"])
        out["delta_tier2_minus_tier1"][kind] = {"mean": float(d.mean()), "ci95": ci(d),
                                               "prob_gt_0": float((d > 0).mean())}
    return out


def operating_points(res: dict, X: pd.DataFrame, name: str) -> dict:
    """Threshold strategy: score cut-offs are fixed on VALIDATION quantiles, then applied to TEST."""
    year = pd.DatetimeIndex(X["ts"]).year
    o = res["_obj"][name]
    yte = X.loc[year == 2025, "y"].values
    dur = X.loc[year == 2025, "dur"].values if "dur" in X else None
    cuts = {"P1_top5pct": 0.95, "P2_top10pct": 0.90, "P3_top25pct": 0.75}
    cutoff = {k: float(np.quantile(o["pva"], q)) for k, q in cuts.items()}
    rows = {}
    for k, c in cutoff.items():
        flag = o["pte"] >= c
        rows[k] = {"val_cutoff": c, "share_flagged_test": float(flag.mean()),
                   "precision": float(yte[flag].mean()) if flag.any() else None,
                   "recall": float(yte[flag].sum() / yte.sum()),
                   "lift": float(yte[flag].mean() / yte.mean()) if flag.any() else None}
        if dur is not None:
            sev = dur == 7
            rows[k]["recall_30min_plus"] = float(flag[sev].mean()) if sev.any() else None
    return {"model": name, "points": rows}


def plot_pr_calibration(res: dict, X: pd.DataFrame) -> None:
    yte = X.loc[pd.DatetimeIndex(X["ts"]).year == 2025, "y"].values
    styles = {"tier1_logreg": ("Tier 1 LogReg", "#9ecae1", "--"), "tier1_hgb": ("Tier 1 HGB", "#2171b5", "-"),
              "tier2_logreg": ("Tier 2 LogReg", "#fdae6b", "--"), "tier2_hgb": ("Tier 2 HGB", "#d94801", "-")}
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    for n, (lab, c, ls) in styles.items():
        p = res["_obj"][n]["pte"]
        pr, rc, _ = precision_recall_curve(yte, p)
        ax[0].plot(rc, pr, color=c, ls=ls, lw=2, label=f"{lab} (AP={average_precision_score(yte, p):.3f})")
        fp, mp = calibration_curve(yte, p, n_bins=8, strategy="quantile")
        ax[1].plot(mp, fp, marker="o", color=c, ls=ls, label=lab)
    ax[0].axhline(yte.mean(), color="gray", ls=":", label=f"Prevalence {yte.mean():.3f}")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves, 2025 test set", ylim=(0, 1.0))
    ax[0].legend(frameon=False, fontsize=8)
    top = 0.35
    ax[1].plot([0, top], [0, top], color="gray", ls=":", label="Perfect calibration")
    ax[1].set_xlim(0, top)
    ax[1].set_ylim(0, top)
    ax[1].set(xlabel="Mean predicted probability (quantile bins)", ylabel="Observed major rate",
              title="Calibration, 2025 test set")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_pr_curves_and_calibration.png")
    plt.close(fig)


def perm_importance(res: dict, X: pd.DataFrame, best_by_tier: dict) -> dict:
    te = pd.DatetimeIndex(X["ts"]).year == 2025
    nice = {"ligne_clean": "Line", "symptome": "Initial symptom", "type_materiel": "Rolling-stock type",
            "hour": "Hour", "dow": "Day of week", "month": "Month", "is_rush_hour": "Rush hour",
            "is_weekend": "Weekend", "station_prior_rate": "Station past major rate",
            "station_prior_n": "Station past volume", "line_prior_rate": "Line past major rate",
            "kfs": "KFS (emergency brake)", "porte": "Porte (door)", "cat": "CAT (traction power cut)"}
    out, fig_data = {}, {}
    for tier, name in best_by_tier.items():
        o = res["_obj"][name]
        r = permutation_importance(o["pipe"], X.loc[te, o["cols"]], X.loc[te, "y"], scoring="average_precision",
                                   n_repeats=20, random_state=SEED, n_jobs=1)
        df = pd.DataFrame({"feature": o["cols"], "mean": r.importances_mean, "std": r.importances_std})
        df = df.sort_values("mean", ascending=False)
        fig_data[tier] = df
        out[tier] = {"model": name, **{nice[f]: [float(m), float(s)] for f, m, s in df.itertuples(index=False)}}
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    for a, (tier, df) in zip(ax, fig_data.items()):
        d = df.iloc[::-1]
        a.barh([nice[f] for f in d["feature"]], d["mean"], xerr=d["std"], color="#2171b5" if tier == "tier1" else "#d94801")
        a.axvline(0, color="k", lw=0.8)
        a.set_title(f"{'Tier 1 (strict t=0)' if tier == 'tier1' else 'Tier 2 (+ KFS/Porte/CAT)'}: {best_by_tier[tier]}")
        a.set_xlabel("Drop in PR-AUC when feature is shuffled (2025 test, 20 repeats)")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_permutation_importance.png")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------------
# 3. Descriptive support for the stakeholder recommendations
# ----------------------------------------------------------------------------------
def stakeholder_stats(t: pd.DataFrame) -> dict:
    d = t.assign(rush=((t["ts"].dt.dayofweek < 5) & t["ts"].dt.hour.isin({6, 7, 8, 15, 16, 17, 18})).astype(int))
    out = {}
    for f in EARLY_FLAGS:
        g = d.groupby(f)["major_10"].agg(["mean", "size"])
        out[f"major10_rate_by_{f}"] = {int(k): {"rate": float(v["mean"]), "n": int(v["size"])} for k, v in g.iterrows()}
        out[f"severe30_rate_by_{f}"] = {int(k): float(v) for k, v in
                                        d.assign(s=(d["duration_ord"] == 7)).groupby(f)["s"].mean().items()}
    g = d.groupby("symptome")["major_10"].agg(["mean", "size"]).sort_values("mean", ascending=False)
    out["major10_rate_by_symptome"] = {k: {"rate": float(v["mean"]), "n": int(v["size"])} for k, v in g.iterrows()}
    sev = d[d["duration_ord"] == 7]
    out["severe30"] = {"n": int(len(sev)), "share_of_train": float(len(sev) / len(d)),
                       "share_in_rush_hour": float(sev["rush"].mean()),
                       "baseline_share_in_rush_hour": float(d["rush"].mean()),
                       "share_by_line": {k: float(v) for k, v in sev["ligne_clean"].value_counts(normalize=True).items()},
                       "per_year": {int(k): int(v) for k, v in sev.groupby(sev["ts"].dt.year).size().items()}}
    # rush-hour x long-duration proxy by line (counts only; ridership NOT available)
    m = d[(d["rush"] == 1) & d["ligne_clean"].isin(SINGLE_LINES)]
    out["rush_hour_major10_by_line"] = {k: int(v) for k, v in m.groupby("ligne_clean")["major_10"].sum().items()}
    out["rush_hour_severe30_by_line"] = {k: int(v) for k, v in
                                         m.assign(s=(m["duration_ord"] == 7)).groupby("ligne_clean")["s"].sum().items()}
    return out


def random_split_demo(X: pd.DataFrame, res: dict) -> dict:
    """Why not a random split: same model/params, random 70/30 over 2019-2025 vs the honest time split."""
    name = "tier2_hgb"
    cols, params = res["_obj"][name]["cols"], res["models"][name]["best_params"]
    rng = np.random.default_rng(SEED)
    msk = rng.random(len(X)) < 0.7
    pipe = make_pipeline("hgb", cols, **params).fit(X.loc[msk, cols], X.loc[msk, "y"])
    ap = average_precision_score(X.loc[~msk, "y"], pipe.predict_proba(X.loc[~msk, cols])[:, 1])
    return {"model": name, "random_split_pr_auc": float(ap),
            "time_split_test_pr_auc": res["models"][name]["test"]["pr_auc"]}


# ----------------------------------------------------------------------------------
def main() -> dict:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    raw, allinc, t = load_train_incidents()
    km = load_planned_km()
    metrics: dict = {"audit": audit_summary(raw, allinc, km)}

    # --- reliability
    tabs = reliability_tables(t, km, allinc)
    for k in ("by_line", "line_year", "system_year", "reporting", "monthly"):
        tabs[k].to_csv(TAB / f"{k}.csv")
    plot_reliability(tabs)
    metrics["fig2"] = plot_duration_heatmap(t)
    metrics["reliability"] = {
        "by_line": tabs["by_line"].round(4).to_dict("index"),
        "system_year": tabs["system_year"].round(4).to_dict("index"),
        "reporting_by_year": tabs["reporting"].round(4).to_dict("index"),
        "window_rows": int(len(tabs["window_train"])),
    }
    metrics["target"] = {"major10_n": int(t["major_10"].sum()), "major10_rate": float(t["major_10"].mean()),
                         "major5_n": int(t["major_5"].sum()), "major5_rate": float(t["major_5"].mean()),
                         "severe30_n": int((t["duration_ord"] == 7).sum())}
    metrics["stakeholder"] = stakeholder_stats(t)

    # --- modelling: primary target (>=10) and sensitivity (>=5)
    Xp = build_features(t, "major_10")
    metrics["leakage_check"] = verify_past_only(t, Xp, "major_10")
    if not metrics["leakage_check"]["passed"]:
        raise RuntimeError("Past-only feature check failed")
    Xp["dur"] = t["duration_ord"].values
    res = run_models(Xp, "major_10")
    metrics["split"] = res["split"]
    metrics["models_major10"] = res["models"]
    metrics["bootstrap_major10"] = bootstrap(res, Xp)
    metrics["random_split_demo"] = random_split_demo(Xp, res)

    best = {tier: max((n for n in res["models"] if n.startswith(tier)),
                      key=lambda n: res["models"][n]["val"]["pr_auc"]) for tier in TIERS}
    metrics["best_by_tier_on_val"] = best
    rec = max(res["models"], key=lambda n: res["models"][n]["val"]["pr_auc"])
    metrics["recommended_model"] = rec
    metrics["operating_points"] = {tier: operating_points(res, Xp, best[tier]) for tier in TIERS}
    plot_pr_calibration(res, Xp)
    metrics["permutation_importance"] = perm_importance(res, Xp, best)

    # right-censoring sensitivity: drop the 2 latest months from the test set
    te = pd.DatetimeIndex(Xp["ts"]).year == 2025
    keep = (pd.DatetimeIndex(Xp.loc[te, "ts"]) < pd.Timestamp("2025-08-01"))
    yte = Xp.loc[te, "y"].values
    metrics["censoring_sensitivity_test_Jan_Jul"] = {
        n: {"n": int(keep.sum()), "prevalence": float(yte[keep].mean()),
            "pr_auc": float(average_precision_score(yte[keep], o["pte"][keep])),
            **{k: v for k, v in topk_metrics(yte[keep], o["pte"][keep]).items()}}
        for n, o in res["_obj"].items()}

    Xs = build_features(t, "major_5")
    ress = run_models(Xs, "major_5")
    metrics["split_major5"] = ress["split"]
    metrics["models_major5"] = ress["models"]

    with open(OUT / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"Done. Recommended model on validation PR-AUC: {rec}")
    for n, m in res["models"].items():
        print(f"{n:14s} val AP={m['val']['pr_auc']:.3f}  test AP={m['test']['pr_auc']:.3f} "
              f"ROC={m['test']['roc_auc']:.3f} Brier={m['test']['brier']:.4f} "
              f"P@10%={m['test']['precision_at_10pct']:.3f} R@10%={m['test']['recall_at_10pct']:.3f} "
              f"lift={m['test']['lift_at_10pct']:.2f}")
    return metrics


if __name__ == "__main__":
    main()
