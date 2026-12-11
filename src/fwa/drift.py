"""Data drift and prediction drift checks (M3 monitoring, T20 / T33 / T39).

Plain pandas + numpy + scipy so the SAME code runs in CI, locally and in a Databricks
notebook (Spark tables are converted with ``toPandas()``; the Gold table is small).

Measures
--------
Feature drift, per numeric feature, reference window vs current window:
  * PSI (Population Stability Index) with 10 bins cut at reference quantiles,
    plus one extra bin for missing values.
      PSI = sum_over_bins (cur% - ref%) * ln(cur% / ref%)
    Rule of thumb: < 0.10 stable, 0.10 to 0.25 warn, > 0.25 alert.
  * Two-sample Kolmogorov-Smirnov test (statistic and p-value) as a second opinion.
  * Null-rate change (data quality): an increase of more than 5 points is an alert.

Prediction drift, champion model scores on both windows:
  * PSI of the score distribution.
  * Top-K overlap (Jaccard) of the ranked lists, and Spearman rank correlation for
    providers present in both windows. This is what an analyst actually feels.

Ground-truth labels arrive late (or never) for FWA, so concept drift cannot be measured
directly. Prediction drift and ranking stability are the proxies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PSI_WARN = 0.10
PSI_ALERT = 0.25
NULL_RATE_ALERT = 0.05
TOPK_JACCARD_TOLERANCE = 0.20  # allowed drop below the no-drift baseline churn
EPS = 1e-4


def _bin_edges(ref: np.ndarray, bins: int) -> np.ndarray:
    qs = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges = np.unique(qs)
    if len(edges) < 2:  # constant feature
        edges = np.array([edges[0] - 0.5, edges[0] + 0.5])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index. Missing values get their own bin."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref_ok, cur_ok = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref_ok) == 0 or len(cur) == 0:
        return float("nan")
    edges = _bin_edges(ref_ok, bins)
    ref_counts = np.append(np.histogram(ref_ok, edges)[0], np.isnan(ref).sum())
    cur_counts = np.append(np.histogram(cur_ok, edges)[0], np.isnan(cur).sum())
    ref_p = np.clip(ref_counts / ref_counts.sum(), EPS, None)
    cur_p = np.clip(cur_counts / cur_counts.sum(), EPS, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def psi_status(value: float) -> str:
    if np.isnan(value):
        return "unknown"
    return "alert" if value > PSI_ALERT else "warn" if value > PSI_WARN else "ok"


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """One row per feature with PSI, KS, means, null rates and a status."""
    rows = []
    for col in columns:
        ref = pd.to_numeric(reference[col], errors="coerce").to_numpy(dtype=float)
        cur = pd.to_numeric(current[col], errors="coerce").to_numpy(dtype=float)
        ref_ok, cur_ok = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
        value = psi(ref, cur)
        if len(ref_ok) > 1 and len(cur_ok) > 1:
            ks = stats.ks_2samp(ref_ok, cur_ok)
            ks_stat, ks_p = float(ks.statistic), float(ks.pvalue)
        else:
            ks_stat, ks_p = float("nan"), float("nan")
        ref_null, cur_null = float(np.isnan(ref).mean()), float(np.isnan(cur).mean())
        status = psi_status(value)
        if cur_null - ref_null > NULL_RATE_ALERT:
            status = "alert"
        rows.append({
            "feature": col, "psi": value, "ks_stat": ks_stat, "ks_pvalue": ks_p,
            "ref_mean": float(np.nanmean(ref)) if len(ref_ok) else float("nan"),
            "cur_mean": float(np.nanmean(cur)) if len(cur_ok) else float("nan"),
            "ref_null_rate": ref_null, "cur_null_rate": cur_null, "status": status,
        })
    out = pd.DataFrame(rows)
    out["mean_change_pct"] = 100 * (out["cur_mean"] - out["ref_mean"]) / out["ref_mean"].abs().replace(0, np.nan)
    order = {"alert": 0, "warn": 1, "unknown": 2, "ok": 3}
    return out.sort_values(["status", "psi"], key=lambda s: s.map(order) if s.name == "status" else -s,
                           ).reset_index(drop=True)


def top_k(ids, scores, k: int) -> list:
    df = pd.DataFrame({"id": np.asarray(ids), "score": np.asarray(scores, dtype=float)})
    return df.sort_values(["score", "id"], ascending=[False, True]).head(k)["id"].tolist()


def prediction_drift(ref_ids, ref_scores, cur_ids, cur_scores, k: int = 20,
                     jaccard_baseline: float | None = None,
                     jaccard_tolerance: float = TOPK_JACCARD_TOLERANCE) -> dict:
    """Score-distribution drift and ranking stability between two scoring runs.

    Top-K lists churn between time windows even with NO drift (new claims, many tied
    high scores). So the ranking alert is relative: it fires only when the Jaccard falls
    more than ``jaccard_tolerance`` below ``jaccard_baseline``, the churn measured on a
    no-drift calibration run. Without a baseline the ranking metrics are reported only.
    """
    ref_top, cur_top = set(top_k(ref_ids, ref_scores, k)), set(top_k(cur_ids, cur_scores, k))
    jaccard = len(ref_top & cur_top) / len(ref_top | cur_top) if (ref_top | cur_top) else float("nan")
    a = pd.Series(np.asarray(ref_scores, float), index=np.asarray(ref_ids))
    b = pd.Series(np.asarray(cur_scores, float), index=np.asarray(cur_ids))
    common = a.index.intersection(b.index)
    spearman = float(stats.spearmanr(a[common], b[common]).statistic) if len(common) > 2 else float("nan")
    score_psi = psi(ref_scores, cur_scores)
    return {
        "score_psi": score_psi, "score_psi_status": psi_status(score_psi),
        "ref_score_mean": float(np.mean(ref_scores)), "cur_score_mean": float(np.mean(cur_scores)),
        "ref_share_above_0_5": float(np.mean(np.asarray(ref_scores) > 0.5)),
        "cur_share_above_0_5": float(np.mean(np.asarray(cur_scores) > 0.5)),
        f"top{k}_jaccard": jaccard, f"top{k}_overlap_count": len(ref_top & cur_top),
        "rank_spearman_common": spearman, "providers_common": int(len(common)),
        "jaccard_baseline": jaccard_baseline,
        "ranking_status": ("info" if jaccard_baseline is None
                           else "alert" if jaccard < jaccard_baseline - jaccard_tolerance else "ok"),
    }


def summarize(report: pd.DataFrame, pred: dict | None = None, top_features: list[str] | None = None) -> dict:
    """Single decision record for a dashboard, an alert and the retraining job.

    ``retrain_recommended`` is True when the score distribution drifts, when the top-K
    list becomes unstable, or when a feature the model relies on (``top_features``) is
    in alert. Drift in an unimportant feature is reported but does not trigger retraining.
    """
    alerts = report.loc[report["status"] == "alert", "feature"].tolist()
    warns = report.loc[report["status"] == "warn", "feature"].tolist()
    important_alerts = [f for f in alerts if top_features is None or f in top_features]
    quality_alerts = report.loc[report["cur_null_rate"] - report["ref_null_rate"] > NULL_RATE_ALERT,
                                "feature"].tolist()
    reasons = []
    if important_alerts:
        reasons.append(f"{len(important_alerts)} important feature(s) in PSI alert: {important_alerts[:5]}")
    if quality_alerts:
        reasons.append(f"null-rate jump (data quality) in {quality_alerts[:5]}: fix the pipeline, do not retrain")
    if pred:
        if pred["score_psi_status"] == "alert":
            reasons.append(f"score PSI {pred['score_psi']:.3f} > {PSI_ALERT}")
        if pred["ranking_status"] == "alert":
            kkey = next(k for k in pred if k.endswith("_jaccard"))
            reasons.append(f"{kkey} {pred[kkey]:.2f} is more than {TOPK_JACCARD_TOLERANCE} below "
                           f"the no-drift baseline {pred['jaccard_baseline']:.2f}")
    pred_alert = bool(pred) and "alert" in (pred["score_psi_status"], pred["ranking_status"])
    pred_warn = bool(pred) and pred["score_psi_status"] == "warn"
    overall = "alert" if (alerts or pred_alert) else "warn" if (warns or pred_warn) else "ok"
    return {
        "overall_status": overall,
        "n_features": int(len(report)), "n_alert": len(alerts), "n_warn": len(warns),
        "alert_features": alerts, "warn_features": warns,
        "max_psi": float(report["psi"].max()) if len(report) else float("nan"),
        "data_quality_issue": bool(quality_alerts),
        # A pipeline bug should be fixed, not learned. Retrain only on real behaviour drift.
        "retrain_recommended": bool(reasons) and not quality_alerts,
        "reasons": reasons,
    }
