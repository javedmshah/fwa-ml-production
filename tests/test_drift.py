"""Drift detection: PSI, KS, prediction drift and the summary decision (no real data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fwa.drift import feature_drift, prediction_drift, psi, psi_status, summarize  # noqa: E402


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_psi_near_zero_for_same_distribution(rng):
    a, b = rng.normal(size=5000), rng.normal(size=5000)
    assert psi(a, b) < 0.02


def test_psi_large_for_shifted_distribution(rng):
    assert psi(rng.normal(size=5000), rng.normal(1.0, 1, 5000)) > 0.25


def test_psi_counts_missing_values_as_a_bin(rng):
    a = rng.normal(size=2000)
    b = a.copy()
    b[:600] = np.nan
    assert psi(a, b) > 0.25


def test_psi_constant_feature_does_not_crash():
    assert psi(np.ones(100), np.ones(100)) == pytest.approx(0.0, abs=1e-6)


def test_psi_status_thresholds():
    assert psi_status(0.05) == "ok"
    assert psi_status(0.2) == "warn"
    assert psi_status(0.3) == "alert"


def test_feature_drift_flags_only_the_shifted_column(rng):
    ref = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.lognormal(size=3000)})
    cur = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.lognormal(size=3000) * 3})
    rep = feature_drift(ref, cur, ["a", "b"]).set_index("feature")
    assert rep.loc["b", "status"] == "alert"
    assert rep.loc["a", "status"] == "ok"
    assert rep.loc["b", "ks_pvalue"] < 0.001


def test_null_rate_jump_is_a_data_quality_alert_not_retrain(rng):
    ref = pd.DataFrame({"a": rng.normal(size=2000)})
    cur = ref.copy()
    cur.loc[:300, "a"] = np.nan
    rep = feature_drift(ref, cur, ["a"])
    summ = summarize(rep)
    assert summ["data_quality_issue"] is True
    assert summ["retrain_recommended"] is False


def test_prediction_drift_identical_runs():
    ids = [f"P{i}" for i in range(100)]
    s = np.linspace(0, 1, 100)
    pred = prediction_drift(ids, s, ids, s, k=20, jaccard_baseline=0.5)
    assert pred["top20_jaccard"] == 1.0
    assert pred["score_psi"] < 1e-6
    assert pred["ranking_status"] == "ok"


def test_ranking_alert_is_relative_to_baseline():
    ids = [f"P{i}" for i in range(100)]
    s = np.linspace(0, 1, 100)
    pred = prediction_drift(ids, s, ids, s[::-1], k=20, jaccard_baseline=0.6)
    assert pred["ranking_status"] == "alert"
    assert prediction_drift(ids, s, ids, s[::-1], k=20)["ranking_status"] == "info"


def test_unimportant_feature_drift_does_not_trigger_retraining(rng):
    ref = pd.DataFrame({"age": rng.normal(70, 5, 2000), "reimb": rng.lognormal(size=2000)})
    cur = ref.assign(age=ref["age"] + 6)
    summ = summarize(feature_drift(ref, cur, ["age", "reimb"]), top_features=["reimb"])
    assert summ["overall_status"] == "alert"
    assert summ["retrain_recommended"] is False
