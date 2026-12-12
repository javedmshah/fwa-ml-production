"""Synthetic data goes through the REAL feature code; quality gate and registry behave."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fwa.drift import feature_drift, summarize  # noqa: E402
from fwa.features import build_provider_features, feature_columns  # noqa: E402
from fwa.model import GateConfig, LocalRegistry, quality_gate  # noqa: E402
from fwa.synthetic import SCENARIOS, inject_drift, make_profiles, make_raw_tables  # noqa: E402


@pytest.fixture(scope="module")
def windows():
    np.seterr(all="ignore")
    prof = make_profiles(n_providers=600, seed=3)
    ref = build_provider_features(make_raw_tables(prof, "2009-01-01", "2009-06-30", seed=1))
    nodrift = build_provider_features(make_raw_tables(prof, "2009-07-01", "2009-12-31", seed=2))
    upcode = build_provider_features(make_raw_tables(prof, "2009-07-01", "2009-12-31", SCENARIOS["upcoding"], seed=2))
    return prof, ref, nodrift, upcode


def test_synthetic_raw_tables_match_feature_pipeline(windows):
    prof, ref, _, _ = windows
    assert ref["Provider"].is_unique
    assert len(ref) == len(prof.labels)
    assert len(feature_columns(ref)) >= 20


def test_no_drift_window_has_no_alerts(windows):
    _, ref, nodrift, _ = windows
    assert summarize(feature_drift(ref, nodrift, feature_columns(ref)))["n_alert"] == 0


def test_upcoding_window_is_detected(windows):
    _, ref, _, upcode = windows
    rep = feature_drift(ref, upcode, feature_columns(ref)).set_index("feature")
    assert rep.loc["diag_codes_per_claim", "status"] == "alert"


def test_gold_upcoding_uses_databricks_column_names():
    """The Databricks Gold table uses different names than the local features."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(0)
    gold = pd.DataFrame({"provider_id": [f"PRV{i}" for i in range(2000)],
                         "diag_codes_per_claim": rng.gamma(4, 1, 2000),
                         "inpatient_share": rng.beta(1, 4, 2000),
                         "reimbursed_per_claim": rng.gamma(2, 500, 2000),
                         "peer_rz_diag_codes_per_claim": rng.normal(0, 1, 2000)})
    drifted, record = inject_drift(gold, "upcoding", id_col="provider_id")
    assert set(record["columns_changed"]) == {"diag_codes_per_claim", "inpatient_share", "reimbursed_per_claim"}
    assert drifted["inpatient_share"].max() <= 1.0
    assert summarize(feature_drift(gold, drifted, list(gold.columns[1:])))["overall_status"] == "alert"


@pytest.mark.parametrize("scenario", ["billing_inflation", "volume_surge", "missing_values", "upcoding"])
def test_gold_injection_is_detected(windows, scenario):
    _, ref, _, _ = windows
    drifted, record = inject_drift(ref, scenario)
    assert record["columns_changed"]
    summ = summarize(feature_drift(ref, drifted, feature_columns(ref)))
    assert summ["overall_status"] == "alert"


def test_inject_drift_rejects_unknown_scenario(windows):
    with pytest.raises(ValueError):
        inject_drift(windows[1], "nope")


GOOD = {"pr_auc": 0.80, "precision_at_20": 0.90}


def test_gate_promotes_equal_or_better_candidate():
    assert quality_gate({"pr_auc": 0.81, "precision_at_20": 0.90}, GOOD).promote


def test_gate_rejects_worse_candidate():
    d = quality_gate({"pr_auc": 0.70, "precision_at_20": 0.90}, GOOD)
    assert not d.promote and any("drop" in r for r in d.reasons)


def test_gate_rejects_below_floor_even_without_champion():
    assert not quality_gate({"pr_auc": 0.3, "precision_at_20": 0.2}, None).promote


def test_gate_rejects_feature_mismatch():
    d = quality_gate(GOOD, GOOD, GateConfig(), ["a", "b"], ["a", "c"])
    assert not d.promote


def test_registry_promote_and_rollback(tmp_path):
    reg = LocalRegistry(tmp_path)
    v1 = reg.register({"m": 1}, {"algorithm": "x"})
    reg.set_champion(v1, "first")
    v2 = reg.register({"m": 2}, {"algorithm": "y"})
    reg.set_champion(v2, "better")
    assert reg.rollback("incident") == v1
    model, meta = reg.load()
    assert model == {"m": 1} and meta["version"] == v1
    assert [e["event"] for e in reg.state["events"]][-1] == "rollback"


def test_ab_assignment_is_sticky_and_balanced():
    from fwa.ab import assign
    arms = [assign(f"r{i}") for i in range(2000)]
    assert all(assign(f"r{i}") == arms[i] for i in range(50))
    assert 0.45 < arms.count("treatment") / len(arms) < 0.55


def test_permutation_test_detects_clear_difference():
    from fwa.ab import permutation_test
    res = permutation_test(np.zeros(30) + 0.3, np.zeros(30) + 0.6, n_perm=500)
    assert res["p_value"] < 0.01 and res["difference"] > 0
