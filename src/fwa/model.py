"""Model training, the promotion quality gate and a small local model registry (M3).

In Databricks the registry is Unity Catalog with the ``@champion`` alias. This module
gives the same behaviour locally and in CI (a JSON file with versions and an alias),
so the retrain / gate / promote / rollback logic can be tested without a workspace.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .evaluate import quality_metrics

SEED = 42


def build_models(seed: int = SEED) -> dict:
    """Same two candidates as M1. Preprocessing is inside each pipeline (fit on train only)."""
    return {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"), FunctionTransformer(np.arcsinh), StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
        "hist_gradient_boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                           random_state=seed)),
    }


def train_and_select(X_train, y_train, X_val, y_val, ids_val, seed: int = SEED) -> tuple[str, object, dict]:
    """Fit both candidates, pick the one with the best validation PR-AUC."""
    results, models = {}, {}
    for name, model in build_models(seed).items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_s = time.perf_counter() - start
        models[name] = model
        results[name] = quality_metrics(y_val, model.predict_proba(X_val)[:, 1], ids_val)
        results[name]["train_seconds"] = fit_s
    best = max(results, key=lambda n: results[n]["pr_auc"])
    return best, models[best], results


# ---------------------------------------------------------------------------
# Quality gate
# ---------------------------------------------------------------------------

@dataclass
class GateConfig:
    """Fixed BEFORE retraining runs. Changing these needs a reviewed PR (governance)."""
    min_pr_auc: float = 0.50          # absolute floor on validation PR-AUC
    min_precision_at_20: float = 0.60  # absolute floor on validation P@20
    max_pr_auc_drop: float = 0.02      # candidate may not be worse than champion by more than this
    max_p20_drop: float = 0.10         # P@20 moves in 0.05 steps, so allow two steps of noise
    require_same_features: bool = True


@dataclass
class GateDecision:
    promote: bool
    reasons: list[str] = field(default_factory=list)
    candidate: dict = field(default_factory=dict)
    champion: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)


def quality_gate(candidate: dict, champion: dict | None, cfg: GateConfig | None = None,
                 candidate_features: list[str] | None = None,
                 champion_features: list[str] | None = None) -> GateDecision:
    """Decide whether a retrained candidate may replace the champion.

    Both models must be evaluated on the SAME, newest validation data. A candidate that
    fails any rule is rejected and the champion keeps serving.
    """
    cfg = cfg or GateConfig()
    reasons, ok = [], True
    if candidate["pr_auc"] < cfg.min_pr_auc:
        ok = False
        reasons.append(f"FAIL pr_auc {candidate['pr_auc']:.3f} < floor {cfg.min_pr_auc}")
    if candidate["precision_at_20"] < cfg.min_precision_at_20:
        ok = False
        reasons.append(f"FAIL precision_at_20 {candidate['precision_at_20']:.2f} < floor {cfg.min_precision_at_20}")
    if champion is not None:
        drop = champion["pr_auc"] - candidate["pr_auc"]
        if drop > cfg.max_pr_auc_drop:
            ok = False
            reasons.append(f"FAIL pr_auc drop {drop:.3f} vs champion > {cfg.max_pr_auc_drop}")
        p_drop = champion["precision_at_20"] - candidate["precision_at_20"]
        if p_drop > cfg.max_p20_drop:
            ok = False
            reasons.append(f"FAIL precision_at_20 drop {p_drop:.2f} vs champion > {cfg.max_p20_drop}")
    if cfg.require_same_features and candidate_features is not None and champion_features is not None \
            and list(candidate_features) != list(champion_features):
        ok = False
        reasons.append("FAIL feature list differs from champion (training-serving skew risk)")
    if ok:
        reasons.append("PASS all gate rules")
    return GateDecision(ok, reasons, candidate, champion or {}, asdict(cfg))


# ---------------------------------------------------------------------------
# Local registry (mirrors UC Model Registry + @champion alias)
# ---------------------------------------------------------------------------

def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:  # noqa: BLE001  (no git in a container is fine)
        return os.environ.get("GITHUB_SHA", "unknown")


def data_fingerprint(df: pd.DataFrame) -> str:
    """SHA-256 of the training rows, so a model version points to exact data."""
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()


class LocalRegistry:
    """Folder of model versions plus registry.json with the champion alias and history."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "registry.json"
        self.state = json.loads(self.path.read_text()) if self.path.exists() else \
            {"model_name": "fwa_provider_ranker", "versions": [], "aliases": {}, "events": []}

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.state, indent=2))

    def _event(self, kind: str, **kw) -> None:
        self.state["events"].append({"at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                     "event": kind, **kw})

    def register(self, model, metadata: dict) -> int:
        version = len(self.state["versions"]) + 1
        vdir = self.root / f"v{version}"
        vdir.mkdir(exist_ok=True)
        joblib.dump(model, vdir / "model.joblib")
        meta = {"version": version, "registered_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_sha": git_sha(), **metadata}
        (vdir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
        self.state["versions"].append(meta)
        self._event("register", version=version)
        self._save()
        return version

    def champion_version(self) -> int | None:
        return self.state["aliases"].get("champion")

    def set_champion(self, version: int, reason: str) -> None:
        previous = self.champion_version()
        self.state["aliases"]["champion"] = version
        if previous is not None and previous != version:
            self.state["aliases"]["previous_champion"] = previous
        self._event("set_champion", version=version, previous=previous, reason=reason)
        self._save()

    def rollback(self, reason: str = "manual rollback") -> int:
        previous = self.state["aliases"].get("previous_champion")
        if previous is None:
            raise RuntimeError("No previous champion to roll back to")
        current = self.champion_version()
        self.state["aliases"]["champion"] = previous
        self.state["aliases"]["previous_champion"] = current
        self._event("rollback", version=previous, from_version=current, reason=reason)
        self._save()
        return previous

    def load(self, version: int | None = None):
        version = version or self.champion_version()
        if version is None:
            raise RuntimeError("Registry has no champion")
        meta = json.loads((self.root / f"v{version}" / "metadata.json").read_text())
        return joblib.load(self.root / f"v{version}" / "model.joblib"), meta
