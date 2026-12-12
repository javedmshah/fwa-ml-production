"""Reviewer-sticky A/B assignment and a reviewer-level permutation test (M3 experimentation).

* Assignment hashes (experiment, reviewer_id), so the same reviewer always sees the same
  model arm, across sessions and app restarts. Per-request random splits are NOT sticky.
* The unit of analysis is the reviewer (not the request), because sessions of one reviewer
  are correlated. Each reviewer contributes one number: their mean outcome.
* Two-sided permutation test on the difference in means, plus a bootstrap 95% CI.
"""
from __future__ import annotations

import hashlib

import numpy as np


def assign(reviewer_id: str, experiment: str = "m3_ranker_ab", treatment_share: float = 0.5) -> str:
    h = int(hashlib.sha256(f"{experiment}:{reviewer_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "treatment" if h < treatment_share else "control"


def permutation_test(control, treatment, n_perm: int = 10000, seed: int = 0) -> dict:
    c, t = np.asarray(control, float), np.asarray(treatment, float)
    observed = t.mean() - c.mean()
    pooled = np.concatenate([c, t])
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        if abs(pooled[len(c):].mean() - pooled[:len(c)].mean()) >= abs(observed) - 1e-12:
            count += 1
    boots = [rng.choice(t, len(t)).mean() - rng.choice(c, len(c)).mean() for _ in range(5000)]
    return {"n_control": int(len(c)), "n_treatment": int(len(t)),
            "control_mean": float(c.mean()), "treatment_mean": float(t.mean()),
            "difference": float(observed), "p_value": (count + 1) / (n_perm + 1),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
