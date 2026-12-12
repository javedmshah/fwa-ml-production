"""PDP numeric evidence for Stage 2.

The PNG shows the shape. This writes the numbers behind it so the report can
cite exact values and so the curves are diffable across retrains.

Uses the same recipe as make_stage2_plots_clear.py: same seed, same split,
same model, same top-6 selection. Writes:
  outputs/stage2_pdp_curves.csv    one row per feature per grid point
  outputs/stage2_pdp_summary.csv   one row per feature, swing and shape
  outputs/stage2_pdp_provenance.json  what produced the numbers
"""
import json
import os
import platform
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

ROOT = os.environ.get(
    "FWA_ROOT",
    "/Users/irfanshaik/Desktop/Coursework/Fall_2026/ML_In_Production/ResearchProject")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
SEED = 42

features = pd.read_csv(f"{ROOT}/gold_provider_features.csv")
labels = pd.read_csv(f"{ROOT}/gold_provider_labels.csv")
labels["label"] = labels["is_potential_fraud"].astype(int)
df = features.merge(labels[["provider_id", "label"]], on="provider_id", how="inner")

LEAK = {"potentialfraud", "potential_fraud", "label", "is_fraud", "is_potential_fraud"}
NON_FEATURE = {"provider_id", "Provider", "Provider_s", "split", "label", "label_source",
               "size_band", "peer_group", "feature_set_version",
               "feature_window_start", "feature_window_end"}
FEATURES = [c for c in df.columns if c not in NON_FEATURE and c.lower() not in LEAK
            and pd.api.types.is_numeric_dtype(df[c])]
df[FEATURES] = df[FEATURES].astype(float)

tr, va = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df["label"])
X_tr, y_tr, X_va, y_va = tr[FEATURES], tr["label"], va[FEATURES], va["label"]
model = HistGradientBoostingClassifier(random_state=SEED).fit(X_tr, y_tr)
base_ap = average_precision_score(y_va, model.predict_proba(X_va)[:, 1])
base_rate = float(y_tr.mean())

pi = permutation_importance(model, X_va, y_va, scoring="average_precision",
                            n_repeats=10, random_state=SEED)
imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)
top = imp.head(6).index.tolist()

rows, summary = [], []
for rank, feat in enumerate(top, start=1):
    res = partial_dependence(model, X_va, [feat], response_method="predict_proba",
                             method="brute", kind="average", grid_resolution=60)
    xs = np.asarray(res["grid_values"][0], dtype=float)
    ys = np.asarray(res["average"])
    ys = ys[-1] if ys.ndim > 1 else ys

    obs = X_va[feat].to_numpy(dtype=float)
    p25, p75 = np.percentile(obs, [25, 75])
    # sklearn already clips the grid to the 5th-95th percentile, so the full-grid
    # swing is never extrapolation. The honest question is how much of that swing
    # survives in the interquartile band, where the bulk of providers actually sit.
    inside = (xs >= p25) & (xs <= p75)
    ys_in = ys[inside] if inside.sum() > 1 else ys

    for x, y in zip(xs, ys):
        rows.append({"feature": feat, "importance_rank": rank,
                     "grid_value": x, "pdp_prob_fraud": y,
                     "in_observed_iqr": bool(p25 <= x <= p75)})

    diffs = np.diff(ys)
    tol = 1e-6
    direction = ("increasing" if (diffs >= -tol).all() and diffs.max() > tol else
                 "decreasing" if (diffs <= tol).all() and diffs.min() < -tol else
                 "flat" if np.abs(diffs).max() <= tol else "mixed")
    summary.append({
        "feature": feat,
        "importance_rank": rank,
        "perm_importance_ap_drop": float(imp[feat]),
        "pdp_min": float(ys.min()),
        "pdp_max": float(ys.max()),
        "pdp_swing_full_grid": float(ys.max() - ys.min()),
        "pdp_swing_within_iqr": float(ys_in.max() - ys_in.min()),
        "pdp_at_min_grid": float(ys[0]),
        "pdp_at_max_grid": float(ys[-1]),
        "crosses_base_rate": bool(ys.min() < base_rate < ys.max()),
        "monotonicity": direction,
        "n_grid_points": int(len(xs)),
        "obs_p25": float(p25),
        "obs_p75": float(p75),
        "n_grid_points_in_iqr": int(inside.sum()),
    })

pd.DataFrame(rows).to_csv(f"{OUT}/stage2_pdp_curves.csv", index=False)
pd.DataFrame(summary).to_csv(f"{OUT}/stage2_pdp_summary.csv", index=False)


def git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=HERE,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


prov = {
    "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "script": "make_pdp_evidence.py",
    "git_commit": git("rev-parse", "HEAD"),
    "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
    "git_dirty": bool(git("status", "--porcelain")),
    "python": platform.python_version(),
    "sklearn": sklearn.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "seed": SEED,
    "model": "HistGradientBoostingClassifier(random_state=42)",
    "pdp_method": ("brute, predict_proba, grid_resolution=60, computed on the "
                   "validation split; sklearn clips the grid to the 5th-95th "
                   "percentile of each feature"),
    "n_features_used": len(FEATURES),
    "n_rows_after_join": int(len(df)),
    "n_train": int(len(tr)),
    "n_valid": int(len(va)),
    "train_base_rate": round(base_rate, 4),
    "valid_average_precision": round(float(base_ap), 4),
    "top6_features": top,
    "data_caveat": (
        "gold_provider_features.csv and gold_provider_labels.csv each hold 1000 "
        "providers but share only 221 provider_ids. The inner join keeps those 221, "
        "and that overlap is enriched for fraud: 31.7 percent positive inside the "
        "overlap against 4.6 percent outside it. Every number here is conditioned on "
        "that biased 221-provider subset, not on the full 5410-provider population."),
}
with open(f"{OUT}/stage2_pdp_provenance.json", "w") as fh:
    json.dump(prov, fh, indent=2)

print(f"join kept {len(df)} providers; train {len(tr)} valid {len(va)}; "
      f"base rate {base_rate:.4f}; AP {base_ap:.4f}")
print(pd.DataFrame(summary)[
    ["feature", "pdp_swing_full_grid", "pdp_swing_within_iqr",
     "monotonicity"]].to_string(index=False))
print("wrote stage2_pdp_curves.csv, stage2_pdp_summary.csv, stage2_pdp_provenance.json")
