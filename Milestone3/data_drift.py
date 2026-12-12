
# Databricks notebook source
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

features = spark.read.table("workspace.default.gold_provider_features").toPandas()
labels   = spark.read.table("workspace.default.irfan_provider_labels").toPandas()
split    = spark.read.table("workspace.default.provider_split").toPandas()

labels["label"] = labels["PotentialFraud"].str.strip().str.lower().map({"yes": 1, "no": 0})
df = (features
      .merge(labels[["Provider", "label"]], left_on="provider_id", right_on="Provider")
      .merge(split[["Provider", "split"]], left_on="provider_id", right_on="Provider",
             suffixes=("", "_s")))

print(df["split"].value_counts())          # confirm exact split names, then adjust below
tr = df[df["split"] == "train"]
va = df[df["split"].isin(["valid", "validation"])]   # pick the real validation name

# Leakage guard: never use label-like columns as features
LEAK = {"potentialfraud", "potential_fraud", "label", "is_fraud"}
NON_FEATURE = {"provider_id", "Provider", "Provider_s", "split", "label",
               "size_band", "peer_group", "feature_set_version",
               "feature_window_start", "feature_window_end"}
FEATURES = [c for c in df.columns
            if c not in NON_FEATURE and c.lower() not in LEAK
            and pd.api.types.is_numeric_dtype(df[c])]
print(len(FEATURES), "features")

X_tr, y_tr = tr[FEATURES], tr["label"]
X_va, y_va = va[FEATURES], va["label"]

def fit(cols):
    m = HistGradientBoostingClassifier(random_state=42)
    m.fit(X_tr[cols], y_tr)
    return m

def score(m, X, y):
    p = m.predict_proba(X)[:, 1]
    return {"AP": average_precision_score(y, p), "AUC": roc_auc_score(y, p)}

model = fit(FEATURES)
baseline = score(model, X_va, y_va)
print("validation baseline:", baseline)

# COMMAND ----------

from sklearn.inspection import permutation_importance

pi = permutation_importance(model, X_va, y_va,
                            scoring="average_precision", n_repeats=10, random_state=42)
imp = (pd.Series(pi.importances_mean, index=FEATURES)
       .sort_values(ascending=False))
print(imp.head(15))

# COMMAND ----------

from sklearn.inspection import PartialDependenceDisplay

top = imp.head(6).index.tolist()
PartialDependenceDisplay.from_estimator(model, X_va, top, kind="average")
plt.show()

# COMMAND ----------

try:
    import shap
    expl = shap.TreeExplainer(model)
    sv = expl.shap_values(X_va)
    shap.summary_plot(sv, X_va, max_display=15, show=True)
except Exception as e:
    print("SHAP unavailable, permutation importance is the fallback:", e)

# COMMAND ----------

def ale_1d(m, X, feature, grid=40):
    x = X[feature].to_numpy(dtype=float)
    qs = np.unique(np.quantile(x, np.linspace(0, 1, grid + 1)))
    diffs, counts = [], []
    for lo, hi in zip(qs[:-1], qs[1:]):
        mask = (x >= lo) & (x <= hi) if lo == qs[0] else (x > lo) & (x <= hi)
        if mask.sum() == 0:
            diffs.append(0.0); counts.append(0); continue
        sub = X.loc[mask, [c for c in FEATURES]]
        d = (m.predict_proba(sub.assign(**{feature: hi}))[:, 1]
             - m.predict_proba(sub.assign(**{feature: lo}))[:, 1])
        diffs.append(d.mean()); counts.append(int(mask.sum()))
    diffs, counts = np.asarray(diffs), np.asarray(counts, float)
    ale = np.cumsum(diffs)
    ale = ale - np.average(ale, weights=counts)
    return (qs[:-1] + qs[1:]) / 2, ale

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, feat in zip(axes.ravel(), top):
    cents, ale = ale_1d(model, X_va, feat)
    ax.plot(cents, ale)
    ax.set_title(f"ALE: {feat}")
plt.tight_layout(); plt.show()

# COMMAND ----------

GROUPS = {
    "volume":      ["n_claims", "n_inpatient_claims", "n_outpatient_claims",
                    "n_beneficiaries", "n_active_months", "claims_per_active_month",
                    "claims_per_beneficiary", "inpatient_share", "has_inpatient"],
    "dollar":      ["total_reimbursed", "inpatient_total_reimbursed",
                    "outpatient_total_reimbursed", "reimbursed_per_claim",
                    "inpatient_reimbursed_per_claim", "outpatient_reimbursed_per_claim",
                    "max_claim_reimbursed", "zero_reimbursed_share",
                    "outpatient_deductible_per_claim", "reimbursed_per_beneficiary"],
    "intensity":   ["avg_claim_days", "avg_inpatient_los", "diag_codes_per_claim",
                    "n_distinct_diag_codes", "proc_codes_per_inpatient_claim",
                    "n_distinct_drg_codes", "distinct_diag_codes_per_claim"],
    "physician":   ["n_attending_physicians", "operating_physician_share",
                    "multi_provider_physician_claim_share", "attending_physicians_per_claim"],
    "beneficiary": ["avg_beneficiary_age", "avg_chronic_conditions",
                    "renal_disease_share", "deceased_beneficiary_share",
                    "avg_providers_per_beneficiary"],
    "peer_rz":     [c for c in FEATURES if c.startswith("peer_rz")],
}

rows = [{"removed": "none (baseline)", "AP": baseline["AP"],
         "dAP": 0.0, "dAUC": 0.0}]
for f in FEATURES:
    keep = [c for c in FEATURES if c != f]
    s = score(fit(keep), X_va[keep], y_va)
    rows.append({"removed": f, "AP": s["AP"],
                 "dAP": s["AP"] - baseline["AP"],
                 "dAUC": s["AUC"] - baseline["AUC"]})
for g, cols in GROUPS.items():
    keep = [c for c in FEATURES if c not in cols]
    s = score(fit(keep), X_va[keep], y_va)
    rows.append({"removed": f"GROUP: {g} ({len(cols)} cols)", "AP": s["AP"],
                 "dAP": s["AP"] - baseline["AP"],
                 "dAUC": s["AUC"] - baseline["AUC"]})

ablation = pd.DataFrame(rows).sort_values("dAP")
print(ablation.head(20).to_string(index=False))
print(ablation.tail(10).to_string(index=False))