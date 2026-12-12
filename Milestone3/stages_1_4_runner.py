# Databricks notebook source
# MAGIC %md
# MAGIC # Milestone 3 - Stages 1-4
# MAGIC Stage 1 global feature analysis - Stage 2 explainability (PDP/ALE/SHAP/permutation)
# MAGIC - Stage 3 feature ablation - Stage 4 drift sensitivity.
# MAGIC
# MAGIC Runs on Databricks (Spark tables) or locally (gold CSVs) - the loader picks automatically.

# COMMAND ----------
import json, os, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore")

ROOT = os.environ.get(
    "FWA_ROOT",
    "/Users/irfanshaik/Desktop/Coursework/Fall_2026/ML_In_Production/ResearchProject")
OUT  = os.path.join(ROOT, "Milestone3", "outputs")
os.makedirs(OUT, exist_ok=True)
SEED = 42

# ---------------- STAGE 1: global feature analysis ----------------
def load():
    """Spark tables on Databricks, gold CSVs locally. Returns (features, labels, split|None)."""
    try:
        spark  # noqa: F821  provided by Databricks
    except NameError:
        f = pd.read_csv(f"{ROOT}/gold_provider_features.csv")
        l = pd.read_csv(f"{ROOT}/gold_provider_labels.csv")
        print("loader: local CSV")
        return f, l, None
    f = spark.read.table("workspace.default.gold_provider_features").toPandas()  # noqa: F821
    l = spark.read.table("workspace.default.irfan_provider_labels").toPandas()   # noqa: F821
    try:
        s = spark.read.table("workspace.default.provider_split").toPandas()      # noqa: F821
    except Exception as e:
        print("loader: no provider_split table, will use a stratified split -", e)
        s = None
    print("loader: Spark tables")
    return f, l, s

features, labels, split = load()

# normalise the label column across the two schemas
if "is_potential_fraud" in labels.columns:
    labels["label"] = labels["is_potential_fraud"].astype(int)
elif "PotentialFraud" in labels.columns:
    labels["label"] = (labels["PotentialFraud"].astype(str).str.strip().str.lower()
                       .map({"yes": 1, "no": 0}))
else:
    raise KeyError(f"no recognised label column in {list(labels.columns)}")

# normalise the join key across the two schemas
PK = "provider_id" if "provider_id" in labels.columns else "Provider"
labels = labels.rename(columns={PK: "provider_id"})
df = features.merge(labels[["provider_id", "label"]], on="provider_id", how="inner")
if df["label"].isna().any():
    raise ValueError("unmapped label values after normalisation")

print("=" * 78); print("STAGE 1  GLOBAL FEATURE ANALYSIS"); print("=" * 78)
print(f"features {features.shape}  labels {labels.shape}  joined {df.shape}")
cov = len(df) / len(features)
print(f"join coverage: {len(df)}/{len(features)} providers = {cov:.1%}")
if cov < 0.95:
    print(f"  WARNING: {len(features) - len(df)} feature rows have no label and were dropped.")
    print(f"  label-file positive rate {labels['label'].mean():.1%} vs joined "
          f"{df['label'].mean():.1%} -- the overlap is NOT a random sample.")
print("label balance:", df['label'].value_counts().to_dict(),
      f"= {df['label'].mean():.1%} positive")

LEAK = {"potentialfraud", "potential_fraud", "label", "is_fraud", "is_potential_fraud"}
NON_FEATURE = {"provider_id", "Provider", "Provider_s", "split", "label", "label_source",
               "size_band", "peer_group", "feature_set_version",
               "feature_window_start", "feature_window_end"}
FEATURES = [c for c in df.columns if c not in NON_FEATURE and c.lower() not in LEAK
            and pd.api.types.is_numeric_dtype(df[c])]
print(f"\n{len(FEATURES)} numeric features retained after leakage/ID guard")
print("excluded non-numeric / metadata:",
      sorted(set(df.columns) - set(FEATURES) - {"provider_id", "label", "label_source"}))

df[FEATURES] = df[FEATURES].astype(float)   # PDP/ALE require float dtypes
prof = df[FEATURES].describe().T
prof["nulls"] = df[FEATURES].isna().sum()
prof["null_pct"] = (prof["nulls"] / len(df) * 100).round(2)
prof["skew"] = df[FEATURES].skew()
prof["zero_pct"] = ((df[FEATURES] == 0).sum() / len(df) * 100).round(2)
prof["n_unique"] = df[FEATURES].nunique()
prof["pt_biserial_corr"] = df[FEATURES].corrwith(df["label"])
prof = prof[["count", "mean", "std", "min", "50%", "max", "skew",
             "null_pct", "zero_pct", "n_unique", "pt_biserial_corr"]]
prof.to_csv(f"{OUT}/stage1_feature_profile.csv")
print(f"\nmissing values anywhere: {int(df[FEATURES].isna().sum().sum())}")
print("\nmost label-correlated features (point-biserial):")
print(prof["pt_biserial_corr"].abs().sort_values(ascending=False).head(10).round(3).to_string())
print("\nmost skewed features (long right tails -> drift-fragile):")
print(prof["skew"].sort_values(ascending=False).head(8).round(1).to_string())
print("\nconstant / near-constant features:")
nc = prof[prof["n_unique"] <= 2][["n_unique", "mean"]]
print(nc.to_string() if len(nc) else "  none")

# use the governed split table when present, else a stratified split
if split is not None:
    skey = "provider_id" if "provider_id" in split.columns else "Provider"
    split = split.rename(columns={skey: "provider_id"})
    df = df.merge(split[["provider_id", "split"]], on="provider_id", how="inner")
    print("\nsplit value counts:", df["split"].value_counts().to_dict())
    tr = df[df["split"].astype(str).str.lower() == "train"]
    va = df[df["split"].astype(str).str.lower().isin(["valid", "validation", "val"])]
    if len(tr) == 0 or len(va) == 0:
        raise ValueError(f"split names unrecognised: {df['split'].unique()}")
    print(f"split (from provider_split): train={len(tr)} valid={len(va)}")
else:
    tr, va = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df["label"])
    print(f"\nsplit (stratified 70/30, seed {SEED}): train={len(tr)} valid={len(va)}")
print(f"  pos rate train={tr['label'].mean():.3f} valid={va['label'].mean():.3f}")

X_tr, y_tr = tr[FEATURES], tr["label"]
X_va, y_va = va[FEATURES], va["label"]

def fit(cols):
    m = HistGradientBoostingClassifier(random_state=SEED)
    m.fit(X_tr[cols], y_tr); return m

def score(m, X, y):
    p = m.predict_proba(X)[:, 1]
    return {"AP": average_precision_score(y, p), "AUC": roc_auc_score(y, p)}

model = fit(FEATURES)
baseline = score(model, X_va, y_va)
print(f"\nvalidation baseline: AP={baseline['AP']:.4f}  AUC={baseline['AUC']:.4f}")

# ---------------- STAGE 2: explainability ----------------
print("\n" + "=" * 78); print("STAGE 2  MODEL EXPLAINABILITY"); print("=" * 78)
pi = permutation_importance(model, X_va, y_va, scoring="average_precision",
                            n_repeats=10, random_state=SEED)
imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)
istd = pd.Series(pi.importances_std, index=FEATURES)
tbl = pd.DataFrame({"perm_imp_AP": imp, "std": istd[imp.index]})
tbl.to_csv(f"{OUT}/stage2_permutation_importance.csv")
print("permutation importance (drop in validation AP), top 15:")
print(tbl.head(15).round(4).to_string())
print(f"\nfeatures with <=0 importance: {(imp <= 0).sum()}/{len(imp)}")

top = imp.head(6).index.tolist()
print("top-6 used for PDP/ALE:", top)

PartialDependenceDisplay.from_estimator(model, X_va, top, kind="average",
                                        n_cols=3, random_state=SEED)
plt.suptitle("Stage 2: Partial Dependence (top 6 features)")
plt.tight_layout(); plt.savefig(f"{OUT}/stage2_pdp.png", dpi=110); plt.close()

shap_ok = False
try:
    import shap
    sv = shap.TreeExplainer(model).shap_values(X_va)
    shap.summary_plot(sv, X_va, max_display=15, show=False)
    plt.title("Stage 2: SHAP summary"); plt.tight_layout()
    plt.savefig(f"{OUT}/stage2_shap_summary.png", dpi=110, bbox_inches="tight"); plt.close()
    msv = np.abs(sv).mean(0)
    shap_rank = pd.Series(msv, index=FEATURES).sort_values(ascending=False)
    shap_rank.to_csv(f"{OUT}/stage2_shap_mean_abs.csv")
    shap_ok = True
    print("\nSHAP mean|value| top 10:"); print(shap_rank.head(10).round(4).to_string())
    print("\nagreement of top-10 sets (SHAP vs permutation):",
          len(set(shap_rank.head(10).index) & set(imp.head(10).index)), "/10")
except Exception as e:
    print("SHAP unavailable, permutation importance is the fallback:", e)

def ale_1d(m, X, feature, grid=40):
    x = X[feature].to_numpy(dtype=float)
    qs = np.unique(np.quantile(x, np.linspace(0, 1, grid + 1)))
    diffs, counts = [], []
    for lo, hi in zip(qs[:-1], qs[1:]):
        mask = (x >= lo) & (x <= hi) if lo == qs[0] else (x > lo) & (x <= hi)
        if mask.sum() == 0:
            diffs.append(0.0); counts.append(0); continue
        sub = X.loc[mask, FEATURES]
        d = (m.predict_proba(sub.assign(**{feature: hi}))[:, 1]
             - m.predict_proba(sub.assign(**{feature: lo}))[:, 1])
        diffs.append(d.mean()); counts.append(int(mask.sum()))
    diffs, counts = np.asarray(diffs), np.asarray(counts, float)
    ale = np.cumsum(diffs); ale -= np.average(ale, weights=counts)
    return (qs[:-1] + qs[1:]) / 2, ale

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
ale_ranges = {}
for ax, feat in zip(axes.ravel(), top):
    cents, ale = ale_1d(model, X_va, feat)
    ale_ranges[feat] = float(ale.max() - ale.min())
    ax.plot(cents, ale); ax.axhline(0, lw=.6, c="grey")
    ax.set_title(f"ALE: {feat}", fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/stage2_ale.png", dpi=110); plt.close()
print("\nALE effect range (max-min predicted-prob swing):")
for k, v in sorted(ale_ranges.items(), key=lambda kv: -kv[1]): print(f"  {k:<42} {v:.3f}")

# ---------------- STAGE 3: ablation ----------------
print("\n" + "=" * 78); print("STAGE 3  FEATURE ABLATION"); print("=" * 78)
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
for g, cols in GROUPS.items():
    missing = [c for c in cols if c not in FEATURES]
    if missing: print(f"  note: group '{g}' lists {missing} not in FEATURES")

rows = [{"removed": "none (baseline)", "n_feat": len(FEATURES),
         "AP": baseline["AP"], "AUC": baseline["AUC"], "dAP": 0.0, "dAUC": 0.0}]
for f in FEATURES:
    keep = [c for c in FEATURES if c != f]
    s = score(fit(keep), X_va[keep], y_va)
    rows.append({"removed": f, "n_feat": len(keep), "AP": s["AP"], "AUC": s["AUC"],
                 "dAP": s["AP"] - baseline["AP"], "dAUC": s["AUC"] - baseline["AUC"]})
for g, cols in GROUPS.items():
    keep = [c for c in FEATURES if c not in cols]
    s = score(fit(keep), X_va[keep], y_va)
    rows.append({"removed": f"GROUP: {g} ({len([c for c in cols if c in FEATURES])} cols)",
                 "n_feat": len(keep), "AP": s["AP"], "AUC": s["AUC"],
                 "dAP": s["AP"] - baseline["AP"], "dAUC": s["AUC"] - baseline["AUC"]})
# top-k only models
for k in (3, 5, 10, 20):
    keep = imp.head(k).index.tolist()
    s = score(fit(keep), X_va[keep], y_va)
    rows.append({"removed": f"KEEP-ONLY top-{k}", "n_feat": k, "AP": s["AP"], "AUC": s["AUC"],
                 "dAP": s["AP"] - baseline["AP"], "dAUC": s["AUC"] - baseline["AUC"]})

ablation = pd.DataFrame(rows)
ablation.to_csv(f"{OUT}/stage3_ablation.csv", index=False)
single = ablation[~ablation.removed.str.startswith(("GROUP", "KEEP", "none"))].sort_values("dAP")
print("\nSINGLE-feature removal, 10 most damaging:")
print(single.head(10).round(4).to_string(index=False))
print("\nSINGLE-feature removal, 5 most helpful to remove:")
print(single.tail(5).round(4).to_string(index=False))
print("\nGROUP removal:")
print(ablation[ablation.removed.str.startswith("GROUP")].sort_values("dAP").round(4).to_string(index=False))
print("\nKEEP-ONLY top-k:")
print(ablation[ablation.removed.str.startswith("KEEP")].round(4).to_string(index=False))

# ---------------- STAGE 4: drift sensitivity ----------------
print("\n" + "=" * 78); print("STAGE 4  DRIFT SENSITIVITY ANALYSIS"); print("=" * 78)

def psi(ref, cur, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3: return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-6, None), np.clip(c, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))

def band(p):
    return "none" if p < 0.1 else ("moderate" if p < 0.25 else "MAJOR")

drift_feats = top[:4]
SHIFTS = [("mean +10%", lambda s: s * 1.10), ("mean +25%", lambda s: s * 1.25),
          ("mean +50%", lambda s: s * 1.50), ("mean x2", lambda s: s * 2.00),
          ("variance x2", lambda s: s.mean() + (s - s.mean()) * 2),
          ("40% missing", lambda s: s.mask(
              np.random.default_rng(SEED).random(len(s)) < 0.40, np.nan)),
          ("shuffle (total decay)", lambda s: pd.Series(
              np.random.default_rng(SEED).permutation(s.values), index=s.index))]

drows = []
for feat in drift_feats:
    for name, fn in SHIFTS:
        Xd = X_va.copy(); Xd[feat] = fn(Xd[feat])
        s = score(model, Xd, y_va)
        ref, cur = X_va[feat].dropna(), Xd[feat].dropna()
        p = psi(ref.values, cur.values)
        ks = ks_2samp(ref.values, cur.values)
        drows.append({"feature": feat, "shift": name, "PSI": p, "PSI_band": band(p),
                      "KS": ks.statistic, "KS_p": ks.pvalue,
                      "AP": s["AP"], "dAP": s["AP"] - baseline["AP"],
                      "dAP_pct": (s["AP"] - baseline["AP"]) / baseline["AP"] * 100,
                      "AUC": s["AUC"], "dAUC": s["AUC"] - baseline["AUC"]})

# all top-4 drifted together
for name, fn in SHIFTS[:5]:
    Xd = X_va.copy()
    for feat in drift_feats: Xd[feat] = fn(Xd[feat])
    s = score(model, Xd, y_va)
    ps = [psi(X_va[f].dropna().values, Xd[f].dropna().values) for f in drift_feats]
    drows.append({"feature": "ALL top-4", "shift": name, "PSI": float(np.mean(ps)),
                  "PSI_band": band(float(np.mean(ps))), "KS": np.nan, "KS_p": np.nan,
                  "AP": s["AP"], "dAP": s["AP"] - baseline["AP"],
                  "dAP_pct": (s["AP"] - baseline["AP"]) / baseline["AP"] * 100,
                  "AUC": s["AUC"], "dAUC": s["AUC"] - baseline["AUC"]})

drift = pd.DataFrame(drows)
drift.to_csv(f"{OUT}/stage4_drift_sensitivity.csv", index=False)
print(f"drifted features: {drift_feats}")
print(f"PSI bands: <0.10 none | 0.10-0.25 moderate | >0.25 MAJOR\n")
print(drift[["feature", "shift", "PSI", "PSI_band", "KS", "AP", "dAP", "dAP_pct", "dAUC"]]
      .round(4).to_string(index=False))

print("\nPSI vs AP-loss correlation (detector usefulness):")
sub = drift[(drift.feature != "ALL top-4") & (drift.shift != "shuffle (total decay)")]
print(f"  pearson(PSI, -dAP) = {np.corrcoef(sub.PSI, -sub.dAP)[0,1]:.3f}")
print(f"  pearson(KS,  -dAP) = {np.corrcoef(sub.KS,  -sub.dAP)[0,1]:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for f in drift_feats:
    d = drift[drift.feature == f]
    ax[0].plot(d.PSI, d.dAP, "o-", label=f)
    ax[1].plot(d.PSI, d.dAUC, "o-", label=f)
for a, t in zip(ax, ("ΔAP", "ΔAUC")):
    a.axvline(0.1, ls="--", c="orange"); a.axvline(0.25, ls="--", c="red")
    a.axhline(0, lw=.6, c="grey"); a.set_xlabel("PSI (drift score)"); a.set_ylabel(t)
    a.set_title(f"Drift magnitude vs {t}"); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/stage4_drift_curves.png", dpi=110); plt.close()

json.dump({"baseline": baseline, "n_features": len(FEATURES),
           "n_train": len(tr), "n_valid": len(va), "shap": shap_ok,
           "top_features": top}, open(f"{OUT}/run_summary.json", "w"), indent=2)
print(f"\nartifacts written to {OUT}")
print("\n".join("  " + f for f in sorted(os.listdir(OUT))))
