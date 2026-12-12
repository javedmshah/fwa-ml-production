# Databricks notebook source
# MAGIC %md
# MAGIC # FWA M3: Data drift and prediction drift monitor
# MAGIC
# MAGIC Compares a **reference** Gold snapshot (the data the champion was trained on) with a **current** snapshot,
# MAGIC then writes the results to Delta tables that feed the AI/BI dashboard and the SQL Alert.
# MAGIC
# MAGIC * Feature drift: PSI (10 quantile bins + a missing-value bin), KS test, null-rate change, per feature.
# MAGIC * Prediction drift: champion score PSI, top-20 overlap (Jaccard), Spearman rank correlation.
# MAGIC * Decision: `retrain_recommended` is passed to the next job task (the retraining gate).
# MAGIC
# MAGIC Our dataset is a single historical snapshot, so no new data arrives by itself. The `current_source`
# MAGIC widget therefore supports two modes:
# MAGIC 1. `table:<name>@<version>` : a real second snapshot (for example Gold built on a later claims window).
# MAGIC 2. `inject:<scenario>` : a copy of the reference with **synthetic, documented drift** (`billing_inflation`,
# MAGIC    `volume_surge`, `population_shift`, `missing_values`, `upcoding`). Used to prove the monitor fires.
# MAGIC
# MAGIC The metric code is `src/fwa/drift.py`, the same code that runs in GitHub Actions on synthetic data.

# COMMAND ----------

dbutils.widgets.text("gold_table", "workspace.default.gold_provider_features")
dbutils.widgets.text("reference_version", "1")
dbutils.widgets.text("current_source", "inject:billing_inflation")
dbutils.widgets.text("model_uri", "models:/workspace.default.fwa_provider_ranker_m3@champion")
dbutils.widgets.text("metrics_table", "workspace.default.fwa_drift_metrics")
dbutils.widgets.text("runs_table", "workspace.default.fwa_drift_runs")
dbutils.widgets.text("experiment", "")

GOLD = dbutils.widgets.get("gold_table")
REF_VERSION = int(dbutils.widgets.get("reference_version"))
CURRENT_SOURCE = dbutils.widgets.get("current_source").strip()
MODEL_URI = dbutils.widgets.get("model_uri")
METRICS_TABLE = dbutils.widgets.get("metrics_table")
RUNS_TABLE = dbutils.widgets.get("runs_table")

# COMMAND ----------

import json
import os
import sys
import uuid
from datetime import datetime, timezone

import mlflow
import numpy as np
import pandas as pd

# The repo's src/ folder is next to notebooks/ in the Git folder and in the bundle deployment.
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))
from fwa.drift import feature_drift, prediction_drift, summarize  # noqa: E402
from fwa.synthetic import inject_drift  # noqa: E402

RUN_ID = uuid.uuid4().hex[:12]
RUN_AT = datetime.now(timezone.utc).isoformat(timespec="seconds")
mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Load reference and current snapshots

# COMMAND ----------

def read_version(table: str, version: int | None) -> pd.DataFrame:
    reader = spark.read
    if version is not None:
        reader = reader.option("versionAsOf", version)
    return reader.table(table).toPandas()


def id_column(df: pd.DataFrame) -> str:
    for c in ["provider_id", "Provider", "provider", "PROVIDER_ID"]:
        if c in df.columns:
            return c
    raise ValueError(f"No provider ID column in {list(df.columns)[:10]}")


ref = read_version(GOLD, REF_VERSION)
ID = id_column(ref)
injection = None
if CURRENT_SOURCE.startswith("inject:"):
    scenario = CURRENT_SOURCE.split(":", 1)[1]
    cur, injection = inject_drift(ref, scenario, id_col=ID)
    current_label = f"{GOLD}@v{REF_VERSION}+inject:{scenario}"
elif CURRENT_SOURCE.startswith("table:"):
    spec = CURRENT_SOURCE.split(":", 1)[1]
    name, _, ver = spec.partition("@")
    cur = read_version(name, int(ver) if ver else None)
    scenario, current_label = "real_snapshot", spec
else:
    raise ValueError("current_source must start with 'inject:' or 'table:'")

print(f"reference {GOLD}@v{REF_VERSION}: {ref.shape}; current {current_label}: {cur.shape}")
if injection:
    print(json.dumps(injection, indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Load the champion and its feature list (from the model signature)

# COMMAND ----------

info = mlflow.models.get_model_info(MODEL_URI)
FEATURES = info.signature.inputs.input_names() if info.signature else \
    [c for c in ref.columns if c != ID and pd.api.types.is_numeric_dtype(ref[c])]
missing = [f for f in FEATURES if f not in ref.columns or f not in cur.columns]
assert not missing, f"Snapshots are missing model features: {missing}"
pyfunc = mlflow.pyfunc.load_model(MODEL_URI)
client = mlflow.MlflowClient()
alias = MODEL_URI.rsplit("@", 1)[-1] if "@" in MODEL_URI else None
model_version = client.get_model_version_by_alias(MODEL_URI.split("/")[1].split("@")[0], alias).version if alias \
    else MODEL_URI.rsplit("/", 1)[-1]
print(f"champion version {model_version}, {len(FEATURES)} features")


def score(df: pd.DataFrame) -> np.ndarray:
    out = np.asarray(pyfunc.predict(df[FEATURES].astype(float)))
    return out[:, 1] if out.ndim == 2 else out.ravel()


ref_scores, cur_scores = score(ref), score(cur)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Feature drift and prediction drift

# COMMAND ----------

report = feature_drift(ref, cur, FEATURES)
# With injected drift the provider set is identical, so an unchanged run would give Jaccard 1.0.
# For a real later snapshot, set the baseline from a no-drift calibration run (see M3 report).
baseline = 1.0 if injection else None
pred = prediction_drift(ref[ID], ref_scores, cur[ID], cur_scores, k=20, jaccard_baseline=baseline)

# Importance from the previous monitoring run is not required: use the model's own ranking of
# features if it is an sklearn HGB/LR pipeline, otherwise treat every feature as important.
top_features = None
try:
    from sklearn.inspection import permutation_importance
    sk = mlflow.sklearn.load_model(MODEL_URI)
    sample = ref.sample(min(800, len(ref)), random_state=0)
    proxy_label = (score(sample) > np.quantile(ref_scores, 0.9)).astype(int)  # no labels needed in monitoring
    imp = permutation_importance(sk, sample[FEATURES].astype(float), proxy_label, n_repeats=3, random_state=0,
                                 scoring="average_precision")
    top_features = list(pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False).index[:10])
except Exception as exc:  # noqa: BLE001
    print("importance skipped:", exc)

summary = summarize(report, pred, top_features=top_features)
display(report)
print(json.dumps({**summary, "prediction_drift": pred, "top_features": top_features}, indent=2, default=float))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Write to Delta (dashboard + alert source) and MLflow

# COMMAND ----------

trace = {"run_id": RUN_ID, "run_at_utc": RUN_AT, "reference": f"{GOLD}@v{REF_VERSION}", "current": current_label,
         "scenario": scenario, "model_uri": MODEL_URI, "model_version": str(model_version)}
metrics_df = report.assign(**trace)
spark.createDataFrame(metrics_df).write.mode("append").option("mergeSchema", "true").saveAsTable(METRICS_TABLE)

run_row = pd.DataFrame([{**trace,
    "overall_status": summary["overall_status"], "n_alert": summary["n_alert"], "n_warn": summary["n_warn"],
    "max_psi": summary["max_psi"], "score_psi": pred["score_psi"], "top20_jaccard": pred["top20_jaccard"],
    "rank_spearman_common": pred["rank_spearman_common"], "data_quality_issue": summary["data_quality_issue"],
    "retrain_recommended": summary["retrain_recommended"], "reasons": json.dumps(summary["reasons"]),
    "alert_features": json.dumps(summary["alert_features"]), "injection": json.dumps(injection)}])
spark.createDataFrame(run_row).write.mode("append").option("mergeSchema", "true").saveAsTable(RUNS_TABLE)

experiment = dbutils.widgets.get("experiment") or \
    f"/Users/{spark.sql('select current_user()').first()[0]}/fwa_m3_monitoring"
mlflow.set_experiment(experiment)
with mlflow.start_run(run_name=f"drift_{scenario}_{RUN_ID}"):
    mlflow.set_tags(trace)
    mlflow.log_metrics({"max_psi": summary["max_psi"], "n_alert": summary["n_alert"], "n_warn": summary["n_warn"],
                        "score_psi": pred["score_psi"], "top20_jaccard": pred["top20_jaccard"]})
    mlflow.log_dict({"summary": summary, "prediction_drift": pred, "injection": injection}, "drift_summary.json")
    mlflow.log_table(report, "drift_report.json")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Partial dependence of the drifted features
# MAGIC Drift only matters if it moves providers along a steep part of the model's response curve.

# COMMAND ----------

try:
    import matplotlib.pyplot as plt
    from sklearn.inspection import partial_dependence
    sk = mlflow.sklearn.load_model(MODEL_URI)
    feats = (summary["alert_features"] + summary["warn_features"] + (top_features or []))
    feats = [f for f in dict.fromkeys(feats) if f in FEATURES and not f.startswith("log_")][:3]
    X = ref[FEATURES].astype(float).sample(min(800, len(ref)), random_state=0)
    fig, axes = plt.subplots(1, len(feats), figsize=(5 * len(feats), 3.6), squeeze=False)
    for ax, f in zip(axes[0], feats):
        lo, hi = np.nanpercentile(pd.concat([ref[f], cur[f]]).astype(float), [1, 99])
        grid = np.linspace(lo, hi, 40)
        res = partial_dependence(sk, X, [f], kind="average", custom_values={f: grid})
        ax.plot(grid, res["average"][0], color="black", lw=2)
        ax.set_ylim(0, 1); ax.set_title(f); ax.set_ylabel("predicted risk")
        ax2 = ax.twinx(); hb = np.linspace(lo, hi, 30)
        ax2.hist(ref[f].clip(lo, hi), bins=hb, alpha=.3, density=True, label="reference")
        ax2.hist(cur[f].clip(lo, hi), bins=hb, alpha=.3, density=True, color="tab:red", label="current")
        ax2.set_yticks([]); ax2.set_ylim(0, ax2.get_ylim()[1] * 3); ax2.legend(fontsize=7)
    fig.tight_layout()
    display(fig)
    with mlflow.start_run(run_name=f"pdp_{scenario}_{RUN_ID}"):
        mlflow.set_tags(trace)
        mlflow.log_figure(fig, "pdp_drift.png")
except Exception as exc:  # noqa: BLE001
    print("PDP skipped:", exc)

# COMMAND ----------

# Pass the decision to the next task of the Lakeflow Job (condition task -> retraining gate).
try:
    dbutils.jobs.taskValues.set("retrain_recommended", str(summary["retrain_recommended"]).lower())
    dbutils.jobs.taskValues.set("overall_status", summary["overall_status"])
    dbutils.jobs.taskValues.set("drift_run_id", RUN_ID)
except Exception:  # noqa: BLE001  (interactive run, not inside a job)
    pass
dbutils.notebook.exit(json.dumps({"run_id": RUN_ID, "status": summary["overall_status"],
                                  "retrain_recommended": summary["retrain_recommended"]}))
