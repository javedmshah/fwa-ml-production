# Databricks notebook source
# MAGIC %md
# MAGIC # FWA M3: Register a champion for the M3 jobs (one-time setup)
# MAGIC
# MAGIC The M3 drift and retraining jobs need a `@champion` model they are allowed to read and update.
# MAGIC The M1 model (`workspace.default.fwa_provider_ranker`) belongs to another team member, so this
# MAGIC notebook trains an equivalent champion with the **same M1 recipe** and registers it under its own name.
# MAGIC
# MAGIC * Data: Gold (pinned Delta version), the Kaggle Train labels and the **frozen provider split** from M1.
# MAGIC * Features: every numeric Gold column except IDs and banned columns (the same 42 features as M1).
# MAGIC * Models: logistic regression and gradient boosting from `src/fwa/model.py`; pick the best on validation PR-AUC.
# MAGIC * The test set is scored once, after the choice, and only reported.
# MAGIC * Logged with `pyfunc_predict_fn="predict_proba"` so scores are probabilities (M1 lesson).
# MAGIC
# MAGIC Safe to rerun: if the model already has a `@champion`, it stops unless `force = true`.

# COMMAND ----------

dbutils.widgets.text("gold_table", "workspace.default.gold_provider_features")
dbutils.widgets.text("gold_version", "1")
dbutils.widgets.text("labels_table", "workspace.default.gold_provider_labels")
dbutils.widgets.text("split_table", "workspace.default.provider_split")
dbutils.widgets.text("model_name", "workspace.default.fwa_provider_ranker_m3")
dbutils.widgets.dropdown("force", "false", ["false", "true"])
dbutils.widgets.text("experiment", "")
dbutils.widgets.text("git_sha", "")  # the bundle job passes ${bundle.git.commit}

GOLD = dbutils.widgets.get("gold_table")
GOLD_VERSION = int(dbutils.widgets.get("gold_version"))
MODEL_NAME = dbutils.widgets.get("model_name")
FORCE = dbutils.widgets.get("force") == "true"

# COMMAND ----------

import json
import os
import subprocess
import sys

import mlflow
import pandas as pd
from mlflow.models import infer_signature

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))
from fwa.evaluate import quality_metrics  # noqa: E402
from fwa.model import data_fingerprint, train_and_select  # noqa: E402

mlflow.set_registry_uri("databricks-uc")
client = mlflow.MlflowClient()

try:
    existing = client.get_model_version_by_alias(MODEL_NAME, "champion").version
except Exception:  # noqa: BLE001
    existing = None
if existing and not FORCE:
    print(f"{MODEL_NAME}@champion already exists (v{existing}); nothing to do. Set force=true to retrain.")
    dbutils.notebook.exit(json.dumps({"champion": existing, "created": False}))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Data: Gold (pinned version) + labels + frozen split

# COMMAND ----------


def pick(df, names, what):
    for n in names:
        if n in df.columns:
            return n
    raise ValueError(f"Missing {what}; expected one of {names}, found {list(df.columns)}")


gold = spark.read.option("versionAsOf", GOLD_VERSION).table(GOLD).toPandas()
gid = pick(gold, ["provider_id", "Provider", "provider"], "gold provider id")

labels = spark.table(dbutils.widgets.get("labels_table")).toPandas()
lid = pick(labels, ["provider_id", "Provider", "provider"], "labels provider id")
lcol = pick(labels, ["label", "is_potential_fraud", "PotentialFraud", "potential_fraud"], "label")

split = spark.table(dbutils.widgets.get("split_table")).toPandas()
sid = pick(split, ["provider_id", "Provider", "provider"], "split provider id")
scol = pick(split, ["split", "split_set", "set"], "split column")

BANNED = {"provider", "provider_id", "potentialfraud", "potential_fraud", "is_potential_fraud", "label",
          "race", "gender", "state", "county"}
FEATURES = [c for c in gold.columns
            if c != gid and c.lower() not in BANNED and pd.api.types.is_numeric_dtype(gold[c])]
print(len(FEATURES), "features:", FEATURES)

data = (gold.assign(_pid=gold[gid].astype(str).str.strip())
        .merge(labels.assign(_pid=labels[lid].astype(str).str.strip(),
                             _y=labels[lcol].map(lambda v: 1 if str(v).strip().lower() in ("1", "yes", "true")
                                                 else 0))[["_pid", "_y"]],
               on="_pid", how="inner", validate="one_to_one")
        .merge(split.assign(_pid=split[sid].astype(str).str.strip(),
                            _split=split[scol].astype(str).str.strip().str.lower()
                            .replace({"val": "validation", "valid": "validation"}))[["_pid", "_split"]],
               on="_pid", how="inner", validate="one_to_one"))
parts = {s: data[data["_split"] == s] for s in ["train", "validation", "test"]}
for s, d in parts.items():
    print(s, len(d), "positives", int(d["_y"].sum()))
    assert len(d) > 0 and d["_y"].sum() > 0, f"split '{s}' is empty or has no positives"

X = {s: d[FEATURES].astype(float) for s, d in parts.items()}
y = {s: d["_y"].to_numpy() for s, d in parts.items()}
ids = {s: d["_pid"] for s, d in parts.items()}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Train, choose on validation, report test once, register as @champion

# COMMAND ----------

name, model, results = train_and_select(X["train"], y["train"], X["validation"], y["validation"],
                                        ids["validation"])
test_metrics = quality_metrics(y["test"], model.predict_proba(X["test"])[:, 1], ids["test"])
for n, r in results.items():
    print(f"{n:24} val PR-AUC {r['pr_auc']:.3f}  P@20 {r['precision_at_20']:.2f}")
print(f"chosen: {name}; test PR-AUC {test_metrics['pr_auc']:.3f}  P@20 {test_metrics['precision_at_20']:.2f}")

git_sha = dbutils.widgets.get("git_sha").strip()
if not git_sha:  # run by hand from a Git folder
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        git_sha = "unknown"
tags = {"gold_table": GOLD, "gold_version": str(GOLD_VERSION),
        "training_data_sha256": data_fingerprint(parts["train"][FEATURES]), "git_sha": git_sha,
        "trigger": "m3_bootstrap", "recipe": "same as M1 (src/fwa/model.py)",
        "note": "M3 copy of the M1 champion; the M1 model is owned by another team member"}

experiment = dbutils.widgets.get("experiment") or \
    f"/Users/{spark.sql('select current_user()').first()[0]}/fwa_m3_retraining"
mlflow.set_experiment(experiment)
with mlflow.start_run(run_name=f"bootstrap_{name}") as run:
    mlflow.set_tags(tags)
    mlflow.log_param("algorithm", name)
    mlflow.log_param("n_features", len(FEATURES))
    mlflow.log_metrics({f"val_{k}": v for k, v in results[name].items() if isinstance(v, (int, float))})
    mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, (int, float))})
    mv = mlflow.sklearn.log_model(model, artifact_path="model",
                                  signature=infer_signature(X["validation"], model.predict_proba(X["validation"])),
                                  input_example=X["validation"].head(3), pyfunc_predict_fn="predict_proba",
                                  registered_model_name=MODEL_NAME)
    version = getattr(mv, "registered_model_version", None) or max(
        int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))

client.set_registered_model_alias(MODEL_NAME, "champion", version)
for k, v in tags.items():
    client.set_model_version_tag(MODEL_NAME, str(version), k, v)
client.set_model_version_tag(MODEL_NAME, str(version), "mlflow_run_id", run.info.run_id)
print(f"Registered {MODEL_NAME} v{version} as @champion (run {run.info.run_id})")
dbutils.notebook.exit(json.dumps({"champion": str(version), "created": True, "algorithm": name}))
