# Databricks notebook source
# MAGIC %md
# MAGIC # FWA M3: Automated retraining with a quality gate, promotion and rollback
# MAGIC
# MAGIC Runs as the second task of the `fwa_m3_monitor_and_retrain` Lakeflow Job, only when the drift task set
# MAGIC `retrain_recommended = true`. It can also be run by hand.
# MAGIC
# MAGIC 1. Load the newest Gold snapshot, the labels and the **frozen provider split** (no provider changes sets).
# MAGIC 2. Train both candidates (LR, HGB) on train; pick the best on validation PR-AUC.
# MAGIC 3. Score the **current champion on the same validation data**; apply the gate in `src/fwa/model.py`.
# MAGIC 4. Pass: register a new UC model version, move `@champion`, keep `@previous_champion`, redeploy serving.
# MAGIC    Fail: register nothing as champion; the old champion keeps serving. Every decision goes to a Delta audit table.
# MAGIC    Demo runs on injected drift (`current_source = inject:...`) run the gate and log it, but never move `@champion`.
# MAGIC 5. `action = rollback` moves `@champion` back to `@previous_champion` (one click restore).

# COMMAND ----------

dbutils.widgets.dropdown("action", "retrain", ["retrain", "rollback"])
dbutils.widgets.text("gold_table", "workspace.default.gold_provider_features")
dbutils.widgets.text("gold_version", "")  # empty = latest
dbutils.widgets.text("current_source", "")  # optional 'inject:<scenario>' to retrain on the drifted demo copy
dbutils.widgets.text("labels_table", "workspace.default.gold_provider_labels")
dbutils.widgets.text("split_table", "workspace.default.provider_split")
dbutils.widgets.text("model_name", "workspace.default.fwa_provider_ranker_m3")
dbutils.widgets.text("serving_endpoint", "fwa-provider-ranker")
dbutils.widgets.dropdown("deploy", "false", ["false", "true"])
dbutils.widgets.text("audit_table", "workspace.default.fwa_model_promotions")
dbutils.widgets.text("experiment", "")
dbutils.widgets.text("git_sha", "")  # the bundle job passes ${bundle.git.commit}

ACTION = dbutils.widgets.get("action")
MODEL_NAME = dbutils.widgets.get("model_name")
AUDIT_TABLE = dbutils.widgets.get("audit_table")
ENDPOINT = dbutils.widgets.get("serving_endpoint")
DEPLOY = dbutils.widgets.get("deploy") == "true"

# COMMAND ----------

import json
import os
import subprocess
import sys
import uuid
from dataclasses import asdict
from datetime import datetime, timezone

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))
from fwa.evaluate import quality_metrics  # noqa: E402
from fwa.model import GateConfig, data_fingerprint, quality_gate, train_and_select  # noqa: E402
from fwa.synthetic import inject_drift  # noqa: E402

mlflow.set_registry_uri("databricks-uc")
client = mlflow.MlflowClient()
RUN_AT = datetime.now(timezone.utc).isoformat(timespec="seconds")
EVENT_ID = uuid.uuid4().hex[:12]
try:
    DRIFT_RUN = dbutils.jobs.taskValues.get(taskKey="drift_check", key="drift_run_id", debugValue="manual")
except Exception:  # noqa: BLE001
    DRIFT_RUN = "manual"


def audit(row: dict) -> None:
    base = {"event_id": EVENT_ID, "at_utc": RUN_AT, "model_name": MODEL_NAME, "drift_run_id": DRIFT_RUN}
    spark.createDataFrame(pd.DataFrame([{**base, **{k: (json.dumps(v, default=float) if isinstance(v, (dict, list))
                                                       else v) for k, v in row.items()}}]).astype(str)) \
        .write.mode("append").option("mergeSchema", "true").saveAsTable(AUDIT_TABLE)


def alias_version(alias: str):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias).version
    except Exception:  # noqa: BLE001
        return None


def redeploy(version: str) -> str:
    """Point the serving endpoint at `version` only if it serves something else (alias moves do not redeploy)."""
    if not DEPLOY:
        return "skipped (deploy=false)"
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.serving import ServedEntityInput
    w = WorkspaceClient()
    ep = w.serving_endpoints.get(ENDPOINT)
    served = [e.entity_version for e in (ep.config.served_entities or [])]
    if served == [str(version)]:
        return f"endpoint already serves v{version}"
    w.serving_endpoints.update_config(name=ENDPOINT, served_entities=[ServedEntityInput(
        entity_name=MODEL_NAME, entity_version=str(version), workload_size="Small", scale_to_zero_enabled=True)])
    return f"endpoint updated from {served} to v{version}"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Rollback path

# COMMAND ----------

if ACTION == "rollback":
    current, previous = alias_version("champion"), alias_version("previous_champion")
    assert previous, "No @previous_champion alias to roll back to"
    client.set_registered_model_alias(MODEL_NAME, "champion", previous)
    client.set_registered_model_alias(MODEL_NAME, "previous_champion", current)
    msg = redeploy(previous)
    audit({"action": "rollback", "from_version": current, "to_version": previous, "deploy": msg,
           "reasons": ["manual rollback"]})
    print(f"Rolled back @champion v{current} -> v{previous}; {msg}")
    dbutils.notebook.exit(json.dumps({"action": "rollback", "champion": previous}))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Data: newest Gold + labels + frozen split

# COMMAND ----------

def pick(df, names, what):
    for n in names:
        if n in df.columns:
            return n
    raise ValueError(f"Missing {what}; expected one of {names}, found {list(df.columns)}")


gold_table = dbutils.widgets.get("gold_table")
gv = dbutils.widgets.get("gold_version").strip()
reader = spark.read.option("versionAsOf", int(gv)) if gv else spark.read
gold = reader.table(gold_table).toPandas()
gold_version = gv or str(spark.sql(f"DESCRIBE HISTORY {gold_table} LIMIT 1").first()["version"])
gid = pick(gold, ["provider_id", "Provider", "provider"], "gold provider id")

source = dbutils.widgets.get("current_source").strip()
injection = None
if source.startswith("inject:"):
    gold, injection = inject_drift(gold, source.split(":", 1)[1], id_col=gid)

labels = spark.table(dbutils.widgets.get("labels_table")).toPandas()
lid = pick(labels, ["provider_id", "Provider", "provider"], "labels provider id")
lcol = pick(labels, ["label", "is_potential_fraud", "PotentialFraud", "potential_fraud"], "label")
labels = labels.assign(_pid=labels[lid].astype(str).str.strip(),
                       _y=labels[lcol].map(lambda v: 1 if str(v).strip().lower() in ("1", "yes", "true") else 0))

split = spark.table(dbutils.widgets.get("split_table")).toPandas()
sid = pick(split, ["provider_id", "Provider", "provider"], "split provider id")
scol = pick(split, ["split", "split_set", "set"], "split column")
split = split.assign(_pid=split[sid].astype(str).str.strip(),
                     _split=split[scol].astype(str).str.strip().str.lower()
                     .replace({"val": "validation", "valid": "validation"}))

champ_version = alias_version("champion")
champ_uri = f"models:/{MODEL_NAME}@champion"
info = mlflow.models.get_model_info(champ_uri)
FEATURES = info.signature.inputs.input_names()
BANNED = {"provider", "provider_id", "potentialfraud", "label", "race", "gender", "state", "county"}
assert not BANNED & {f.lower() for f in FEATURES}, "banned column used as a model input"

data = (gold.assign(_pid=gold[gid].astype(str).str.strip())
        .merge(labels[["_pid", "_y"]], on="_pid", how="inner", validate="one_to_one")
        .merge(split[["_pid", "_split"]], on="_pid", how="inner", validate="one_to_one"))
parts = {s: data[data["_split"] == s] for s in ["train", "validation", "test"]}
for s, d in parts.items():
    print(s, len(d), "positives", int(d["_y"].sum()))
    assert len(d) > 0 and d["_y"].sum() > 0, f"split '{s}' is empty or has no positives; check {scol} values"
Xtr, ytr = parts["train"][FEATURES].astype(float), parts["train"]["_y"].to_numpy()
Xva, yva, idva = parts["validation"][FEATURES].astype(float), parts["validation"]["_y"].to_numpy(), parts["validation"]["_pid"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Train candidates, evaluate champion on the same validation data, apply the gate

# COMMAND ----------

experiment = dbutils.widgets.get("experiment") or \
    f"/Users/{spark.sql('select current_user()').first()[0]}/fwa_m3_retraining"
mlflow.set_experiment(experiment)

champ_model = mlflow.pyfunc.load_model(champ_uri)
champ_scores = np.asarray(champ_model.predict(Xva))
champ_scores = champ_scores[:, 1] if champ_scores.ndim == 2 else champ_scores.ravel()
champ_metrics = quality_metrics(yva, champ_scores, idva)

cand_name, candidate, cand_results = train_and_select(Xtr, ytr, Xva, yva, idva)
cfg = GateConfig()
decision = quality_gate(cand_results[cand_name], champ_metrics, cfg, FEATURES, FEATURES)
print("champion", champ_version, json.dumps(champ_metrics, indent=1))
print("candidate", cand_name, json.dumps(cand_results[cand_name], indent=1))
print("GATE:", decision.promote, decision.reasons)

# Safety: a model trained on injected (synthetic) drift must never replace the real champion.
# The gate result is still logged to MLflow and the audit table, so the demo evidence is kept.
DEMO_ONLY = injection is not None
if DEMO_ONLY and decision.promote:
    decision.reasons.append("demo run on injected drift: gate passed, but the model is not registered "
                            "and @champion is not moved")
    decision.promote = False

git_sha = dbutils.widgets.get("git_sha").strip()
if not git_sha:  # run by hand from a Git folder
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        git_sha = "unknown"
tags = {"gold_table": gold_table, "gold_version": gold_version, "injection": json.dumps(injection),
        "training_data_sha256": data_fingerprint(parts["train"][FEATURES]), "git_sha": git_sha,
        "drift_run_id": DRIFT_RUN, "trigger": "drift" if DRIFT_RUN != "manual" else "manual",
        "gate_promote": str(decision.promote), "demo_only": str(DEMO_ONLY),
        "previous_champion": str(champ_version)}

with mlflow.start_run(run_name=f"retrain_{cand_name}_{EVENT_ID}") as run:
    mlflow.set_tags(tags)
    mlflow.log_params({"algorithm": cand_name, **{f"gate_{k}": v for k, v in asdict(cfg).items()}})
    mlflow.log_metrics({f"val_{k}": v for k, v in cand_results[cand_name].items() if isinstance(v, (int, float))})
    mlflow.log_metrics({f"champion_val_{k}": v for k, v in champ_metrics.items() if isinstance(v, (int, float))})
    mlflow.log_dict({"promote": decision.promote, "reasons": decision.reasons}, "gate_decision.json")
    new_version = None
    if decision.promote:
        # artifact_path works on MLflow 2 and 3; predict_proba so serving returns probabilities (M1 lesson).
        mv = mlflow.sklearn.log_model(candidate, artifact_path="model",
                                      signature=infer_signature(Xva, candidate.predict_proba(Xva)),
                                      input_example=Xva.head(3), pyfunc_predict_fn="predict_proba",
                                      registered_model_name=MODEL_NAME)
        new_version = getattr(mv, "registered_model_version", None) or max(
            int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Promote (or not) and audit

# COMMAND ----------

if decision.promote:
    client.set_registered_model_alias(MODEL_NAME, "previous_champion", champ_version)
    client.set_registered_model_alias(MODEL_NAME, "champion", new_version)
    for k, v in tags.items():
        client.set_model_version_tag(MODEL_NAME, new_version, k, v)
    deploy_msg = redeploy(new_version)
else:
    deploy_msg = "no change: champion keeps serving"

audit({"action": "retrain", "promote": decision.promote, "from_version": champ_version,
       "to_version": new_version or champ_version, "candidate_algorithm": cand_name,
       "candidate_metrics": cand_results[cand_name], "champion_metrics": champ_metrics,
       "reasons": decision.reasons, "deploy": deploy_msg, "mlflow_run_id": run.info.run_id, **tags})
display(spark.table(AUDIT_TABLE).orderBy("at_utc", ascending=False).limit(10))
dbutils.notebook.exit(json.dumps({"promote": decision.promote, "champion": new_version or champ_version}))
