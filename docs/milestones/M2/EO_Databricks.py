# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # FWA Fairness: Equalized Odds at the global Top 20
# MAGIC This notebook *evaluates* the existing champion's frozen M1 test predictions.
# MAGIC It does not import Kaggle files, retrain, or rescore the model.
# MAGIC
# MAGIC Grouping axes:
# MAGIC - **Provider size**: XS (<10 claims), S (10-49), M (50-199), L (200+)
# MAGIC - **Service mix**: outpatient-only, has inpatient claims
# MAGIC
# MAGIC Positive = the benchmark's *historical PotentialFraud flag* (not adjudicated fraud).
# MAGIC Selected = ranked in the **same global top 20** of 812 test providers.
# MAGIC Equalized odds is evaluated separately for the two grouping axes.

# COMMAND ----------

from pyspark.sql import functions as F, Window
from pyspark.sql import DataFrame

# Existing Unity Catalog objects documented in the M1 pipeline walkthrough.
SCORES_TABLE = "workspace.default.test_cohort_scores"
SPLIT_TABLE = "workspace.default.provider_split"
GOLD_TABLE = "workspace.default.gold_provider_features"
GOLD_VERSION = 1  # Match dataset_snapshot_id of the frozen M1 scored cohort.

# Output objects: two Delta tables, ready to query from a dashboard or slide.
RATES_TABLE = "workspace.default.eo_group_rates_top20"
GAPS_TABLE = "workspace.default.eo_gaps_top20"

TOP_K = 20
EXPECTED_TEST_N = 812
EXPECTED_POSITIVES = 76
EXPECTED_TRUE_POSITIVES_IN_TOP_K = 19
# Update these three expectations together if you deliberately evaluate a new model/cohort.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Load the saved scores, frozen split, and matching feature snapshot
# MAGIC Avoid reading a newer Gold table version while evaluating older scores.

# COMMAND ----------

def chosen(df: DataFrame, names: list[str], what: str) -> str:
    """Return the first available column without silently guessing an unknown schema."""
    for candidate in names:
        if candidate in df.columns:
            return candidate
    raise ValueError(f"Missing {what}. Expected one of {names}; found {df.columns}")


def normalized_id(df: DataFrame, what: str) -> DataFrame:
    name = chosen(df, ["provider_id", "Provider", "provider", "PROVIDER_ID"],
                  f"provider ID in {what}")
    return df.withColumn("_provider_id", F.trim(F.col(name).cast("string")))


def binary_label(column):
    value = F.lower(F.trim(column.cast("string")))
    return (F.when(value.isin("1", "yes", "true"), F.lit(1))
             .when(value.isin("0", "no", "false"), F.lit(0))
             .otherwise(F.lit(None).cast("int")))


def validate_unique(df: DataFrame, what: str) -> None:
    summary = df.agg(F.count("*").alias("n"),
                     F.countDistinct("_provider_id").alias("unique_n"),
                     F.sum(F.col("_provider_id").isNull().cast("int")).alias("null_n")).first()
    if summary["n"] != summary["unique_n"] or summary["null_n"]:
        raise ValueError(f"{what}: duplicate or missing provider ID. Counts: {summary}")


scores_raw = normalized_id(spark.table(SCORES_TABLE), "saved scores")

# Record and validate source provenance before making an evaluation claim.
def unique_provenance_value(df: DataFrame, name: str):
    if name not in df.columns:
        return None
    vals = [r[0] for r in df.select(name).distinct().limit(3).collect()]
    if len(vals) != 1 or vals[0] is None:
        raise ValueError(f"Expected one non-null {name} in {SCORES_TABLE}; found {vals}")
    return str(vals[0])

model_version = unique_provenance_value(scores_raw, "model_version")
dataset_snapshot = unique_provenance_value(scores_raw, "dataset_snapshot_id")
if dataset_snapshot is not None and dataset_snapshot != f"{GOLD_TABLE}@v{GOLD_VERSION}":
    raise ValueError(
        f"Scored dataset_snapshot_id={dataset_snapshot}, but GOLD_VERSION={GOLD_VERSION}. "
        "Use the exact Gold snapshot that produced these scores."
    )
score_col = chosen(scores_raw, ["risk_score", "score", "fraud_score"], "risk score")
scores = scores_raw.select("_provider_id", F.col(score_col).cast("double").alias("risk_score"))
validate_unique(scores, "saved scores")

split_raw = normalized_id(spark.table(SPLIT_TABLE), "provider split")
split_col = chosen(split_raw, ["split", "dataset_split", "split_name"], "split assignment")
heldout_raw = split_raw.filter(F.lower(F.trim(F.col(split_col))) == F.lit("test"))
validate_unique(heldout_raw, "held-out test assignment")

# Use the frozen split's labels if recorded there; otherwise read the existing label table.
label_candidates = ["label", "is_potential_fraud", "PotentialFraud", "potential_fraud"]
label_in_split = next((c for c in label_candidates if c in heldout_raw.columns), None)
if label_in_split is not None:
    heldout = heldout_raw.select("_provider_id", binary_label(F.col(label_in_split)).alias("label"))
    print(f"Using frozen test labels from {SPLIT_TABLE}.{label_in_split}")
else:
    label_tables = ["workspace.default.irfan_provider_labels", "workspace.default.gold_provider_labels"]
    labels_raw = None
    errors = []
    for table_name in label_tables:
        try:
            labels_raw = normalized_id(spark.table(table_name), table_name)
            print(f"Using labels from {table_name}")
            break
        except Exception as exc:
            errors.append(f"{table_name}: {exc}")
    if labels_raw is None:
        raise ValueError("No label column in provider_split and neither documented label "
                         "table is accessible. " + "; ".join(errors))
    label_col = chosen(labels_raw, label_candidates, "historical PotentialFraud label")
    labels = labels_raw.select("_provider_id", binary_label(F.col(label_col)).alias("label"))
    validate_unique(labels, "labels table")
    heldout = heldout_raw.select("_provider_id").join(labels, "_provider_id", "left")

# SQL Delta time travel fixes provider-group definitions to the score's feature snapshot.
gold_raw = normalized_id(
    spark.sql(f"SELECT * FROM {GOLD_TABLE} VERSION AS OF {int(GOLD_VERSION)}"),
    f"Gold version {GOLD_VERSION}",
)
claims_col = chosen(gold_raw, ["n_claims", "total_claims"], "number of claims")
ip_col = chosen(gold_raw, ["n_inpatient_claims", "inpatient_claims"], "inpatient claim count")
gold = (gold_raw.select(
    "_provider_id",
    F.col(claims_col).cast("long").alias("n_claims"),
    F.col(ip_col).cast("long").alias("n_inpatient_claims"),
))
validate_unique(gold, "Gold features")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Reproduce the global Top 20; validate against the M1 evidence

# COMMAND ----------

joined = (heldout
          .join(scores, "_provider_id", "left")
          .join(gold, "_provider_id", "left"))

if joined.filter(F.col("label").isNull() |
                 F.col("risk_score").isNull() |
                 F.isnan("risk_score") |
                 F.col("n_claims").isNull() |
                 F.col("n_inpatient_claims").isNull() |
                 (F.col("n_claims") <= 0) |
                 (F.col("n_inpatient_claims") < 0) |
                 (F.col("n_inpatient_claims") > F.col("n_claims"))).limit(1).count():
    raise ValueError("Test data has missing labels, scores, or provider features; "
                     "verify table versions and join keys before measuring fairness.")

n_test = joined.count()
n_positive = joined.agg(F.sum("label")).first()[0]
if (n_test, n_positive) != (EXPECTED_TEST_N, EXPECTED_POSITIVES):
    raise AssertionError(
        f"Frozen test cohort mismatch: found {(n_test, n_positive)}, "
        f"expected {(EXPECTED_TEST_N, EXPECTED_POSITIVES)}. "
        "Do not mix scores and labels from different cohorts."
    )

# Tie-breaking exactly matches the model's /recommendations API contract.
rank_window = Window.orderBy(F.desc("risk_score"), F.asc("_provider_id"))
ranked = joined.withColumn("global_rank", F.row_number().over(rank_window))
ranked = ranked.withColumn("selected_top20", (F.col("global_rank") <= TOP_K).cast("int"))

selected = ranked.filter(F.col("selected_top20") == 1)
selected_tp = selected.agg(F.sum("label")).first()[0]
if selected.count() != TOP_K or selected_tp != EXPECTED_TRUE_POSITIVES_IN_TOP_K:
    raise AssertionError(
        f"Top-{TOP_K} mismatch: found {selected_tp} historical positives; "
        f"expected {EXPECTED_TRUE_POSITIVES_IN_TOP_K}. "
        "Verify saved scores and ensure the deck describes the same champion run."
    )
print(f"Matched slide 5: N={n_test}, positives={n_positive}, "
      f"Top-{TOP_K} positives={selected_tp}, "
      f"P@{TOP_K}={selected_tp/TOP_K:.1%}, "
      f"TPR@{TOP_K}={selected_tp/n_positive:.1%}, "
      f"FPR@{TOP_K}={(TOP_K-selected_tp)/(n_test-n_positive):.3%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Compare provider-size groups and inpatient/outpatient groups
# MAGIC All subgroup rates use the **global** top 20. A separate top 20 per group
# MAGIC would change the policy being evaluated and invalidate this comparison.

# COMMAND ----------

base = (ranked
    .withColumn("provider_size",
        F.when(F.col("n_claims") < 10, "XS")
         .when(F.col("n_claims") < 50, "S")
         .when(F.col("n_claims") < 200, "M")
         .otherwise("L"))
    .withColumn("service_type",
        F.when(F.col("n_inpatient_claims") > 0, "Has inpatient")
         .otherwise("Outpatient only"))
)
by_size = base.select("label", "selected_top20", F.lit("provider_size").alias("axis"),
                      F.col("provider_size").alias("subgroup"))
by_service = base.select("label", "selected_top20", F.lit("service_type").alias("axis"),
                         F.col("service_type").alias("subgroup"))
long_groups = by_size.unionByName(by_service)

rates = (long_groups.groupBy("axis", "subgroup")
    .agg(F.count("*").alias("n_providers"),
         F.sum("label").cast("long").alias("n_positives"),
         F.sum((1 - F.col("label"))).cast("long").alias("n_negatives"),
         F.sum(F.when((F.col("label") == 1) & (F.col("selected_top20") == 1), 1)
               .otherwise(0)).cast("long").alias("true_positives"),
         F.sum(F.when((F.col("label") == 0) & (F.col("selected_top20") == 1), 1)
               .otherwise(0)).cast("long").alias("false_positives"))
    .withColumn("false_negatives", F.col("n_positives") - F.col("true_positives"))
    .withColumn("true_negatives", F.col("n_negatives") - F.col("false_positives"))
    .withColumn("selected", F.col("true_positives") + F.col("false_positives"))
    .withColumn("tpr_at20", F.when(F.col("n_positives") > 0,
                                    F.col("true_positives") / F.col("n_positives")))
    .withColumn("fpr_at20", F.when(F.col("n_negatives") > 0,
                                    F.col("false_positives") / F.col("n_negatives")))
    .withColumn("top_k", F.lit(TOP_K))
    .withColumn("model_version", F.lit(model_version))
    .withColumn("dataset_snapshot_id", F.lit(dataset_snapshot))
    .withColumn("evaluated_at_utc", F.current_timestamp())
)

# Verify no group counts were lost in the aggregation.
for axis in ["provider_size", "service_type"]:
    axis_total = rates.where(F.col("axis") == axis).agg(F.sum("n_providers")).first()[0]
    if axis_total != EXPECTED_TEST_N:
        raise AssertionError(f"Subgroup sizes for {axis} total {axis_total}, not {EXPECTED_TEST_N}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Equalized-odds gaps, with denominator safeguards
# MAGIC Difference = max subgroup rate - min subgroup rate. The EO gap is the larger
# MAGIC of the TPR and FPR gaps. Do not report a numeric gap when a required group
# MAGIC has zero positive or negative labels (undefined rate).

# COMMAND ----------

gaps = (rates.groupBy("axis")
    .agg(F.count("*").alias("group_count"),
         F.count("tpr_at20").alias("defined_tpr_groups"),
         F.count("fpr_at20").alias("defined_fpr_groups"),
         F.min("n_positives").alias("smallest_positive_denominator"),
         F.min("n_negatives").alias("smallest_negative_denominator"),
         F.min("tpr_at20").alias("min_tpr"),
         F.max("tpr_at20").alias("max_tpr"),
         F.min("fpr_at20").alias("min_fpr"),
         F.max("fpr_at20").alias("max_fpr"))
    .withColumn("expected_groups", F.when(F.col("axis") == "provider_size", 4).otherwise(2))
    .withColumn("complete", (F.col("group_count") == F.col("expected_groups")) &
                                (F.col("defined_tpr_groups") == F.col("expected_groups")) &
                                (F.col("defined_fpr_groups") == F.col("expected_groups")))
    .withColumn("tpr_gap", F.when(F.col("complete"), F.col("max_tpr") - F.col("min_tpr")))
    .withColumn("fpr_gap", F.when(F.col("complete"), F.col("max_fpr") - F.col("min_fpr")))
    .withColumn("equalized_odds_gap", F.when(F.col("complete"), F.greatest("tpr_gap", "fpr_gap")))
    .withColumn("status", F.when(~F.col("complete"), "NOT_ESTIMABLE")
                            .when(F.col("smallest_positive_denominator") < 5, "SPARSE_POSITIVES")
                            .otherwise("MEASURED"))
    .withColumn("top_k", F.lit(TOP_K))
    .withColumn("model_version", F.lit(model_version))
    .withColumn("dataset_snapshot_id", F.lit(dataset_snapshot))
    .withColumn("evaluated_at_utc", F.current_timestamp())
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Save the actual results for the class slide and future dashboards

# COMMAND ----------

(rates.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable(RATES_TABLE))
(gaps.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable(GAPS_TABLE))

print(f"Groupwise results: {RATES_TABLE}")
print(f"Equalized-odds gaps: {GAPS_TABLE}")
print("NOTE: historical flags are proxy outcomes; one global false positive "
      "makes subgroup FPR estimates especially unstable.")

rates.orderBy("axis", "subgroup").show(20, truncate=False)
gaps.orderBy("axis").show(truncate=False)

# Optional downstream Databricks Lakeflow job dependency:
# Existing M1 score task -> this notebook -> fairness/dashboard reporting.