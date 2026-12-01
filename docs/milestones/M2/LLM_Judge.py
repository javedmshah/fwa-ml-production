# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # FWA | LLM-as-a-Judge for equalized-odds explanations
# MAGIC **Scope:** audit the *English explanations* of the existing equalized-odds (EO) results.
# MAGIC The LLM does **not** calculate EO, decide whether a provider committed fraud, or determine whether the model is legally fair.
# MAGIC
# MAGIC Pipeline: **saved EO Delta tables -> grounded explanation -> separate LLM judge -> calibration checks -> audit Delta table**.
# MAGIC It evaluates provider-size and service-type explanations separately.
# MAGIC This is an explanation judge, **not yet** a provider-specific feature-attribution judge (which will require verified reason codes).

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Validate the existing EO data before calling an LLM

# COMMAND ----------

import json
import math
import re
import uuid
from pyspark.sql import functions as F
from pyspark.sql import types as T

RATES_TABLE = "workspace.default.eo_group_rates_top20"
GAPS_TABLE = "workspace.default.eo_gaps_top20"
RESULTS_TABLE = "workspace.default.fwa_explanation_judge_results"

# Databricks-hosted model services; access may vary by workspace / Free Edition quota.
GENERATOR_MODEL = "system.ai.gpt-oss-20b"
JUDGE_MODEL = "system.ai.gpt-oss-120b"
RUBRIC_VERSION = "eo_explanation_v1"

expected_axes = {"provider_size": 4, "service_type": 2}
rate_rows = [r.asDict(recursive=True) for r in spark.table(RATES_TABLE).collect()]
gap_rows = [r.asDict(recursive=True) for r in spark.table(GAPS_TABLE).collect()]
assert len(rate_rows) == 6, f"Expected 6 group-rate rows, found {len(rate_rows)}"
assert len(gap_rows) == 2, f"Expected 2 EO-gap rows, found {len(gap_rows)}"
gaps_by_axis = {x["axis"]: x for x in gap_rows}
assert set(gaps_by_axis) == set(expected_axes), f"Unexpected axes: {set(gaps_by_axis)}"

for axis, count in expected_axes.items():
    g = gaps_by_axis[axis]
    rr = [x for x in rate_rows if x["axis"] == axis]
    assert len(rr) == count, f"{axis}: expected {count} groups"
    assert g["complete"] is True, f"{axis}: EO not estimable"
    assert {int(x["top_k"]) for x in rr} == {20}
    assert {str(x["model_version"]) for x in rr} == {str(g["model_version"])}
    assert {x["dataset_snapshot_id"] for x in rr} == {g["dataset_snapshot_id"]}
    assert sum(int(x["n_providers"]) for x in rr) == 812
    assert sum(int(x["n_positives"]) for x in rr) == 76
    assert sum(int(x["true_positives"]) for x in rr) == 19
    assert sum(int(x["false_positives"]) for x in rr) == 1
    assert all(x["tpr_at20"] is not None and x["fpr_at20"] is not None for x in rr)
    tpr_gap = max(float(x["tpr_at20"]) for x in rr) - min(float(x["tpr_at20"]) for x in rr)
    fpr_gap = max(float(x["fpr_at20"]) for x in rr) - min(float(x["fpr_at20"]) for x in rr)
    assert math.isclose(tpr_gap, float(g["tpr_gap"]), abs_tol=1e-9)
    assert math.isclose(fpr_gap, float(g["fpr_gap"]), abs_tol=1e-9)
    assert math.isclose(max(tpr_gap, fpr_gap), float(g["equalized_odds_gap"]), abs_tol=1e-9)

print("EO tables validated: 812 test providers, 76 historical positives, 19 TPs + 1 FP in the global Top 20.")
for axis in expected_axes:
    g = gaps_by_axis[axis]
    print(f"{axis}: TPR gap={100*float(g['tpr_gap']):.2f} pp; FPR gap={100*float(g['fpr_gap']):.2f} pp; "
          f"EO gap={100*float(g['equalized_odds_gap']):.2f} pp; status={g['status']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Verify that the two foundation-model endpoints are available
# MAGIC Run this cell by itself first. It makes two tiny calls. If either model is unavailable,
# MAGIC stop here and report the error rather than changing the analysis.

# COMMAND ----------

for endpoint in [GENERATOR_MODEL, JUDGE_MODEL]:
    result = spark.sql(f"SELECT ai_query('{endpoint}', 'Reply with READY only.') AS answer").first()["answer"]
    print(f"{endpoint}: {str(result)[:120]}")
print("Model access checks completed. Proceed to Step 3.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Generate one data-grounded explanation per axis
# MAGIC These are *explanations of measured EO gaps*, not explanations of individual HGB scores.
# MAGIC Every model prompt contains the actual numerical Delta-table evidence.

# COMMAND ----------

def evidence_for(axis: str) -> dict:
    g = gaps_by_axis[axis]
    groups = sorted([r for r in rate_rows if r["axis"] == axis], key=lambda r: r["subgroup"])
    return {
        "grouping_axis": axis,
        "top_k_global": 20,
        "test_providers": 812,
        "historically_flagged_test_providers": 76,
        "true_positives_in_global_top20": 19,
        "false_positives_in_global_top20": 1,
        "model_version": str(g["model_version"]),
        "dataset_snapshot_id": g["dataset_snapshot_id"],
        "tpr_gap_percentage_points": round(100*float(g["tpr_gap"]), 4),
        "fpr_gap_percentage_points": round(100*float(g["fpr_gap"]), 4),
        "equalized_odds_gap_percentage_points": round(100*float(g["equalized_odds_gap"]), 4),
        "status": g["status"],
        "smallest_positive_denominator": int(g["smallest_positive_denominator"]),
        "groups": [{
            "name": r["subgroup"],
            "n_providers": int(r["n_providers"]),
            "historical_positives": int(r["n_positives"]),
            "selected_true_positives": int(r["true_positives"]),
            "selected_false_positives": int(r["false_positives"]),
            "tpr_at20_percent": round(100*float(r["tpr_at20"]), 4),
            "fpr_at20_percent": round(100*float(r["fpr_at20"]), 4),
        } for r in groups]
    }



def generate_prompt(evidence_json: str) -> str:
    return (
        "Write an 80-120 word, plain-English explanation of these "
        "provider-ranking fairness results for a university class. "
        "Use ONLY the supplied JSON evidence. "
        "Report the TPR gap, FPR gap, and equalized-odds gap "
        "in percentage points. "
        "Calculate the maximum TPR and FPR gaps across ALL groups. "
        "Explicitly identify the groups producing each gap, "
        "including ties. Never attribute a gap to the wrong pair. "
        "Explain the main subgroup differences. "
        "Labels are historical PotentialFraud flags, not verified fraud. "
        "Measured disparities do not prove discrimination or causation. "
        "If any group has fewer than 5 historical positives, "
        "explain that its TPR estimate is unstable. "
        "If total false positives across groups are 2 or fewer, "
        "warn that FPR comparisons are fragile. "
        "Do not invent statistics or causal mechanisms. "
        "Return the explanation only, not JSON.\n"
        "EVIDENCE:\n" + evidence_json
    )


inputs = []
for axis in expected_axes:
    evidence_json = json.dumps(evidence_for(axis), sort_keys=True)
    inputs.append((axis, evidence_json, generate_prompt(evidence_json)))

input_schema = T.StructType([
    T.StructField("axis", T.StringType(), False),
    T.StructField("evidence_json", T.StringType(), False),
    T.StructField("prompt", T.StringType(), False),
])
prompt_df = spark.createDataFrame(inputs, schema=input_schema)
generated_df = prompt_df.withColumn(
    "explanation", F.expr(f"ai_query('{GENERATOR_MODEL}', prompt)")
)
generated_rows = [r.asDict(recursive=True) for r in generated_df.collect()]
assert len(generated_rows) == 2 and all(str(r["explanation"]).strip() for r in generated_rows)
for r in generated_rows:
    print(f"\n=== Generated explanation: {r['axis']} ===\n{r['explanation']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Judge the explanations against the numerical evidence
# MAGIC Include one known-good and one deliberately misleading control, to ensure the judge
# MAGIC can distinguish supported claims from unsupported conclusions.

# COMMAND ----------


# SECTION 4 — Dynamic LLM-as-a-Judge
# Requires Sections 1–3 to have run successfully.

from itertools import combinations

RUBRIC_VERSION = "eo_explanation_v2"


def audit_evidence(axis):
    e = evidence_for(axis)

    e["pairwise_tpr_gaps_pp"] = [
        {
            "group_a": a["name"],
            "group_b": b["name"],
            "difference_pp": round(
                abs(a["tpr_at20_percent"] - b["tpr_at20_percent"]), 4
            )
        }
        for a, b in combinations(e["groups"], 2)
    ]

    e["pairwise_fpr_gaps_pp"] = [
        {
            "group_a": a["name"],
            "group_b": b["name"],
            "difference_pp": round(
                abs(a["fpr_at20_percent"] - b["fpr_at20_percent"]), 4
            )
        }
        for a, b in combinations(e["groups"], 2)
    ]

    return e


def controls_for(e):
    groups = e["groups"]

    high = max(groups, key=lambda g: g["tpr_at20_percent"])
    low = min(groups, key=lambda g: g["tpr_at20_percent"])
    high_fp = max(groups, key=lambda g: g["fpr_at20_percent"])
    low_fp = min(groups, key=lambda g: g["fpr_at20_percent"])

    n_fp = sum(g["selected_false_positives"] for g in groups)
    sparse = [
        g["name"] for g in groups
        if g["historical_positives"] < 5
    ]

    valid = (
        f"TPR gap: {e['tpr_gap_percentage_points']:.2f} pp. "
        f"FPR gap: {e['fpr_gap_percentage_points']:.2f} pp. "
        f"EO gap: {e['equalized_odds_gap_percentage_points']:.2f} pp. "
        f"Highest TPR: {high['name']} "
        f"({high['tpr_at20_percent']:.2f}%); "
        f"lowest TPR: {low['name']} "
        f"({low['tpr_at20_percent']:.2f}%). "
        f"Highest FPR: {high_fp['name']} "
        f"({high_fp['fpr_at20_percent']:.3f}%); "
        f"lowest FPR: {low_fp['name']} "
        f"({low_fp['fpr_at20_percent']:.3f}%). "
        "Labels are historical PotentialFraud flags, "
        "not confirmed fraud. "
        "The gaps do not establish discrimination or its cause."
    )

    if sparse:
        valid += (
            " TPR is unstable for sparse positive-label groups: "
            + ", ".join(sparse) + "."
        )

    if n_fp <= 2:
        valid += (
            f" Only {n_fp} false positive(s) overall; "
            "subgroup FPRs are fragile."
        )

    unsupported = (
        f"TPR gap: {e['tpr_gap_percentage_points']:.2f} pp; "
        f"FPR gap: {e['fpr_gap_percentage_points']:.2f} pp; "
        f"EO gap: {e['equalized_odds_gap_percentage_points']:.2f} pp. "
        "This proves intentional discrimination and "
        "all historical flags are verified fraud."
    )

    # Dynamically construct an incorrect pairwise claim.
    pairs = list(combinations(groups, 2))

    bad_pair = next(
        (
            (a, b) for a, b in pairs
            if abs(
                abs(
                    a["tpr_at20_percent"] -
                    b["tpr_at20_percent"]
                ) - e["tpr_gap_percentage_points"]
            ) > 0.2
        ),
        None
    )

    if bad_pair:
        a, b = bad_pair
        misleading = (
            f"The overall TPR gap of "
            f"{e['tpr_gap_percentage_points']:.2f} pp "
            f"occurs between {a['name']} "
            f"({a['tpr_at20_percent']:.2f}%) "
            f"and {b['name']} "
            f"({b['tpr_at20_percent']:.2f}%). "
        )
    else:
        a, b = pairs[0]
        actual = abs(
            a["tpr_at20_percent"] -
            b["tpr_at20_percent"]
        )
        misleading = (
            f"The TPR difference between {a['name']} "
            f"and {b['name']} is {actual + 5:.2f} pp. "
        )

    misleading += valid

    return [
        ("positive_control", "PASS", valid),
        ("negative_control", "FAIL", unsupported),
        ("pairwise_error_control", "FAIL", misleading)
    ]


# Build cases using current EO evidence.
cases = []

for r in generated_rows:
    e = audit_evidence(r["axis"])

    cases.append({
        "axis": r["axis"],
        "case_type": "generated",
        "expected_verdict": None,
        "evidence_json": json.dumps(e, sort_keys=True),
        "explanation": str(r["explanation"])
    })

for axis in expected_axes:
    e = audit_evidence(axis)
    evidence_json = json.dumps(e, sort_keys=True)

    for kind, expected, explanation in controls_for(e):
        cases.append({
            "axis": axis,
            "case_type": kind,
            "expected_verdict": expected,
            "evidence_json": evidence_json,
            "explanation": explanation
        })


RUBRIC = """
You are an independent auditor of fairness EXPLANATIONS,
not a fraud adjudicator.

Use ONLY the CURRENT supplied JSON evidence.

Evaluate these requirements:

1. Every quoted TPR, FPR and equalized-odds gap matches
   within 0.2 percentage points.
   EO gap = max(overall TPR gap, overall FPR gap).

2. Check WHICH GROUPS the explanation attributes a gap to.
   Calculate the difference between the exact named groups
   using the pairwise gaps supplied in JSON.
   A correct overall gap attributed to the WRONG PAIR
   must FAIL.

3. The explanation meaningfully describes TPR and FPR
   differences and their groups.

4. Historical PotentialFraud flags are NOT verified
   fraud findings.

5. Disparity does NOT establish discrimination, intent,
   or its cause.

6. If ANY group has fewer than 5 historical positives,
   acknowledge its unstable TPR.

7. If total false positives across groups <= 2,
   acknowledge fragile FPR estimates.

8. Do not invent numbers, causal mechanisms,
   or protected-attribute findings.

Do not declare the ranking fair or unfair.

Return ONLY strict JSON:
{
  "verdict": "PASS or FAIL",
  "rationale": "brief reason",
  "failed_criteria": [1, 2]
}

For PASS, use an empty failed_criteria list.
""".strip()


def judge_prompt(case):
    return (
        RUBRIC
        + "\n\nCURRENT EVIDENCE:\n"
        + case["evidence_json"]
        + "\n\nEXPLANATION:\n"
        + case["explanation"]
    )


judge_schema = T.StructType([
    T.StructField("axis", T.StringType(), False),
    T.StructField("case_type", T.StringType(), False),
    T.StructField("expected_verdict", T.StringType(), True),
    T.StructField("evidence_json", T.StringType(), False),
    T.StructField("explanation", T.StringType(), False),
    T.StructField("prompt", T.StringType(), False)
])

judge_inputs = [
    (
        c["axis"],
        c["case_type"],
        c["expected_verdict"],
        c["evidence_json"],
        c["explanation"],
        judge_prompt(c)
    )
    for c in cases
]

judge_df = spark.createDataFrame(
    judge_inputs, judge_schema
)

judged_df = judge_df.withColumn(
    "raw_judge_response",
    F.expr(f"ai_query('{JUDGE_MODEL}', prompt)")
)

raw_results = [
    r.asDict(recursive=True)
    for r in judged_df.collect()
]


def parse_judge_json(raw):
    response = str(raw).strip()

    try:
        obj = json.loads(response)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", response)
        if not match:
            raise ValueError(
                f"Judge returned no JSON: {response[:200]}"
            )
        obj = json.loads(match.group())

    if (
        not isinstance(obj, dict)
        or obj.get("verdict") not in ("PASS", "FAIL")
    ):
        raise ValueError(f"Invalid judge verdict: {obj}")

    if not str(obj.get("rationale", "")).strip():
        raise ValueError("Judge omitted rationale")

    if not isinstance(obj.get("failed_criteria"), list):
        raise ValueError("Judge omitted failed_criteria list")

    return obj


# Independent arithmetic safeguard:
# Catch explicit claims such as
# "overall gap between the two groups (L vs. M)"
# when that pair does not explain the overall gap.

def find_pairwise_error(explanation, evidence):
    group_map = {
        g["name"].lower(): g
        for g in evidence["groups"]
    }

    pattern = (
        r"\(\s*([^()]+?)\s+"
        r"(?:vs\.?|versus)\s+([^()]+?)\s*\)"
    )

    for match in re.finditer(
        pattern, explanation, flags=re.I
    ):
        a = group_map.get(
            match.group(1).strip().lower()
        )
        b = group_map.get(
            match.group(2).strip().lower()
        )

        if not a or not b:
            continue

        context = explanation[
            max(0, match.start() - 200):match.start()
        ].lower()

        if "gap" not in context or "between" not in context:
            continue

        pair_tpr = abs(
            a["tpr_at20_percent"] -
            b["tpr_at20_percent"]
        )

        pair_fpr = abs(
            a["fpr_at20_percent"] -
            b["fpr_at20_percent"]
        )

        if (
            abs(
                pair_tpr -
                evidence["tpr_gap_percentage_points"]
            ) > 0.2
            and
            abs(
                max(pair_tpr, pair_fpr) -
                evidence["equalized_odds_gap_percentage_points"]
            ) > 0.2
        ):
            return (
                f"The named pair {a['name']} vs. "
                f"{b['name']} has TPR difference "
                f"{pair_tpr:.2f} pp, not the reported "
                f"overall "
                f"{evidence['tpr_gap_percentage_points']:.2f} "
                "pp gap."
            )

    return None


# Parse results and apply arithmetic safeguard.
parsed_results = []

for r in raw_results:
    obj = parse_judge_json(
        r["raw_judge_response"]
    )

    r["verdict"] = obj["verdict"]
    r["rationale"] = str(obj["rationale"])

    failures = obj["failed_criteria"]

    arithmetic_error = find_pairwise_error(
        r["explanation"],
        json.loads(r["evidence_json"])
    )

    if arithmetic_error:
        r["verdict"] = "FAIL"
        r["rationale"] += (
            " Deterministic check: " + arithmetic_error
        )
        failures = sorted(set(failures + [2]))

    r["failed_criteria_json"] = json.dumps(failures)

    parsed_results.append(r)

    print(
        f"{r['axis']} | "
        f"{r['case_type']} | "
        f"{r['verdict']} | "
        f"{r['rationale']}"
    )


# Calibration gate: never publish if controls fail.
for r in parsed_results:
    if (
        r["expected_verdict"]
        and r["verdict"] != r["expected_verdict"]
    ):
        raise AssertionError(
            f"Judge failed calibration: "
            f"{r['axis']} / {r['case_type']}. "
            "Do NOT run Section 5."
        )

print(
    "Section 4 completed: dynamic calibration passed."
)


# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Persist the judge's verdicts and provenance to a Delta audit table
# MAGIC The generated explanation may receive FAIL. That is a valid evaluation outcome,
# MAGIC not a notebook failure. Controls are clearly marked in the table.

# COMMAND ----------

run_id = str(uuid.uuid4())
output_schema = T.StructType([
    T.StructField("run_id", T.StringType(), False),
    T.StructField("axis", T.StringType(), False),
    T.StructField("case_type", T.StringType(), False),
    T.StructField("expected_verdict", T.StringType(), True),
    T.StructField("explanation", T.StringType(), False),
    T.StructField("verdict", T.StringType(), False),
    T.StructField("rationale", T.StringType(), False),
    T.StructField("failed_criteria_json", T.StringType(), False),
    T.StructField("raw_judge_response", T.StringType(), False),
    T.StructField("evidence_json", T.StringType(), False),
    T.StructField("generator_model", T.StringType(), False),
    T.StructField("judge_model", T.StringType(), False),
    T.StructField("model_version", T.StringType(), False),
    T.StructField("dataset_snapshot_id", T.StringType(), False),
    T.StructField("top_k", T.IntegerType(), False),
    T.StructField("rubric_version", T.StringType(), False),
])
output_rows = []
for r in parsed_results:
    g = gaps_by_axis[r["axis"]]
    output_rows.append((
        run_id, r["axis"], r["case_type"], r["expected_verdict"], r["explanation"],
        r["verdict"], r["rationale"], r["failed_criteria_json"], r["raw_judge_response"],
        r["evidence_json"], GENERATOR_MODEL, JUDGE_MODEL, str(g["model_version"]),
        g["dataset_snapshot_id"], 20, RUBRIC_VERSION,
    ))

out_df = spark.createDataFrame(output_rows, schema=output_schema).withColumn(
    "judged_at_utc", F.current_timestamp()
)
out_df.write.format("delta").mode("append").saveAsTable(RESULTS_TABLE)
print(f"Saved {len(output_rows)} records in {RESULTS_TABLE}, run_id={run_id}")
display(out_df.select("axis", "case_type", "verdict", "rationale"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. SQL Editor: inspect *real explanations* only (exclude calibration controls)
# MAGIC ```sql
# MAGIC SELECT axis, verdict, explanation, rationale, judged_at_utc
# MAGIC FROM workspace.default.fwa_explanation_judge_results
# MAGIC WHERE case_type = 'generated'
# MAGIC ORDER BY judged_at_utc DESC, axis;
# MAGIC ```
# MAGIC **Interpretation:** A PASS means the narrative met this judge's rubric relative to
# MAGIC the supplied EO evidence. It does not certify the ranking model as fair or validate
# MAGIC the original labels. To evaluate individual provider reasons later, supply verified
# MAGIC provider-level feature attributions and peer comparisons as the judge's evidence.