# Milestone 3 Report: Deployment, Monitoring, Automated Updates and Provenance

**Course:** CS 544 / CS 590, Machine Learning in Production (Fall 2026)
**Team:** Javed, Irfan, Vipul
**Branch:** `M3-cicd-drift-monitoring`

**Scope statement.** Scores rank healthcare providers for human review. They are not fraud findings and never trigger any action. Most M3 evidence in `docs/milestones/M3/evidence/` was produced on **synthetic data** by `scripts/m3_pipeline.py`, which runs the same code as our Databricks notebooks. Synthetic data lets us create drift on purpose and check that the monitor catches it. Our real dataset is one historical snapshot, so no new data arrives by itself. We also ran the full Databricks job on the **real Gold table** with injected drift (section 3, "Databricks run on the real Gold table").

**How to reproduce everything in this report (about 30 seconds, no credentials):**

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests --cov=src/fwa                      # 35 tests
python scripts/m3_pipeline.py --out docs/milestones/M3/evidence --artifacts artifacts --fail-on-alert
docker build -f scorer/Dockerfile -t fwa-scorer:local . && docker run -d -p 8080:8080 fwa-scorer:local
bash scripts/smoke_scorer.sh http://localhost:8080
```

---

## 1. Containerization

**What.** A standalone FastAPI scorer that runs the model **inside the container** (`scorer/app.py`, `scorer/Dockerfile`, `scorer/docker-compose.yml`). This removes the M1 dependency on a Databricks serving endpoint, so the scorer runs on a laptop, a VM or any container platform.

**Image.** `python:3.12-slim`, pinned `scikit-learn==1.9.1` (same version as training, so the pickled pipeline loads exactly), non-root user, Docker `HEALTHCHECK` on `/health`. The model file, its metadata and the scoring cohort are produced by the pipeline into `artifacts/scorer/` and copied in at build time. They are never committed to Git.

**API (same output contract as M1).**

| Endpoint | Purpose |
|---|---|
| `GET /health` | model name, version, algorithm, feature count, cohort size, Git SHA |
| `GET /recommendations?limit=20` | score the cohort, return the top N, ties broken by provider ID |
| `GET /recommend/{provider_id}` | one provider's score and rank |
| `POST /score` | score providers sent in the body; 422 if a model feature is missing |

Every row carries `model_version`, `scored_at_utc`, `dataset_snapshot_id` and `score_semantics`; every response carries a `request_id` and `latency_ms`. Every request is written as one JSON line to stdout, so the container logs are telemetry.

**Evidence.** `evidence/scorer_smoke_local.txt`: health OK, 20 rows sorted by score, single-provider lookup works, **p50 32 ms, p95 35 ms over 100 requests** (3,000 providers scored per request; M1 limit 800 ms). In CI the same smoke test runs against the real built image (`ci.yml`, job `pipeline-and-docker`) and the container logs are kept as a build artifact. The CD workflow publishes the image to GitHub Container Registry as `ghcr.io/javedmshah/fwa-ml-production/fwa-scorer:<commit SHA>`.

---

## 2. Automated model updates (CI/CD, retraining, gate, rollback)

**CI (`.github/workflows/ci.yml`, every push and PR).**
1. `test`: 35 pytest tests with coverage (88% of `src/fwa`). No real data, no credentials.
2. `pipeline-and-docker`: runs the whole M3 pipeline on synthetic data with `--fail-on-alert`. The build **fails** if the no-drift scenario raises a false alarm or if a known drift scenario is missed. Then builds the Docker image and smoke-tests it.
3. `bundle-validate`: `databricks bundle validate` when the `DATABRICKS_HOST` and `DATABRICKS_TOKEN` repository secrets exist.

**CD (`.github/workflows/cd.yml`, after CI passes on `main`).** Publishes the scorer image to GHCR, tagged with the commit SHA (for provenance) and `latest`, and runs `databricks bundle deploy` to push the notebooks and the job definition to the workspace.

**Retraining job (Lakeflow, `resources/m3_monitor_and_retrain.job.yml`).**

```
drift_check (notebook) --> retrain_needed (condition: retrain_recommended == "true") --> retrain_gate (notebook)
```

`notebooks/m3_retrain_gate.py` loads the newest Gold version, the labels and the **frozen provider split**, trains LR and HGB, picks the best on validation PR-AUC, scores the **current champion on the same validation data**, then applies the gate (`src/fwa/model.py`, fixed before any run):

| Rule | Threshold |
|---|---|
| Validation PR-AUC floor | 0.50 |
| Validation P@20 floor | 0.60 |
| Max PR-AUC drop vs champion | 0.02 |
| Max P@20 drop vs champion | 0.10 (two 0.05 steps of noise) |
| Same feature list as champion | required (training-serving skew) |

Pass: register a new UC version, move `@champion`, keep the old one as `@previous_champion`, tag the version with Gold version, data hash, Git SHA and drift run ID, and redeploy the serving endpoint **only if it serves another version** (M1 lesson: moving an alias does not redeploy). Fail: nothing changes and the champion keeps serving. A demo run on injected drift (`current_source = inject:...`) runs and logs the gate but never moves `@champion`, so synthetic data cannot replace the real model. Every decision is appended to `workspace.default.fwa_model_promotions`. `action = rollback` swaps `@champion` and `@previous_champion`.

**Evidence (`evidence/retrain_gate_log.json`).**

| Step | Result |
|---|---|
| v1 champion (HGB) on the new, drifted validation data | PR-AUC 0.839, P@20 0.95 |
| v2 candidate retrained after "upcoding" drift | PR-AUC 0.871, P@20 1.00, **PASS, promoted** |
| v3 candidate with shuffled labels (simulated bad label join) | PR-AUC 0.057, P@20 0.00, **REJECTED** on 4 rules |
| Rollback | `@champion` v2 to v1, then restored to v2; every event timestamped in the registry log |

---

## 3. Monitoring (data drift, prediction drift, explanation)

**Design.** `src/fwa/drift.py`, used unchanged by CI, by the local pipeline and by `notebooks/m3_drift_monitoring.py`.

| Measure | Definition | Status rule |
|---|---|---|
| Feature PSI | 10 bins at reference quantiles + 1 missing-value bin; `sum((c - r) * ln(c / r))` | < 0.10 ok, 0.10 to 0.25 warn, > 0.25 alert |
| KS test | two-sample Kolmogorov-Smirnov on non-null values | reported, second opinion |
| Null-rate change | current null share minus reference null share | > 5 points = data-quality alert |
| Score PSI | PSI of champion scores, reference vs current | same as feature PSI |
| Top-20 Jaccard | overlap of the two top-20 lists | alert only if > 0.20 below the no-drift baseline |

**Decision rule.** `retrain_recommended` is true only when a feature **the model relies on** (top features by permutation importance) is in alert, or the score distribution drifts. A null-rate jump is a pipeline bug: we alert, but we **do not** retrain on broken data.

**Experiment.** Reference = Jan to Jun 2009 claims, current = Jul to Dec 2009, same 3,000 synthetic providers. Equal window lengths matter: `n_claims` and `reimb_sum` grow with the window, and unequal windows would look like drift.

![PSI heatmap](evidence/m3_psi_heatmap.png)

| Scenario (what changed) | Status | Alert / warn features | Score PSI | Retrain? |
|---|---|---|---|---|
| no_drift | ok | 0 / 0 | 0.01 | no |
| billing_inflation (50% of providers bill 2.5x) | warn | 0 / 3 | 0.10 | no |
| subtle_billing (20% bill 1.3x) | ok | 0 / 0 | 0.01 | no (**missed**) |
| volume_surge (60% file 3x claims) | alert | 5 / 6 | 0.03 | yes |
| upcoding (more codes, more inpatient) | alert | 6 / 8 | 0.33 | yes |
| population_shift (patients 6 years older) | alert | 1 / 0 | 0.02 | no: age is not an important feature |

![Score drift](evidence/m3_score_drift.png)

**Findings.**
1. **No false alarm** on the no-drift window, and every large scenario is caught (CI checks both).
2. **PSI is a population measure.** Drift that hits a minority of providers (subtle_billing) stays under the threshold. This is exactly the fraud pattern we care about, so a population monitor alone is not enough; per-provider change checks are future work.
3. **Top-20 lists churn even without drift** (Jaccard 0.18 between two half-years): new claims plus many saturated scores near 1.0. A fixed Jaccard threshold would alarm every day, so the ranking alert is relative to a no-drift baseline.
4. **Not every drift needs retraining.** population_shift is a large PSI (4.5) on a feature the model barely uses. We report it but do not retrain.

**Partial dependence + drift.** PDP (black) and ICE (grey) of the champion for its top features, with the reference and drifted distributions underneath. We plot only one of each near-duplicate pair (`n_claims` / `log_n_claims`), because PDP assumes features vary independently and is misleading for correlated pairs.

![PDP with drift](evidence/m3_pdp_drift.png)

The plot explains *why* a drift matters: in `reimb_mean` the average risk rises steeply between about 1,500 and 4,000 and is flat above that, so billing inflation that pushes providers into that range changes rankings, while drift on the flat part barely moves scores. The ICE lines show the effect is driven by a minority of providers, which the average hides.

**Databricks.** The notebook writes `workspace.default.fwa_drift_metrics` (one row per feature per run) and `workspace.default.fwa_drift_runs` (one row per run), logs the summary and PDP to MLflow, and passes `retrain_recommended` to the next job task. `sql/m3_drift_monitoring.sql` has the dashboard queries and two SQL Alerts (feature drift, prediction drift). We use custom PSI code because native Data Profiling did not complete on Free Edition (T01 Test 15).

### Databricks run on the real Gold table

**Setup.** Everything is deployed as one Databricks bundle (`databricks bundle deploy -t dev`): the monitor-and-retrain job, a one-time bootstrap job, the AI/BI dashboard (`dashboards/m3_drift_monitoring.lvdash.json`) and the two SQL Alerts (`resources/m3_monitoring.yml`). Job and alert schedules are paused to protect the Free Edition quota.

**Champion used.** The M1 model `workspace.default.fwa_provider_ranker` is owned by another team member and was not readable from the account that runs M3. The bootstrap job (`notebooks/m3_bootstrap_champion.py`) therefore trains the **same M1 recipe** on Gold v1, the Kaggle Train labels and the frozen M1 provider split, and registers it as `workspace.default.fwa_provider_ranker_m3@champion`. Result: gradient boosting, 42 features, validation PR-AUC 0.730, P@20 0.95. The M1 model was not changed.

**Run.** Reference = Gold v1. Current = Gold v1 with injected `billing_inflation` (half of the providers bill 2.5 times as much). Evidence: `evidence/databricks_real_gold_run.json`.

| Step | Result |
|---|---|
| Drift check | **alert**: 1 feature in alert, 5 in warn, all money amounts (`outpatient_reimbursed_per_claim` PSI 0.62, mean +70%) |
| Prediction drift | score PSI 0.03 (stable), but top-20 overlap with the reference list only 0.38 |
| Retrain recommended | **yes**, because the review queue changed (top-20 overlap more than 0.20 below the baseline of 1.0) |
| Retraining gate | candidate (logistic regression) validation PR-AUC 0.729, P@20 0.95 vs champion on the drifted data 0.680, 0.95: **PASS** |
| Promotion | **not promoted on purpose**: a model trained on injected drift may never replace the real champion; the decision is logged in `fwa_model_promotions` |
| SQL Alerts | both conditions are met (1 feature in alert; top-20 overlap below 0.8) |

**What we learned from real data.**
1. **Synthetic results do not transfer one to one.** On synthetic data `billing_inflation` only reached "warn", and `upcoding` was the strongest case. On the real Gold table `billing_inflation` is the case that changes the review queue, while an `upcoding` injection alerts only on features the model barely uses, so it does not trigger retraining. We rehearsed every scenario on the real Gold table before choosing the demo default.
2. **Score PSI can stay low while the ranking changes a lot.** Scores are saturated near 0 and 1, so the distribution barely moves, but which providers sit in the top 20 changes. The top-K overlap check is what caught this.
3. **Drift injection must respect column meaning.** The first version also scaled a share column (`zero_reimbursed_share`) and peer z-scores, which are not money amounts. We fixed the injection to scale money amounts only.

![Databricks jobs: one bootstrap run and two monitor-and-retrain runs, all successful; the monitor schedule is paused](evidence/m3_databricks_jobs.png)

**Job run.** `drift_check` (49 s) set `retrain_recommended = true`, the condition task took the True branch, and `retrain_gate` (28 s) ran. Total 1 min 20 s on serverless.

![Monitor-and-retrain job run: drift_check, retrain_needed (True), retrain_gate, all succeeded](evidence/m3_databricks_job_run.png)

**Dashboard.** Counters for the latest run (1 feature in alert, 5 in warn, top-20 overlap 0.38), PSI by feature, the run history, and the retraining gate decisions (gate passed, not promoted because the drift was injected).

![FWA M3 drift monitoring dashboard](evidence/m3_drift_dashboard.png)

**SQL Alerts.** Both alerts were evaluated with "Run now" and both are **Triggered**: `fwa-feature-drift` (condition `drifted_features > 0`) and `fwa-prediction-drift` (condition `prediction_alert = 1`). Each sent an email notification.

![Feature drift alert triggered](evidence/m3_alert_feature_drift.png)

![Prediction drift alert triggered](evidence/m3_alert_prediction_drift.png)

---

## 4. Experimentation (reviewer-sticky A/B)

**Design** (`src/fwa/ab.py`). Assignment = SHA-256 of `(experiment, reviewer_id)`, so a reviewer always sees the same model across sessions (a per-request traffic split is not sticky). Unit of analysis = reviewer: each reviewer's mean outcome is one data point, because sessions of the same reviewer are correlated. Test = two-sided permutation test on the difference in means (10,000 permutations) plus a bootstrap 95% CI.

**Run.** Control = v1, treatment = v2 (retrained after drift), on held-out **test** providers of the drifted window that neither model trained on. 60 simulated reviewers, 8 sessions each (480 sessions, `evidence/ab_exposure_log.csv`); each session ranks a random 300-provider queue and the reviewer works the top 10, confirming 90% of true leads.

| Arm | Reviewers | Confirmed leads per 10 reviewed |
|---|---|---|
| Control (v1) | 20 | 0.796 |
| Treatment (v2) | 40 | 0.879 |
| Difference | | **+0.083**, 95% CI [0.061, 0.105], p = 0.0001 |

Assignment was sticky for 100% of reviewers. The 20 / 40 split is hash imbalance with only 60 reviewers; the test does not assume equal groups. **Limitation:** reviewers are simulated and outcomes come from the proxy label, so this shows the experiment machinery works, not a real-world effect.

---

## 5. Provenance

Every recommendation can be traced back to the exact data, model, code and pipeline run.

```
recommendation row (request_id, model_version, dataset_snapshot_id, scored_at_utc)
   |-- model_version  -> registry version: algorithm, validation metrics, gate reasons, trigger
   |                      -> training_data_sha256 (hash of the exact training rows)
   |                      -> git_sha (code that trained it)            -> GitHub commit
   |                      -> drift_run_id (why it was retrained)       -> fwa_drift_runs row
   |-- dataset_snapshot_id -> Gold Delta table @ version (time travel) -> Bronze -> Kaggle file checksums (M1)
   |-- Docker image tag    -> commit SHA (CD workflow) -> CI run with tests and evidence
```

**Sample trace (from `evidence/scorer_smoke_local.txt` and the registry):**

| Field | Value |
|---|---|
| request_id | `2998a7247867482b8e44f90df1cb62b2` |
| provider_id / rank / score | `PRV50567` / 1 / 0.999999 |
| model_version | 2 (HGB), promoted after the "upcoding" drift run, gate PASS |
| previous champion | 1 (kept as `previous_champion` for rollback) |
| dataset_snapshot_id | `synthetic:2009-07-01..2009-12-31:upcoding` |
| training data | SHA-256 stored in `artifacts/registry/v2/metadata.json` |
| code | Git SHA stored with the model and as the Docker image tag |

In Databricks the same chain uses UC model version tags (`gold_version`, `training_data_sha256`, `git_sha`, `drift_run_id`), the `fwa_model_promotions` audit table, and the M1 row fields. A deployed bundle has no `.git` folder, so the jobs pass the commit in as a parameter (`${bundle.git.commit}`); this is the SHA of the commit that was deployed.

[TODO Vipul: walk one real recommendation from the M1 app through these tables with screenshots.]

---

## Team process for M3

| Task | Owner | Status |
|---|---|---|
| Drift module, synthetic data, drift notebook, dashboard SQL, provenance section | Vipul | Done; one provenance walkthrough pending |
| CI/CD workflows, Docker scorer, retraining gate and rollback | Vipul (with Irfan review) | Done in branch |
| A/B analysis and experimentation write-up | Javed (review) | Machinery and simulated run done |
| Databricks job run on real Gold, dashboard and SQL Alerts | Vipul | Done, with screenshots |
