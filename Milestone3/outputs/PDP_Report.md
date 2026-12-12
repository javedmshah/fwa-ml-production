# Stage 2 Partial Dependence: completion report

**Project:** FWA Investigation Prioritization (CS 544/590, Milestone 3)
**Date:** December 12, 2026
**Scope:** close out the PDP work in Stage 2 explainability and record the evidence.

Scores produced by this model prioritize human investigation. They are not fraud
findings and they deny nothing.

---

## 1. Why this report exists

The PDP work was written but never landed. The code existed in two places and
`README_EXPLAINED.md` described the output in detail, including a full "how to
read it" section and an appendix entry. The image it described, however, was not
in `outputs/`, not in git, and not anywhere on disk. The documentation referred to
a file that did not exist.

This report closes that gap. The PDP was regenerated, numeric evidence was added
behind it, and the whole Stage 2 image set was verified as reproducible.

## 2. What was run

| Script | Command | Result |
|---|---|---|
| `make_stage2_plots_clear.py` | `python make_stage2_plots_clear.py` | `stage2_pdp_clear.png`, plus both ALE images |
| `make_pdp_evidence.py` (new) | `python make_pdp_evidence.py` | `stage2_pdp_curves.csv`, `stage2_pdp_summary.csv`, `stage2_pdp_provenance.json` |

Both read `gold_provider_features.csv` and `gold_provider_labels.csv` from the
project root one level above the repo. Runtime is about 35 seconds each on a
laptop. Environment: Python 3.11.16, scikit-learn 1.9.1, numpy 2.4.6, pandas 3.1.2.

### Reproducibility check

`make_stage2_plots_clear.py` writes all three Stage 2 images, so rerunning it
overwrote the two ALE images already committed. They came back **byte-identical**:

| File | MD5 before | MD5 after |
|---|---|---|
| `stage2_ale_clear.png` | `601f071c4bc65a14725fe7d8f0483aa6` | unchanged |
| `stage2_ale_shared_scale.png` | `aa42316d215ad99cff75b03072444804` | unchanged |

The reported ALE effect ranges also reproduced exactly, including the headline
0.446 for `total_reimbursed` and 0.002 for `n_inpatient_claims`. The seed, split
and model recipe are deterministic, and the committed evidence matches the code
that claims to have produced it. The missing PDP was an artifact-handling slip,
not a reproducibility problem.

## 3. Method

Partial dependence answers one question: **as a feature moves, which way does the
model's predicted fraud probability go, and by how much?** For each grid value it
forces that feature to that value for every provider in the validation set, scores
them all, and averages.

- Model: `HistGradientBoostingClassifier(random_state=42)`, 42 numeric features.
- Split: 70/30 stratified, seed 42, fit on train only.
- PDP computed on the **validation** split, `method="brute"`,
  `response_method="predict_proba"`, `grid_resolution=60`.
- Panels: top 6 features by permutation importance (average precision, 10 repeats).
- Validation average precision: **0.780**. Train base rate: **31.8%**.

One detail that matters for reading the plot: scikit-learn clips the PDP grid to
each feature's 5th-to-95th percentile. The curve therefore never extrapolates past
the observed range. It can still interpolate across a thin tail, which is exactly
what the rug plot along the baseline is there to expose.

## 4. Evidence produced

| File | What it holds |
|---|---|
| `stage2_pdp_clear.png` | 6 panels, probability scale, shared 0-to-1 y-axis, base-rate line, rug plot |
| `stage2_pdp_curves.csv` | 303 rows, the full curve behind every panel, with an in-IQR flag |
| `stage2_pdp_summary.csv` | one row per feature: swing, direction, min, max, percentiles |
| `stage2_pdp_provenance.json` | git commit, library versions, seed, split sizes, data caveat |

The CSVs exist so the report can cite exact numbers rather than eyeballed ones, and
so curves can be diffed across retrains instead of compared by looking at two PNGs.

## 5. Findings

| Feature | Full-grid swing | Swing inside IQR | Direction |
|---|---|---|---|
| `total_reimbursed` | 0.498 | 0.262 | mixed, strongly up |
| `n_inpatient_claims` | 0.114 | **0.000** | increasing |
| `peer_rz_reimbursed_per_beneficiary` | 0.165 | 0.165 | mixed, up |
| `claims_per_beneficiary` | 0.064 | 0.064 | increasing |
| `n_distinct_drg_codes` | 0.046 | 0.046 | decreasing |
| `avg_chronic_conditions` | 0.024 | 0.024 | mixed |

**`total_reimbursed` dominates, and it behaves like a switch, not a slope.** The
curve sits flat at 0.037 up to about $128K, then jumps to 0.290 by $154K, and
flattens near 0.535 past $750K. A single threshold between roughly $130K and $155K
carries half the model's entire response. This is a tree model making a hard split,
not a gradual dose-response. Worth knowing, because a provider sitting just under
that line is one claim away from a very different score.

**The IQR column settles a disagreement between PDP and ALE.** PDP credited
`n_inpatient_claims` with a 0.114 swing while ALE put its effect range at 0.002.
Restricting the PDP to the interquartile band resolves it: the swing there is
**exactly 0.000**, a single constant value across all 16 in-range grid points. The
feature's whole apparent effect lives in the upper tail, where few providers sit.
ALE was right, and the raw PDP number was misleading. `total_reimbursed` also
shrinks under this test, from 0.498 to 0.262, but it stays the largest effect by a
wide margin and remains a genuine driver.

**`n_distinct_drg_codes` points the wrong way.** More distinct DRG codes lowers
predicted fraud, monotonically. That is plausible as a size or generalist signal,
but it reads backwards against a billing-variety fraud story and should not be
explained to investigators as a fraud indicator without more work.

**Every feature's curve crosses the base rate**, so each of the six moves providers
across the "more suspicious than average" line somewhere in its range.

## 6. Limitation that affects every number above

While running this I found a data problem that is not a PDP problem but does
condition every PDP result.

`gold_provider_features.csv` and `gold_provider_labels.csv` each hold 1,000
providers, but they share only **221 provider IDs**. The inner join in both Stage 2
scripts silently keeps those 221, which become 154 train and 67 validation rows.

That overlap is not a random sample. It is **31.7% positive, against 4.6% outside
the overlap** and a true population rate of about 9.4% (506 of 5,410). At least one
of the two exports was drawn with a rule correlated with the label, so the models,
curves and the 0.780 average precision all describe a small, fraud-enriched subset
rather than the provider population.

Consequences to state plainly:

- The 31.8% base-rate line on the plot is roughly three times the real prevalence.
- With 67 validation providers, individual swings are noisy. Treat the ranking as
  indicative and the exact decimals as provisional.
- The $130K-to-$155K threshold is a property of a model fit to 154 providers. It
  should not be quoted as an operational trigger.

This does not invalidate the method, the code or the plots, all of which are
correct and reproducible. It limits what the numbers can be claimed to describe.

## 7. What is now complete, and what is not

**Complete**
- PDP implemented, run, and rendered legibly on the probability scale.
- Numeric curves, per-feature summary and provenance committed as evidence.
- `README_EXPLAINED.md` documentation now matches the files that actually exist.
- Full Stage 2 image set verified byte-reproducible from source.

**Not done, and deliberately so**
- **ICE curves.** PDP shows the average response and hides disagreement between
  providers. ICE would show whether the `total_reimbursed` cliff is one shared
  threshold or several different ones averaged into a step. This is the natural
  next piece of PDP work and the only real gap in the method.
- **Two-way PDP.** No interaction surfaces were produced.
- **Rerun on a correct join.** Everything in section 5 should be regenerated once
  features and labels are exported for the same provider set. Both scripts will
  produce correct results unchanged once the input data is consistent.

## 8. How to reproduce

```bash
cd Milestone3
python make_stage2_plots_clear.py   # images
python make_pdp_evidence.py         # numeric evidence and provenance
```

Set `FWA_ROOT` if the gold CSVs sit elsewhere. Outputs land in `Milestone3/outputs/`.
