# Milestone 3 Outputs - Plain-English Guide

Everything in this folder was produced by one script,
`Milestone3/stages_1_4_runner.py`, in a single run on 2026-12-03.

This guide has two parts:

- **Part 1 - The metrics**, explained from scratch. Read this first.
- **Part 2 - Each file**, what's inside it and how to read it.

---

# Part 1: The metrics, explained from scratch

## What the model is actually doing

We have 221 healthcare providers. Some committed fraud (label `1`), most didn't
(label `0`). The model looks at 42 numbers describing each provider (how many
claims, how much money, how many diagnosis codes…) and outputs **a probability
between 0 and 1** - its guess at how likely that provider is fraudulent.

It does **not** output yes/no. It outputs a score. That matters for everything below.

We split the 221 providers into:

- **154 training** providers - the model studies these and learns patterns.
- **67 validation** providers - the model has never seen these. We test on them.

Testing on data the model already studied would be like grading a student on
the exact questions they memorised. The validation set is the real exam.

---

## AUC (Area Under the ROC Curve) - "can it rank?"

**Range: 0.5 = useless coin flip, 1.0 = perfect.**

Pick one real fraudster and one innocent provider at random. AUC is the
probability the model gives the fraudster the higher score.

> **Our AUC = 0.883** → if you hand the model a random fraud/innocent pair, it
> puts the fraudster on top **88% of the time**.

AUC is intuitive but has a trap: it rewards the model for sorting the big pile
of innocent providers correctly. When fraud is rare, that's easy and makes the
number look flattering. Hence the next metric.

## AP (Average Precision) - "is the top of the list clean?"

**Range: roughly the fraud rate (useless) to 1.0 (perfect).**

Two words you need:

- **Precision** = of the providers I flagged, what fraction really were fraud?
  *(Did I waste investigators' time?)*
- **Recall** = of all the real fraud out there, what fraction did I catch?
  *(Did I miss crimes?)*

These fight each other. Flag everybody → recall 100%, precision terrible. Flag
only your single most suspicious provider → precision maybe 100%, recall ~1%.

AP sweeps every possible cutoff and averages the precision across all of them.
It's one number summarising "how good is this model at putting fraud at the
**top** of the list" - which is exactly the real job, because a fraud team can only investigate the top N providers this month.

> **Our AP = 0.780.** A model that guessed randomly would score about **0.317**
> (the fraud rate in our sample). So 0.780 is genuinely much better than chance.

**AP is our primary metric.** AUC is the sanity check. Every "did this change
help?" question in Stages 3 and 4 is answered in AP.

### The `d` prefix: dAP and dAUC

`d` means **delta** - "change from baseline." The baseline is the full
42-feature model: AP 0.780, AUC 0.883.

- `dAP = -0.05` → that change made the model **worse** by 5 AP points.
- `dAP = +0.05` → that change made the model **better** by 5 AP points.
- `dAP = 0.00` → no effect at all.

**Negative = damage. Positive = improvement.** This one convention unlocks
the Stage 3 and Stage 4 files.

---

## Permutation importance - "how much does the model lean on this feature?"

Take one feature column, say `total_reimbursed`, and **shuffle it randomly**
between providers. Now that column is pure noise - the dollar amounts belong to
the wrong providers. Re-score the model and see how much AP dropped.

- Big drop → the model was relying heavily on that feature.
- No drop → the model wasn't really using it.

We shuffle 10 times per feature and average, because a single shuffle is luck.
That's why the file also has a `std` (standard deviation) column.

> `total_reimbursed` scores **0.229** - shuffling it costs 23 AP points.
> Everything else scores under 0.034. The model is essentially one feature
> plus garnish.

**Important:** the `std` column is often as large as the importance itself
(e.g. `avg_chronic_conditions` = 0.013 ± 0.016). When the error bar is bigger than the value, that feature's rank is noise. With only 67 validation rows, that's expected.

## SHAP - "why did *this one provider* get *this* score?"

Permutation importance gives one number per feature for the whole model. SHAP
goes per-provider: for provider PRV55450, it splits the prediction into
per-feature contributions that add up to the final score. "+0.3 because the
money was high, −0.1 because the patient count was normal."

Average the absolute contributions across all providers and you get a global
ranking you can compare to permutation importance.

> **Ours agree on only 4 of their top 10 features.** That disagreement is a
> real finding, not a bug - it means the feature rankings are unstable at this
> sample size. Two defensible methods, two different answers.

### How a SHAP value is actually computed

It is a fair-credit problem borrowed from game theory. Several features
cooperate to produce one prediction, and the question is how much of the result
each one deserves.

The recipe: **add features to the model one at a time and measure how much the
prediction moves when each one joins.** The answer depends on the order you add
them in, so you average over every possible order.

A trained model cannot accept 3 of its 4 inputs, so "this feature is absent" has
to be faked. It is done by **marginalising**: take a background set of real
providers, overwrite the present features with this provider's values, leave the
absent ones as the background has them, and average the model's output.

Worked on provider PRV52055 with a cut-down 4-feature model, where all 24
orderings can be enumerated by hand:

```
v(empty set) = -2.5235     nothing known: the base value
v(all four)  = -6.3322     everything known: this provider's raw score
difference   = -3.8087     this is what gets divided up
```

| feature | by hand, 24 orderings | SHAP library |
|---|---|---|
| total_reimbursed | -4.1791 | -4.1857 |
| n_inpatient_claims | -0.8874 | -0.8701 |
| claims_per_beneficiary | +0.3231 | +0.2861 |
| avg_chronic_conditions | +0.9347 | +0.9592 |
| **sum** | **-3.8087** | **-3.8105** |

The hand calculation matches the library, so nothing mysterious is happening.
This provider billed only $51,010, well below the cliff the ALE plot finds near
$465K, and that single fact drags their score down by 4.18.

**Why a library is needed.** 4 features means 16 coalitions and 24 orderings. 42
features means 4,398,046,511,104 coalitions. Brute force is impossible, so
TreeSHAP walks the tree structure instead and gets the exact answer in
polynomial time.

### Two things to know before quoting a SHAP number

**The values are log-odds, not probabilities.** A contribution of +3.73 does not
mean "+3.73 probability". It means the odds multiply by e^3.73, about 42 times.
The sum rule is `base value + sum of contributions = the model's raw score`,
which holds exactly: for the top-scoring provider PRV51145,
`-2.962 + 9.079 = 6.117`, which is P(fraud) = 0.998.

**The base value is -2.962, which is P = 0.049, not the 31.7% base rate.** It is
the average raw score the model emits, and this model pushes most providers very
low and a few very high.

**The runner uses the path-dependent estimator.** `shap.TreeExplainer(model)`
with no background data resolves to `feature_perturbation='tree_path_dependent'`,
which marginalises using training-row counts stored in the tree nodes rather than
a background sample. It is fast and needs no background set, but it is a
different estimator from the textbook one above, and the numbers differ by up to
about 9 percent on this model. Fine for ranking features. If a specific SHAP
number goes into the report, say which mode produced it.

## PDP (Partial Dependence) and ALE - "which *direction*, and how much?"

Importance tells you a feature matters. It doesn't tell you *how*. Does more
money mean more fraud, or less? Is it a straight line or a cliff edge?

Both answer that by sweeping a feature across its range and watching the
predicted probability move:

- **PDP** forces the feature to a value for *every* provider - including
  impossible combinations (a tiny clinic with $6M in claims). Simple, but can mislead where features are correlated.
- **ALE** only compares providers *within* each slice of the feature's real
  range, so it never invents impossible providers. More trustworthy here,
  because our features are heavily correlated (more claims → more money).

The **ALE range** (max minus min) is the useful summary: how many probability
points does this feature actually swing?

> `total_reimbursed` swings **0.446** - nearly half the probability scale.
> `n_inpatient_claims` swings **0.002** - essentially flat, even though
> permutation importance ranked it #2. When those two disagree, trust ALE on
> direction and shape.

---

## Drift, PSI and KS - "has the incoming data changed?"

A model is trained on last year's data. This year, providers behave
differently - billing software changes, a new policy kicks in, a new region
onboards. The data **drifts**, and a model trained on the old world quietly
rots. Drift detection is how you catch that *before* someone notices the fraud team is chasing nonsense.

The catch: in real life you learn the true labels months later. So drift
detectors work **without labels** - they only compare the shape of the data to what it looked like at training time.

**PSI (Population Stability Index)** chops the training distribution into 10
equal-sized buckets, then checks what fraction of the new data falls into each.
If the proportions shifted, PSI rises. The industry convention:

| PSI | Meaning |
|---|---|
| < 0.10 | no meaningful drift |
| 0.10 – 0.25 | moderate - keep an eye on it |
| > 0.25 | major - investigate |

**KS (Kolmogorov–Smirnov statistic)** does the same job differently: the single
largest gap between the two distributions' cumulative curves. 0 = identical,
1 = completely separated. `KS_p` is its p-value - below ~0.05 means the
difference is probably not just luck.

### The whole point of Stage 4

We **deliberately broke** the validation data in controlled ways - inflated a
feature by 10%, 25%, 50%, 100%, doubled its spread, blanked out 40% of it,
shuffled it - and for each break we recorded two things side by side:

1. What the drift detector **said** (PSI, KS).
2. What actually **happened to the model** (dAP).

A good detector should alarm loudly exactly when the model is actually hurt.
Part 2 shows that ours doesn't.

---

# Part 2: What's in each file

## `run_summary.json` - start here

Seven lines recording the run: baseline AP and AUC, 42 features, 154 train /
67 validation rows, whether SHAP ran, and the 6 top features. Every other file
is relative to these numbers. Open this first to know what "baseline" means.

## `stage1_feature_profile.csv` - the data health check

42 rows (one per feature) × 12 columns. First column, unnamed, is the feature
name. Think of it as the medical chart for your dataset.

| Column | What it tells you |
|---|---|
| `count` | non-missing values. All 221 here → nothing missing. |
| `mean`, `std` | average and spread |
| `min`, `50%`, `max` | smallest, middle (median), largest |
| `skew` | lopsidedness. 0 = symmetric; above ~2 = a long tail of extreme values |
| `null_pct` | % missing. **All zeros - your data is clean.** |
| `zero_pct` | % that are exactly 0 |
| `n_unique` | distinct values. `n_unique = 2` means it's really a yes/no flag |
| `pt_biserial_corr` | correlation with the fraud label, −1 to +1 |

**How to read it.** Sort by `pt_biserial_corr`: `total_reimbursed` is 0.60, the
strongest single-feature relationship with fraud - bigger money, more likely
fraud. Then sort by `skew`: `outpatient_reimbursed_per_claim` is 14.9, meaning
almost every provider is small and a handful are enormous. Highly skewed
features are the ones most likely to trip a drift alarm for trivial reasons,
which is exactly what Stage 4 confirms.

Note `has_inpatient` has `n_unique = 2` - it's a flag, not a measurement, and
it contributes nothing (Stage 3 confirms dAP = 0.000).

## `stage2_permutation_importance.csv` - what the model leans on

42 rows, sorted most to least important. Columns: feature name, `perm_imp_AP`
(AP lost when shuffled), `std` (variability over 10 shuffles).

**How to read it.** Compare each value to its own `std`. `total_reimbursed` is
0.229 ± 0.060 - the value dwarfs the error bar, so that's real. But
`avg_chronic_conditions` is 0.013 ± 0.016 - the error bar is *larger* than the
value, so its rank is meaningless.

**The headline: 20 of 42 features score zero or below.** Negative means the
model scored *better* with that column randomised - a hallmark of fitting noise.
Nearly half your features are dead weight.

## `stage2_shap_mean_abs.csv` - the second opinion

42 rows. Column header is literally `0` (a pandas quirk - it's the mean
absolute SHAP value). Bigger = more influence on individual predictions.

**How to read it.** Read it *against* the permutation file. Both agree
`total_reimbursed` is #1 by a mile. But SHAP ranks `diag_codes_per_claim` #3
and `avg_inpatient_los` #5 - and Stage 3 shows that **deleting** those two
features *improves* the model. So SHAP is telling you the model leans on them,
while ablation tells you that leaning is harmful. Both are true: the model is
using them, and it shouldn't be.

## `stage2_pdp_clear.png` - shape, 6 panels

The top 6 features. X-axis = feature value, Y-axis = predicted fraud
probability on a common 0 to 1 scale. The dashed line is the base rate, so above
it means this feature value pushes toward fraud. Upward slope = higher values
push toward fraud. Flat = ignored. Steps and cliffs are normal, because this is
a tree model and it makes hard splits rather than smooth curves. The grey ticks
along the bottom are a rug plot, one mark per real provider: where the rug is
empty the curve is extrapolation.

## `stage2_ale_clear.png` and `stage2_ale_shared_scale.png` - shape, done properly

Same 6 features, the honest version. The Y-axis is **centred on zero**: above
the line = pushes toward fraud relative to an average provider, below = pushes
away. Judge each panel by its **vertical travel**, not its wiggliness - a line
that climbs 0.45 matters, a line that jitters within 0.002 does not.

`total_reimbursed` climbs hard. `n_inpatient_claims` is a flat line. That
contrast is the main thing to take from these images. Full walkthrough,
including how the 40 bins are built, is in the appendix.

## `stage2_shap_summary.png` - the per-provider picture

The beeswarm plot. The underlying object is a **67 x 42 matrix**: one row per
validation provider, one column per feature, each cell that feature's
contribution to that provider's score. The image shows the **top 15 rows of
42**, ranked by mean absolute contribution.

**Each dot is one provider on one feature.** 67 dots per row, about 1,000 dots
in all. Left of centre = that provider's score was pushed down, right = pushed
up. **Colour is the feature's value** for that provider: red is high, blue is
low. Vertical thickness is only crowding, where many providers share a
contribution value and the dots stack to stay visible.

**The x-axis is log-odds, not probability.** That is why `total_reimbursed`
reaches +3.73 rather than something below 1. See the SHAP section in Part 1.

**How to read a row.** Look at `total_reimbursed`: blue dots far left, red far
right, correlation between feature value and contribution **+0.744**. Concretely,
28 providers get a negative contribution with a median of $75,025, and 39 get a
positive one with a median of $386,530. Clean, monotone, believable.

Now look at `renal_disease_share`, row 8. The **red dots are on the left**,
correlation **-0.824**. The model has learned that a higher share of
renal-disease patients pushes the score *down*. `distinct_diag_codes_per_claim`
is the same at -0.644. An inverted row is not a bug, but it is worth being able
to explain before anyone sees it.

The fat vertical bundle at zero on `n_inpatient_claims` means most providers get
no contribution at all from it, which matches its ALE effect range of 0.002.

**The thing worth flagging.** SHAP ranks `diag_codes_per_claim` 3rd and
`avg_inpatient_los` 5th, but Stage 3 shows that **deleting** those two features
*improves* AP by 0.038 and 0.043. Both results are correct and they answer
different questions: SHAP says the model leans on them, ablation says that
leaning is harmful.

## `stage3_ablation.csv` - what happens when you remove things

53 rows in three blocks. Columns: `removed`, `n_feat` (features remaining),
`AP`, `AUC`, `dAP`, `dAUC`.

1. **Row 1** - `none (baseline)`, dAP = 0 by definition.
2. **42 rows** - one feature deleted, model fully retrained from scratch.
3. **6 rows** - `GROUP:` an entire theme deleted (all 10 dollar features, all
   9 volume features, …). This catches features that are individually
   redundant but collectively essential: drop one money feature and a
   correlated one covers for it; drop all ten and the model is blind.
4. **4 rows** - `KEEP-ONLY top-k`, going the other way: keep *only* the top
   3 / 5 / 10 / 20 features and throw the rest away.

**How to read it.** Sort by `dAP` ascending. Most negative at the top = most
damaging to remove = most essential.

Only two things genuinely hurt: `total_reimbursed` (−0.026) and the whole
`dollar` group (−0.025). Nearly everything else is harmless or helpful to
delete - removing `zero_reimbursed_share` alone **gains** 0.058.

And the row that should worry you: **`KEEP-ONLY top-5` scores AP 0.874, a full
+0.094 above the 42-feature model.** A model with 5 features beats your model
with 42. With 154 training rows and 42 columns, the model memorises noise. This
is overfitting, stated as a measurement rather than a suspicion.

## `stage4_drift_sensitivity.csv` - the most important file here

33 rows: 4 features × 7 kinds of damage, plus 5 rows where all four features
are broken at once. Columns: `feature`, `shift` (what we broke), `PSI`,
`PSI_band`, `KS`, `KS_p`, `AP`, `dAP`, `dAP_pct` (% change, easier to read),
`AUC`, `dAUC`.

**How to read it.** Put a finger on the PSI column and another on `dAP`, and
check whether they move together. They should. They don't:

| What we did | Detector said | Model actually |
|---|---|---|
| Shuffled `total_reimbursed` | **PSI 0.000, KS 0.000 - "no drift"** | **AP −44.9%** |
| `claims_per_beneficiary` +10% | **PSI 3.73 - "MAJOR"** | AP −0.03% |
| `total_reimbursed` variance ×2 | PSI 3.27 - "MAJOR" | AP **+0.9%** (better!) |
| All top-4 doubled | PSI 3.39 - "MAJOR" | AP −11.6% |

Two failures, opposite directions:

- **The miss (dangerous).** Shuffling preserves the distribution *exactly* - 
  same values, wrong owners. PSI and KS only look at distribution shape, so
  they see nothing: 0.000, total silence. Meanwhile the model's best feature
  has gone completely dead and AP has almost halved. **Your most important
  feature can break completely while the monitor reports all clear.**
- **The false alarm (expensive).** `claims_per_beneficiary` is a ratio packed
  into a narrow range, so its 10 buckets are razor-thin and a harmless 10%
  nudge shoves everything across bucket edges. PSI screams MAJOR; the model
  doesn't notice. Page on-call at 3am for nothing, three times, and people stop
  reading the alerts.

The script prints the summary at the bottom of the run:

```
pearson(PSI, -dAP) = -0.148
pearson(KS,  -dAP) = -0.305
```

Correlation runs −1 to +1. A useful detector would score strongly **positive**
(more drift → more damage). Ours are **negative** - on this model a louder
drift alarm weakly predicts *less* damage. The detector is worse than useless
here; it's actively misleading.

**What to do about it**, and this is the Milestone 3 conclusion:

1. Don't trigger retraining on a PSI threshold alone. It misses the failure
   that matters most and fires on ones that don't matter at all.
2. Add a label-independent check PSI can't do: watch the distribution of the
   model's own **predictions**. Shuffling a key feature changes the score
   distribution even when every input distribution is untouched.
3. Set thresholds **per feature**, calibrated against measured AP damage like
   the table above. A flat 0.25 for all 42 features is why both failures happen.
4. Track real AP whenever labels eventually arrive, however delayed. It's the
   only ground truth; drift scores are only ever a proxy.

## `stage4_alarm_vs_damage.png` and `stage4_experiments_ranked.png`

The same story as a picture, and the clearest evidence in this folder.

**`stage4_experiments_ranked.png`** puts all 28 single-feature experiments on
one horizontal bar chart, worst damage at the top, with the PSI printed beside
each bar. The top four bars are the longest, and every one of them reads
`PSI 0.00 (none)`. That one visual says the whole thing.

**`stage4_alarm_vs_damage.png`** is a quadrant scatter. X is what the detector
reported (PSI, log-scaled past 0.10 so the 0 to 0.25 region is actually
visible). Y is what really happened to AP. Shaded bands mark "the detector
alarmed" past 0.25 and "the model was actually harmed" below -0.02. Each point
carries a verdict:

| Verdict | Count | Meaning |
|---|---|---|
| correctly quiet | 11 | nothing broke, detector silent |
| **FALSE ALARM** | **11** | detector shouted, model was fine |
| **MISSED** | **5** | detector silent, model broke |
| correct catch | 1 | detector alarmed, model really was harmed |

**Out of 28 experiments the detector was right 12 times and wrong 16.** Worse
than a coin flip at the job it exists to do. And the single correct catch sits
at -0.021 AP, barely past the harm line.

A useful detector would put every point on a line sloping down to the right.
These do not, and that is the result.

# The one caveat that qualifies everything above

The two source CSVs describe **different sets of providers**:

- `gold_provider_labels.csv` covers PRV51001–PRV52248
- `gold_provider_features.csv` samples PRV51003–PRV57732
- **Only 221 of 1000 rows survive the join** (22.1%)

The overlap is also not a random sample: the full label file is **10.6% fraud**,
but our 221 joined rows are **31.7% fraud** - three times the true rate.

So: 154 training rows, 67 validation rows, at a 3×-inflated fraud rate. The
code is correct and the pipeline runs end to end, but treat the numbers as a
**smoke test, not a result**. Specifically:

- A single provider moving across the threshold shifts AP by over 1 point.
- Feature rankings are unstable (hence SHAP and permutation disagreeing 6/10).
- The absolute AP of 0.780 will not survive contact with the real 10.6% base
  rate - AP falls when positives get rarer.

The highest-value next step is fixing the export so features and labels cover
the same providers. The Stage 4 conclusions about PSI are the exception - the
shuffle-blindness is a mathematical property of PSI, not an artifact of our
small sample, and it will hold at any size.

---

# Appendix A: the legible Stage 2 images

The first Stage 2 plots, `stage2_pdp.png` and `stage2_ale.png`, had unreadable
axes. They were replaced by these three and then deleted.

| File | Built by |
|---|---|
| `stage2_pdp_clear.png` | `make_stage2_plots_clear.py` |
| `stage2_ale_clear.png` | same, shapes visible |
| `stage2_ale_shared_scale.png` | same, honest relative sizes |
| `stage2_pdp_curves.csv` | `make_pdp_evidence.py`, the numbers behind the PDP panels |
| `stage2_pdp_summary.csv` | same, per-feature swing and direction |
| `stage2_pdp_provenance.json` | same, commit, versions, seed, split sizes |

Regenerate with `python make_stage2_plots_clear.py` and `python make_pdp_evidence.py`.

See `PDP_Report.md` for the PDP close-out, including a swing-inside-the-IQR check
that reconciles PDP against ALE, and a data-join limitation that conditions every
number in this file.

### What was wrong before

1. The x-axis label collided with the `1e6` scientific-notation box, so
   `total_reimbursed` rendered as `total_reimbursed1e6`.
2. Two panels in the bottom row ran their labels together into
   `peer_rz_reimbursed_per_beneficiaryavg_chronic_conditions`.
3. The old ALE figure had no x-axis labels at all and no y-axis labels.
4. Worst of all, every ALE panel was autoscaled independently. That made
   `n_inpatient_claims` look like a dramatic ramp when its true effect range is
   0.002, against 0.446 for `total_reimbursed`. The picture said the two
   features were comparable. They differ by a factor of 180.

### `stage2_pdp_clear.png`

Each panel: x-axis is the feature, y-axis is the predicted probability of fraud.

- The y-axis is now **probability from 0 to 1**, not log-odds. The old version
  showed values from -4 to +1, which are not probabilities and cannot be read
  as "how likely is fraud".
- **All six panels share the same y-axis**, so panel heights compare directly.
- The **dashed horizontal line is the base rate** (31.7%), the model's guess
  knowing nothing. Above the line means this feature value pushes toward fraud,
  below means away from it.
- Dollar ticks read `$500K` and `$1.5M` instead of `0.5` with a stray `1e6`.
- The small grey ticks along the bottom are a **rug plot**: one mark per real
  provider. Where the rug is empty, the curve is extrapolation, so ignore it.
  Notice almost every provider sits below $500K.
- Each panel states its **swing**, the distance from lowest to highest point.

Read it like this: `total_reimbursed` swings 0.50, from near 0.03 up to 0.53,
with a cliff just under $500K. Cross that line and the model roughly doubles
its estimate. `avg_chronic_conditions` swings 0.02, a flat line, so it barely
participates despite ranking 5th in permutation importance.

### `stage2_ale_clear.png` and `stage2_ale_shared_scale.png`

Same six features, same data, two deliberately different y-axis choices. You
need both, and the reason is the point of the pair.

- **`stage2_ale_clear.png`** autoscales each panel, so you can see the *shape*
  of a weak feature. But heights do **not** compare across panels. Check the
  y-axis numbers before believing a steep line: `n_inpatient_claims` tops out
  at 0.0024 while `total_reimbursed` reaches 0.30.
- **`stage2_ale_shared_scale.png`** puts every panel on one scale. Now a flat
  line really is a weak feature. `total_reimbursed` and
  `peer_rz_reimbursed_per_beneficiary` are the only two that move;
  `n_inpatient_claims` and `avg_chronic_conditions` are visibly flat.

In both, the y-axis is **effect relative to an average provider**, centred on
zero. Above the grey zero line means pushing toward fraud. The stated effect
range is **bold when above 0.05** and grey below, so the features that matter
are findable at a glance.

### Where the 40 bins come from

The bins are **not drawn anywhere on the chart**. They are a parameter in the
code, and the plotted line is just 40 points joined up.

`make_stage2_plots_clear.py` line 148, a default argument that is never passed
explicitly:

```python
def ale_1d(m, X, feature, grid=40):
```

Line 150, where the 41 edges are cut:

```python
qs = np.unique(np.quantile(x, np.linspace(0, 1, grid + 1)))
```

`np.quantile` places the edges so each bin holds the **same number of
providers**, not so each covers the same width. That is why bin 0 spans $12.5K
to $16.4K, a $4K width, while bin 36 spans $635K to $1.14M, a $500K width. Both
hold 2 providers. With 67 providers and 40 bins, every bin holds 1 or 2.

Line 163 returns only the **midpoint** of each bin:

```python
return (qs[:-1] + qs[1:]) / 2, ale
```

The edges are discarded and never reach the plotting code. So every step and
cliff you see is a segment between two consecutive bin midpoints.

### Worked example: the `total_reimbursed` panel

**37 of the 40 bins have a local effect of exactly 0.0000.** A gradient-boosted
tree does not respond smoothly. It learns a few hard thresholds and is
indifferent to movement between them. Three bins carry the whole curve:

| Where | Local effect | Cumulative ALE |
|---|---|---|
| bins 0-15, $12.5K to $137K | 0.0000 | **-0.156** (flat floor) |
| **bin 16, $137K to $150K** | **+0.120** | -0.035 |
| bins 17-26 | 0.0000 | -0.035 |
| bin 27, $349K to $381K | +0.017 | -0.018 |
| **bin 30, $449K to $482K** | **+0.308** | **+0.290** |
| bins 31-39, up to $1.96M | 0.0000 | +0.290 (flat ceiling) |

So the panel is a staircase with one small step and one cliff. The cliff at
roughly $465K is a single step of +0.308, which is 69 percent of the feature's
total influence concentrated in one $33K-wide band. Above $482K the curve is
dead flat: **the model does not distinguish a $600K provider from a $1.96M
provider at all.**

Checked against the actual labels, the cliff is real:

```
fraud rate below $482,010:  17.3%  (n=52)
fraud rate above $482,010:  80.0%  (n=15)
```

Two cautions. The right half of the curve rests on very few providers: bins
36-39 cover $635K to $1.96M, two thirds of the x-axis width, on 7 providers
between them. And the 80 percent figure is 12 of 15 providers, so two providers
moving would swing it by 13 points. Report the shape, not the threshold.

The measured ranges:

| Feature | Effect range |
|---|---|
| total_reimbursed | 0.446 |
| peer_rz_reimbursed_per_beneficiary | 0.291 |
| claims_per_beneficiary | 0.081 |
| n_distinct_drg_codes | 0.058 |
| avg_chronic_conditions | 0.011 |
| n_inpatient_claims | 0.002 |

That bottom row is the finding worth writing down. Permutation importance
ranks `n_inpatient_claims` **second**, but its ALE effect range is 0.002,
essentially nothing. Shuffling it hurts the model, yet moving it changes almost
no prediction. The usual explanation is correlation: it carries information
that overlaps with `total_reimbursed`, and shuffling it breaks that pairing
without the feature itself driving the score. This is exactly why Stage 2 runs
several methods instead of trusting a single importance ranking.


---

# Appendix B: the legible Stage 4 images

`stage4_drift_curves.png` was not merely cramped, it was structurally
misleading. It was replaced by two files and then deleted.

| File | Built by |
|---|---|
| `stage4_alarm_vs_damage.png` | `make_stage4_plots_clear.py` |
| `stage4_experiments_ranked.png` | same |

Regenerate with `python make_stage4_plots_clear.py`. It reads
`stage4_drift_sensitivity.csv`, so nothing is refitted.

### What was wrong before

1. **It joined the points with lines.** Each point is a separate, independent
   experiment: "+10% shift", "variance x2", "shuffle". There is no path between
   them. The line implied a trajectory that does not exist, so the zigzag meant
   nothing.
2. **The x-axis ran to 10**, because `claims_per_beneficiary` produces PSI
   values of 3.7 to 10.4. That squashed the 0 to 0.25 region, where almost all
   the action is, into the leftmost 2 percent of the plot.
3. **The 0.10 and 0.25 threshold lines were jammed against the y-axis**,
   invisible at that scale.
4. **The single most important point was unlabelled**: bottom left, PSI 0.00,
   AP -0.35.

### How the verdicts are assigned

Two thresholds, both stated in the script:

```python
ALARM = 0.25      # the conventional PSI "investigate" threshold
HARM  = -0.02     # an AP loss we would actually care about
```

Every experiment lands in one of four boxes, and the colour and marker shape
both encode it, so the chart does not depend on colour alone.

### The five misses

```
total_reimbursed    shuffle       PSI 0.0000   AP -0.3502
n_inpatient_claims  shuffle       PSI 0.0000   AP -0.1028
peer_rz_reimb_...   shuffle       PSI 0.0000   AP -0.0498
claims_per_benef.   shuffle       PSI 0.0000   AP -0.0366
total_reimbursed    40% missing   PSI 0.0807   AP -0.0245
```

**Why shuffling scores exactly 0.0000.** PSI compares distributions. Shuffling a
column reassigns the same values to different providers, so the distribution is
bit-for-bit identical and PSI is mathematically forced to zero. Meanwhile the
link between the feature and the label is destroyed. The most predictive feature
in the model can go completely dead and a PSI monitor is structurally incapable
of noticing.

**The eleven false alarms** are mostly `claims_per_beneficiary`, a ratio packed
into the narrow range 1.0 to 3.0. Its 10 quantile buckets are razor-thin, so a
harmless 10 percent nudge shoves everything across bucket edges: PSI 3.73,
"MAJOR", actual damage 0.03 percent.
