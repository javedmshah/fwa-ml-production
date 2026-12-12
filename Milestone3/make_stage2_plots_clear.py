"""Stage 2 plots, legible version.

Writes NEW files and never touches stage2_pdp.png or stage2_ale.png:
  stage2_pdp_clear.png         partial dependence, probability scale
  stage2_ale_clear.png         ALE, per panel scale
  stage2_ale_shared_scale.png  ALE, one shared scale so sizes compare honestly
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

ROOT = os.environ.get(
    "FWA_ROOT",
    "/Users/irfanshaik/Desktop/Coursework/Fall_2026/ML_In_Production/ResearchProject")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
SEED = 42

INK, MUTED, LINE, GRID = "#1f2328", "#57606a", "#2a6fb3", "#d8dee4"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.size": 11, "axes.labelsize": 11, "axes.titlesize": 12,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.linewidth": 0.8,
})

# ---- data and model, same recipe as the stage runner ----
features = pd.read_csv(f"{ROOT}/gold_provider_features.csv")
labels = pd.read_csv(f"{ROOT}/gold_provider_labels.csv")
labels["label"] = labels["is_potential_fraud"].astype(int)
df = features.merge(labels[["provider_id", "label"]], on="provider_id", how="inner")

LEAK = {"potentialfraud", "potential_fraud", "label", "is_fraud", "is_potential_fraud"}
NON_FEATURE = {"provider_id", "Provider", "Provider_s", "split", "label", "label_source",
               "size_band", "peer_group", "feature_set_version",
               "feature_window_start", "feature_window_end"}
FEATURES = [c for c in df.columns if c not in NON_FEATURE and c.lower() not in LEAK
            and pd.api.types.is_numeric_dtype(df[c])]
df[FEATURES] = df[FEATURES].astype(float)

tr, va = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df["label"])
X_tr, y_tr, X_va, y_va = tr[FEATURES], tr["label"], va[FEATURES], va["label"]
model = HistGradientBoostingClassifier(random_state=SEED).fit(X_tr, y_tr)
base_ap = average_precision_score(y_va, model.predict_proba(X_va)[:, 1])

pi = permutation_importance(model, X_va, y_va, scoring="average_precision",
                            n_repeats=10, random_state=SEED)
imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)
top = imp.head(6).index.tolist()
print(f"baseline AP {base_ap:.4f}; panels: {top}")

# ---- readable tick labels, no 1e6 offset box colliding with the title ----
DOLLARS = ("reimbursed", "deductible")

def is_money(f):
    return any(k in f for k in DOLLARS) and not f.startswith("peer_rz")

def fmt_for(feat):
    money = is_money(feat)
    def f(v, _pos):
        a = abs(v)
        if a >= 1_000_000:
            s = f"{v/1_000_000:.1f}M".replace(".0M", "M")
        elif a >= 1_000:
            s = f"{v/1_000:.0f}K"
        elif a >= 10:
            s = f"{v:.0f}"
        elif a >= 1:
            s = f"{v:.1f}".rstrip("0").rstrip(".")
        else:
            s = f"{v:.2f}".rstrip("0").rstrip(".")
            if s in ("", "-"):
                s = "0"
        return ("$" + s) if money and v >= 0 else s
    return FuncFormatter(f)

def wrap(name, width=26):
    out, line = [], ""
    for part in name.split("_"):
        cand = (line + "_" + part) if line else part
        if len(cand) > width and line:
            out.append(line); line = part
        else:
            line = cand
    out.append(line)
    return "\n".join(out)

UNITS = {"total_reimbursed": "dollars reimbursed, all claims",
         "n_inpatient_claims": "inpatient claims (count)",
         "claims_per_beneficiary": "claims per beneficiary (ratio)",
         "peer_rz_reimbursed_per_beneficiary": "robust z-score vs peer group",
         "avg_chronic_conditions": "average chronic conditions",
         "n_distinct_drg_codes": "distinct DRG codes (count)"}

def dress(ax, feat, rug=None):
    ax.set_xlabel(UNITS.get(feat, feat), labelpad=8, color=INK)
    ax.xaxis.set_major_formatter(fmt_for(feat))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, prune=None))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(True, color=GRID, lw=0.7, alpha=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if rug is not None:
        ax.plot(rug, np.full_like(rug, ax.get_ylim()[0]), "|", color=MUTED,
                ms=6, alpha=0.45, clip_on=False)

# ---------------- PDP, on the probability scale ----------------
fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.5), dpi=200)
for ax, feat in zip(axes.ravel(), top):
    pd_res = partial_dependence(model, X_va, [feat], response_method="predict_proba",
                                method="brute", kind="average", grid_resolution=60)
    xs = np.asarray(pd_res["grid_values"][0], dtype=float)
    ys = np.asarray(pd_res["average"])
    ys = ys[-1] if ys.ndim > 1 else ys
    ax.plot(xs, ys, lw=2, color=LINE, solid_capstyle="round")
    ax.set_ylim(0, 1)
    ax.axhline(y_tr.mean(), color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_title(feat, pad=10, color=INK)
    ax.annotate(f"swing {ys.max()-ys.min():.2f}", xy=(0.97, 0.06),
                xycoords="axes fraction", ha="right", fontsize=10, color=MUTED)
    dress(ax, feat, rug=X_va[feat].to_numpy())
for ax in axes[:, 0]:
    ax.set_ylabel("predicted P(fraud)", color=INK)
axes[0, 0].annotate("dashed line = base rate", xy=(0.03, 0.90),
                    xycoords="axes fraction", fontsize=9, color=MUTED)
fig.suptitle("Stage 2  Partial dependence, top 6 features by permutation importance",
             fontsize=15, y=0.985)
fig.text(0.5, 0.012, "Y axis is the predicted probability of fraud, 0 to 1, on a common "
         "scale so panels compare directly. Ticks on the baseline show where providers "
         "actually sit.", ha="center", fontsize=10, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
fig.savefig(f"{OUT}/stage2_pdp_clear.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------- ALE ----------------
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
    ale = np.cumsum(diffs)
    ale -= np.average(ale, weights=counts)
    return (qs[:-1] + qs[1:]) / 2, ale

curves = {f: ale_1d(model, X_va, f) for f in top}
span = max(a.max() - a.min() for _, a in curves.values())

def ale_figure(path, shared, subtitle):
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.5), dpi=200)
    for ax, feat in zip(axes.ravel(), top):
        xs, ys = curves[feat]
        rng = ys.max() - ys.min()
        ax.axhline(0, color=MUTED, lw=1)
        ax.plot(xs, ys, lw=2, color=LINE, solid_capstyle="round")
        if shared:
            pad = span * 0.08
            mid = (ys.max() + ys.min()) / 2
            ax.set_ylim(mid - span / 2 - pad, mid + span / 2 + pad)
        ax.set_title(feat, pad=10, color=INK)
        ax.annotate(f"effect range {rng:.3f}", xy=(0.97, 0.06),
                    xycoords="axes fraction", ha="right", fontsize=10,
                    color=INK if rng > 0.05 else MUTED,
                    weight="bold" if rng > 0.05 else "normal")
        dress(ax, feat, rug=X_va[feat].to_numpy())
    for ax in axes[:, 0]:
        ax.set_ylabel("effect on P(fraud)\nvs an average provider", color=INK)
    fig.suptitle("Stage 2  Accumulated local effects, top 6 features", fontsize=15, y=0.985)
    fig.text(0.5, 0.012, subtitle, ha="center", fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

ale_figure(f"{OUT}/stage2_ale_clear.png", False,
           "Each panel is autoscaled, so shapes are visible but heights do NOT compare. "
           "Read the stated effect range, not the steepness. See stage2_ale_shared_scale.png.")
ale_figure(f"{OUT}/stage2_ale_shared_scale.png", True,
           "All panels share one y-axis height, so a flat line really is a weak feature. "
           "total_reimbursed dominates; n_inpatient_claims is almost flat.")

print("effect ranges:")
for f in top:
    xs, ys = curves[f]
    print(f"  {f:<40} {ys.max()-ys.min():.4f}")
print("wrote:", *(p for p in sorted(os.listdir(OUT)) if p.endswith("clear.png")
                  or p.endswith("shared_scale.png")))
