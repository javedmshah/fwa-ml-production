"""Stage 4 drift plots, legible version.

Reads outputs/stage4_drift_sensitivity.csv. Writes NEW files only; it never
touches stage4_drift_curves.png.

The original joined the points of each feature with a line. That line implies a
trajectory, but every point is an independent experiment, so the line has no
meaning. These replace it with one mark per experiment.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
d = pd.read_csv(f"{OUT}/stage4_drift_sensitivity.csv")
d = d[d.feature != "ALL top-4"].copy()

INK, MUTED, GRID = "#1f2328", "#57606a", "#d8dee4"
OK, WARN, BAD = "#2f7d32", "#b36b00", "#b3261e"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.linewidth": 0.8})

ALARM = 0.25      # the conventional PSI "investigate" threshold
HARM = -0.02      # an AP loss we would actually care about

def verdict(r):
    alarmed, harmed = r.PSI >= ALARM, r.dAP <= HARM
    if harmed and not alarmed:
        return "MISSED: silent while the model broke"
    if alarmed and not harmed:
        return "FALSE ALARM: shouted, nothing broke"
    if alarmed and harmed:
        return "correct catch"
    return "correctly quiet"

d["verdict"] = d.apply(verdict, axis=1)
COLORS = {"MISSED: silent while the model broke": BAD,
          "FALSE ALARM: shouted, nothing broke": WARN,
          "correct catch": OK, "correctly quiet": MUTED}
MARKERS = {"MISSED: silent while the model broke": "X",
           "FALSE ALARM: shouted, nothing broke": "^",
           "correct catch": "o", "correctly quiet": "o"}

# ---------- panel 1: did the alarm match the damage? ----------
fig, ax = plt.subplots(figsize=(13, 8.5), dpi=200)
ax.axhspan(d.dAP.min() * 1.15, HARM, color=BAD, alpha=0.05)
ax.axvspan(ALARM, 12, color=WARN, alpha=0.05)
ax.axhline(0, color=MUTED, lw=1)
ax.axhline(HARM, color=BAD, lw=1, ls=(0, (4, 3)))
ax.axvline(ALARM, color=WARN, lw=1, ls=(0, (4, 3)))

for v, g in d.groupby("verdict"):
    ax.scatter(g.PSI, g.dAP, s=130, c=COLORS[v], marker=MARKERS[v],
               edgecolor="white", linewidth=1.2, zorder=3, label=v)
stagger = {"claims_per_beneficiary": (14, 6), "peer_rz_reimbursed_per_beneficiary": (14, -30)}
for _, r in d.iterrows():
    exemplar = r.feature == "claims_per_beneficiary" and r["shift"] == "mean +10%"
    if r.dAP <= HARM or exemplar:
        off = stagger.get(r.feature, (10, 8)) if "shuffle" in r["shift"] else (10, 8)
        ax.annotate(f"{r.feature}\n{r['shift']}", (r.PSI, r.dAP),
                    textcoords="offset points", xytext=off,
                    fontsize=8.5, color=INK)
ax.set_xscale("symlog", linthresh=0.1, linscale=0.6)
ax.set_xlim(-0.02, 12)
ax.set_xticks([0, 0.1, 0.25, 1, 3, 10])
ax.set_xticklabels(["0\n(identical)", "0.10", "0.25\nalarm", "1", "3", "10"])
ax.set_xlabel("PSI, what the drift detector reported  (log scale past 0.10)", labelpad=10)
ax.set_ylabel("change in Average Precision\n(negative = model got worse)")
ax.set_title("Stage 4  The drift alarm does not track the damage\n"
             "28 controlled experiments: 4 features x 7 kinds of corruption",
             fontsize=14, pad=14, loc="left")
ax.grid(True, color=GRID, lw=0.7, alpha=0.7); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="lower right", frameon=True, fontsize=9.5, title="detector verdict",
          title_fontsize=9.5)
ax.annotate("a useful detector would put every point\non a line sloping down to the right",
            xy=(0.015, 0.06), xycoords="axes fraction", fontsize=9.5, color=MUTED)
fig.tight_layout()
fig.savefig(f"{OUT}/stage4_alarm_vs_damage.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- panel 2: every experiment, ranked by real damage ----------
e = d.sort_values("dAP").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(12, 10), dpi=200)
y = np.arange(len(e))
ax.barh(y, e.dAP, color=[COLORS[v] for v in e.verdict], height=0.68, zorder=3)
ax.axvline(0, color=MUTED, lw=1)
ax.axvline(HARM, color=BAD, lw=1, ls=(0, (4, 3)))
ax.set_yticks(y)
ax.set_yticklabels([f"{r.feature}  |  {r['shift']}" for _, r in e.iterrows()], fontsize=9)
for i, r in e.iterrows():
    off = -0.004 if r.dAP < 0 else 0.004
    ax.text(r.dAP + off, i, f"PSI {r.PSI:.2f}  ({r.PSI_band})", va="center",
            ha="right" if r.dAP < 0 else "left", fontsize=8.5, color=INK)
ax.set_xlim(e.dAP.min() - 0.14, max(e.dAP.max() + 0.06, 0.06))
ax.invert_yaxis()
ax.set_xlabel("change in Average Precision (negative = model got worse)", labelpad=10)
ax.set_title("Stage 4  Every experiment, worst damage first\n"
             "Read the PSI beside each bar: the longest bar scored PSI 0.00",
             fontsize=14, pad=14, loc="left")
ax.grid(True, axis="x", color=GRID, lw=0.7, alpha=0.7); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in COLORS]
ax.legend(handles, list(COLORS), loc="center left", fontsize=9.5,
          title="detector verdict", title_fontsize=9.5, frameon=True)
fig.tight_layout()
fig.savefig(f"{OUT}/stage4_experiments_ranked.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

print(d.verdict.value_counts().to_string())
print("\nmissed cases:")
print(d[d.verdict.str.startswith("MISSED")][["feature", "shift", "PSI", "dAP"]]
      .round(4).to_string(index=False))
print("\nwrote stage4_alarm_vs_damage.png and stage4_experiments_ranked.png")
