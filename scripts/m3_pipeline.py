"""M3 end-to-end demo on SYNTHETIC data: train, monitor drift, retrain with a gate, roll back.

Runs in about a minute with no real data and no Databricks workspace, so it also runs
in GitHub Actions. The Databricks notebooks in ``notebooks/m3_*`` run the same
``fwa.drift`` and ``fwa.model`` code on the real Gold table.

Steps
  1. Synthetic claims for a fixed provider population. Reference window = Jan to Jun 2009.
  2. Provider-disjoint split, train LR and HGB, champion on validation PR-AUC, register v1.
  3. For each drift scenario, build the Jul to Dec 2009 window, then compute feature drift
     (PSI, KS, null rates) and prediction drift (score PSI, top-20 Jaccard, Spearman).
  4. Retraining on the drifted window: candidate must pass the quality gate to be promoted.
     A second, deliberately broken candidate (shuffled labels) must be REJECTED.
  5. Rollback demo: move @champion back to the previous version.
  6. Partial dependence plots with the reference and drifted feature distributions.
  7. Export the champion for the Docker scorer.

Usage (repo root):
    python scripts/m3_pipeline.py --out docs/milestones/M3/evidence --artifacts artifacts
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fwa.ab import assign, permutation_test  # noqa: E402
from fwa.drift import feature_drift, prediction_drift, summarize  # noqa: E402
from fwa.evaluate import quality_metrics  # noqa: E402
from fwa.features import build_provider_features, feature_columns  # noqa: E402
from fwa.model import (SEED, GateConfig, LocalRegistry, data_fingerprint, git_sha,  # noqa: E402
                       quality_gate, train_and_select)
from fwa.split import make_provider_split  # noqa: E402
from fwa.synthetic import SCENARIOS, make_profiles, make_raw_tables  # noqa: E402

REF_WINDOW = ("2009-01-01", "2009-06-30")
CUR_WINDOW = ("2009-07-01", "2009-12-31")
RETRAIN_SCENARIO = "upcoding"


def window_features(profiles, window, scenario, seed):
    raw = make_raw_tables(profiles, *window, drift=SCENARIOS[scenario], seed=seed)
    return build_provider_features(raw)


def labeled(features, split):
    return split.merge(features, on="Provider", how="inner", validate="one_to_one")


def parts(df, cols):
    out = {}
    for name in ["train", "validation", "test"]:
        d = df[df["split"] == name].reset_index(drop=True)
        out[name] = (d[cols], d["label"].to_numpy(), d["Provider"])
    return out


def top_features(model, X, y, cols, n=8):
    from sklearn.inspection import permutation_importance
    imp = permutation_importance(model, X, y, scoring="average_precision", n_repeats=5, random_state=SEED)
    order = np.argsort(-imp.importances_mean)
    return pd.DataFrame({"feature": np.array(cols)[order], "importance": imp.importances_mean[order]}).head(n)


def plot_psi_heatmap(long: pd.DataFrame, path: Path):
    import matplotlib.pyplot as plt
    pivot = long.pivot(index="feature", columns="scenario", values="psi")
    pivot = pivot.loc[pivot.max(axis=1).sort_values(ascending=False).index[:14]]
    cols = [c for c in SCENARIOS if c in pivot.columns]
    pivot = pivot[cols]
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(np.clip(pivot.values, 0, 0.6), cmap="YlOrRd", vmin=0, vmax=0.6, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(pivot)), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.35 else "black")
    fig.colorbar(im, ax=ax, label="PSI (clipped at 0.6). Warn > 0.10, alert > 0.25")
    ax.set_title("Feature drift (PSI): Jan-Jun 2009 reference vs Jul-Dec 2009, by scenario")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_scores(ref_scores, cur_by_scenario: dict, path: Path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(cur_by_scenario), figsize=(4 * len(cur_by_scenario), 3.2), sharey=True)
    bins = np.linspace(0, 1, 26)
    for ax, (name, (scores, pred)) in zip(np.atleast_1d(axes), cur_by_scenario.items()):
        ax.hist(ref_scores, bins=bins, alpha=0.55, label="reference", density=True)
        ax.hist(scores, bins=bins, alpha=0.55, label="current", density=True)
        ax.set_title(f"{name}\nscore PSI {pred['score_psi']:.2f}, top-20 Jaccard {pred['top20_jaccard']:.2f}",
                     fontsize=9)
        ax.set_xlabel("champion risk score")
        ax.set_yscale("log")
    np.atleast_1d(axes)[0].legend()
    np.atleast_1d(axes)[0].set_ylabel("density")
    fig.suptitle("Prediction drift: champion score distribution, reference vs current window", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_pdp(model, X_ref, cur_by_feature: dict, features: list[str], path: Path):
    """PDP + ICE on the reference data, with reference and drifted distributions underneath."""
    import matplotlib.pyplot as plt
    from sklearn.inspection import partial_dependence
    fig, axes = plt.subplots(1, len(features), figsize=(4.3 * len(features), 3.6))
    for ax, feat in zip(np.atleast_1d(axes), features):
        X_ref = X_ref.astype(float)
        lo, hi = np.nanpercentile(pd.concat([X_ref[feat], cur_by_feature[feat][1][feat]]), [1, 99])
        grid = np.linspace(lo, hi, 40)
        pd_res = partial_dependence(model, X_ref, [feat], kind="both", custom_values={feat: grid})
        ice = pd_res["individual"][0]
        sample = np.random.default_rng(0).choice(len(ice), size=min(40, len(ice)), replace=False)
        for i in sample:
            ax.plot(grid, ice[i], color="grey", alpha=0.15, lw=0.8)
        ax.plot(grid, pd_res["average"][0], color="black", lw=2.2, label="PDP (average)")
        ax.set_ylim(0, 1)
        ax.set_xlabel(feat)
        ax.set_ylabel("predicted risk")
        ax2 = ax.twinx()
        scen, cur = cur_by_feature[feat]
        hb = np.linspace(lo, hi, 30)
        ax2.hist(X_ref[feat].clip(lo, hi), bins=hb, alpha=0.30, color="tab:blue", density=True, label="reference")
        ax2.hist(cur[feat].clip(lo, hi), bins=hb, alpha=0.30, color="tab:red", density=True, label=f"current ({scen})")
        ax2.set_yticks([])
        ax2.set_ylim(0, ax2.get_ylim()[1] * 3)  # keep histograms in the bottom third
        ax.set_title(feat, fontsize=10)
        if ax is np.atleast_1d(axes)[0]:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    fig.suptitle("Partial dependence (black) and ICE (grey) of the champion; bars = feature distribution "
                 "before and after drift", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/milestones/M3/evidence")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--providers", type=int, default=3000)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--fail-on-alert", action="store_true",
                    help="exit 1 if the no_drift scenario raises an alert (false-alarm check for CI)")
    args = ap.parse_args()
    out, art = Path(args.out), Path(args.artifacts)
    out.mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:12]
    run_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # 1-2. Reference window, split, train, register champion v1
    profiles = make_profiles(n_providers=args.providers, seed=SEED)
    split = make_provider_split(profiles.labels, seed=SEED)
    ref = window_features(profiles, REF_WINDOW, "no_drift", seed=1)
    cols = feature_columns(ref)
    ref_l = labeled(ref, split)
    P = parts(ref_l, cols)
    name, champion, val_results = train_and_select(P["train"][0], P["train"][1], *P["validation"])
    ref_test = quality_metrics(P["test"][1], champion.predict_proba(P["test"][0])[:, 1], P["test"][2])
    print(f"[train] champion={name} val PR-AUC={val_results[name]['pr_auc']:.3f} test P@20={ref_test['precision_at_20']:.2f}")

    reg = LocalRegistry(art / "registry")
    reg.state = {"model_name": "fwa_provider_ranker", "versions": [], "aliases": {}, "events": []}  # fresh demo
    v1 = reg.register(champion, {
        "algorithm": name, "features": cols, "training_window": REF_WINDOW,
        "training_data_sha256": data_fingerprint(ref_l[cols]), "split_seed": SEED,
        "validation_metrics": val_results[name], "test_metrics": ref_test, "data": "synthetic"})
    reg.set_champion(v1, "initial training")

    imp = top_features(champion, P["validation"][0], P["validation"][1], cols)
    imp.to_csv(out / "feature_importance.csv", index=False)
    important = imp["feature"].tolist()

    # 3. Drift for every scenario. Score ALL providers in each window (the production cohort).
    ref_scores = champion.predict_proba(ref[cols])[:, 1]
    long_rows, summaries, cur_frames, score_panels = [], {}, {}, {}
    jaccard_baseline = None
    for scen in SCENARIOS:
        cur = window_features(profiles, CUR_WINDOW, scen, seed=2)
        cur_frames[scen] = cur
        rep = feature_drift(ref, cur, cols)
        cur_scores = champion.predict_proba(cur[cols])[:, 1]
        pred = prediction_drift(ref["Provider"], ref_scores, cur["Provider"], cur_scores, k=20,
                                jaccard_baseline=jaccard_baseline)
        if scen == "no_drift":  # calibration run: natural top-20 churn between windows
            jaccard_baseline = pred["top20_jaccard"]
        summ = summarize(rep, pred, top_features=important)
        summ.update({"scenario": scen, "description": SCENARIOS[scen].notes, "prediction_drift": pred})
        summaries[scen] = summ
        long_rows.append(rep.assign(scenario=scen, run_id=run_id, run_at_utc=run_at,
                                    model_version=v1, reference_window="|".join(REF_WINDOW),
                                    current_window="|".join(CUR_WINDOW)))
        if scen in ("no_drift", "billing_inflation", "volume_surge", "upcoding"):
            score_panels[scen] = (cur_scores, pred)
        print(f"[drift] {scen:18s} status={summ['overall_status']:5s} alerts={summ['n_alert']:2d} "
              f"warns={summ['n_warn']:2d} scorePSI={pred['score_psi']:.3f} top20J={pred['top20_jaccard']:.2f} "
              f"retrain={summ['retrain_recommended']}")
    long = pd.concat(long_rows, ignore_index=True)
    long.to_csv(out / "drift_metrics.csv", index=False)
    (out / "drift_summary.json").write_text(json.dumps(summaries, indent=2, default=float))

    # 4. Automated update on the drifted window (labels for the new window arrive with delay;
    #    here they are available for the demo). Same provider split, so no leakage.
    cur_l = labeled(cur_frames[RETRAIN_SCENARIO], split)
    C = parts(cur_l, cols)
    champ_now = quality_metrics(C["validation"][1], champion.predict_proba(C["validation"][0])[:, 1], C["validation"][2])
    c_name, candidate, c_val = train_and_select(C["train"][0], C["train"][1], *C["validation"])
    decision = quality_gate(c_val[c_name], champ_now, GateConfig(), cols, cols)
    print(f"[gate] good candidate: promote={decision.promote} {decision.reasons}")
    v2 = reg.register(candidate, {
        "algorithm": c_name, "features": cols, "training_window": CUR_WINDOW, "trigger": f"drift:{RETRAIN_SCENARIO}",
        "training_data_sha256": data_fingerprint(cur_l[cols]), "split_seed": SEED,
        "validation_metrics": c_val[c_name], "gate": decision.reasons, "data": "synthetic"})
    if decision.promote:
        reg.set_champion(v2, f"retrained after {RETRAIN_SCENARIO} drift; gate passed")

    # Broken candidate: labels shuffled (simulates a bad label join). The gate must reject it.
    rng = np.random.default_rng(0)
    b_name, broken, b_val = train_and_select(C["train"][0], rng.permutation(C["train"][1]), *C["validation"])
    champ_v = reg.load()[0]
    champ_now2 = quality_metrics(C["validation"][1], champ_v.predict_proba(C["validation"][0])[:, 1], C["validation"][2])
    bad_decision = quality_gate(b_val[b_name], champ_now2, GateConfig(), cols, cols)
    v3 = reg.register(broken, {"algorithm": b_name, "features": cols, "trigger": "shuffled-label test",
                               "validation_metrics": b_val[b_name], "gate": bad_decision.reasons, "data": "synthetic"})
    print(f"[gate] broken candidate: promote={bad_decision.promote} {bad_decision.reasons}")
    assert not bad_decision.promote, "quality gate failed to reject a shuffled-label model"

    # 5. Rollback demo (for example after an online incident), then restore.
    rolled = reg.rollback("demo: incident on v2, restore v1") if reg.state["aliases"].get("previous_champion") else None
    if rolled:
        reg.set_champion(v2, "demo: incident resolved, restore v2")
    retrain = {"run_id": run_id, "scenario": RETRAIN_SCENARIO,
               "champion_v1_on_new_validation": champ_now,
               "candidate": {"version": v2, "algorithm": c_name, "validation": c_val[c_name]},
               "good_candidate_decision": {"promote": decision.promote, "reasons": decision.reasons},
               "broken_candidate": {"version": v3, "validation": b_val[b_name]},
               "broken_candidate_decision": {"promote": bad_decision.promote, "reasons": bad_decision.reasons},
               "registry_events": reg.state["events"], "final_aliases": reg.state["aliases"]}
    (out / "retrain_gate_log.json").write_text(json.dumps(retrain, indent=2, default=float))

    # 5b. Reviewer-sticky A/B replay: control = v1, treatment = v2, on held-out TEST providers
    #     of the drifted window (neither model trained on them). Simulated reviewers, labelled as such.
    models_ab = {"control": reg.load(v1)[0], "treatment": reg.load(v2)[0]}
    Xt, yt, idt = C["test"]
    rng_ab = np.random.default_rng(11)
    exposures = []
    for r in range(60):
        reviewer = f"reviewer_{r:03d}"
        arm = assign(reviewer)
        for session in range(8):
            idx = rng_ab.choice(len(Xt), size=300, replace=False)
            sc = models_ab[arm].predict_proba(Xt.iloc[idx])[:, 1]
            top = idx[np.argsort(-sc, kind="stable")[:10]]
            caught = (yt[top] == 1) & (rng_ab.random(10) < 0.9)  # reviewer confirms 90% of true leads
            exposures.append({"reviewer_id": reviewer, "arm": arm, "session": session,
                              "model_version": v1 if arm == "control" else v2,
                              "providers_shown": ",".join(idt.iloc[top]), "confirmed_leads": int(caught.sum()),
                              "lead_rate": float(caught.mean())})
    exp_df = pd.DataFrame(exposures)
    exp_df.to_csv(out / "ab_exposure_log.csv", index=False)
    per_rev = exp_df.groupby(["reviewer_id", "arm"])["lead_rate"].mean().reset_index()
    ab = permutation_test(per_rev.loc[per_rev.arm == "control", "lead_rate"],
                          per_rev.loc[per_rev.arm == "treatment", "lead_rate"])
    sticky = bool((exp_df.groupby("reviewer_id")["arm"].nunique() == 1).all())
    ab.update({"unit": "reviewer", "metric": "confirmed leads per 10 reviewed (simulated reviewers)",
               "control_version": v1, "treatment_version": v2, "assignment_sticky": sticky,
               "sessions": int(len(exp_df))})
    (out / "ab_results.json").write_text(json.dumps(ab, indent=2))
    print(f"[ab] control={ab['control_mean']:.3f} treatment={ab['treatment_mean']:.3f} "
          f"diff={ab['difference']:+.3f} p={ab['p_value']:.4f} sticky={sticky}")

    # 6. Plots
    if not args.no_plots:
        import matplotlib
        matplotlib.use("Agg")
        plot_psi_heatmap(long, out / "m3_psi_heatmap.png")
        plot_scores(ref_scores, score_panels, out / "m3_score_drift.png")
        pdp_feats, seen = [], set()
        for f in important:  # skip near-duplicates (log_x and x carry the same information)
            base = f.replace("log_", "").replace("reimb_sum", "reimb").replace("n_claims", "claims")
            if base not in seen:
                pdp_feats.append(f)
                seen.add(base)
            if len(pdp_feats) == 3:
                break
        best_scen = {f: max(summaries, key=lambda s: long[(long.scenario == s) & (long.feature == f)]["psi"].iloc[0])
                     for f in pdp_feats}
        plot_pdp(champion, P["validation"][0], {f: (best_scen[f], cur_frames[best_scen[f]]) for f in pdp_feats},
                 pdp_feats, out / "m3_pdp_drift.png")

    # 7. Export champion + a scoring cohort for the Docker scorer
    model, meta = reg.load()
    scorer = art / "scorer"
    scorer.mkdir(exist_ok=True)
    import joblib
    joblib.dump(model, scorer / "model.joblib")
    (scorer / "metadata.json").write_text(json.dumps({
        "model_name": "fwa_provider_ranker", "model_version": meta["version"], "algorithm": meta["algorithm"],
        "features": cols, "training_data_sha256": meta.get("training_data_sha256"), "git_sha": git_sha(),
        "dataset_snapshot_id": f"synthetic:{CUR_WINDOW[0]}..{CUR_WINDOW[1]}:{RETRAIN_SCENARIO}",
        "exported_at_utc": run_at}, indent=2))
    cur_frames[RETRAIN_SCENARIO].to_csv(scorer / "cohort.csv", index=False)
    print(f"[export] champion v{meta['version']} -> {scorer}")

    if args.fail_on_alert and summaries["no_drift"]["overall_status"] == "alert":
        print("[check] FALSE ALARM: no_drift scenario raised an alert")
        sys.exit(1)
    detected = [s for s in SCENARIOS if s not in ("no_drift", "subtle_billing")
                and summaries[s]["overall_status"] == "ok"]
    if args.fail_on_alert and detected:
        print(f"[check] MISSED DRIFT in {detected}")
        sys.exit(1)
    print("[done]")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.seterr(all="ignore")
    main()
