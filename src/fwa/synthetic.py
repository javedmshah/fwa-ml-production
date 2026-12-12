"""Synthetic data for CI, demos and drift tests (M3).

Two levels:

1. ``make_raw_tables`` builds fake raw tables with the SAME column names as the Kaggle
   files (labels, inpatient, outpatient, beneficiary). They go through the real
   ``fwa.features.build_provider_features`` code, so CI tests the real feature logic
   without any real data.
2. ``inject_drift`` changes an existing Gold feature table (for example the real Gold
   table in Databricks) in a controlled way, so we can check that the drift monitor fires.

Nothing here is real patient or provider data. Every value is random.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import CHRONIC_COLS, DIAG_COLS, PROC_COLS

DIAG_POOL = [f"D{i:04d}" for i in range(400)]
UPCODE_POOL = [f"U{i:04d}" for i in range(40)]  # "new" codes that only appear under drift
PROC_POOL = [f"P{i:04d}" for i in range(150)]
DRG_POOL = [f"{i:03d}" for i in range(200)]


@dataclass
class DriftSpec:
    """How the CURRENT window differs from the reference window.

    All multipliers apply to a random share (``affected_frac``) of providers only,
    which is how real billing drift usually looks (some providers change, most do not).
    """
    name: str = "none"
    affected_frac: float = 0.0
    reimb_multiplier: float = 1.0      # billing inflation per claim
    claims_multiplier: float = 1.0     # more claims per provider (volume surge)
    inpatient_shift: float = 0.0       # added to the provider's inpatient share
    upcoding_rate: float = 0.0         # share of claims that get extra, new diagnosis codes
    patient_age_shift: float = 0.0     # years added to every patient's age (population change)
    seed_offset: int = 0
    notes: str = ""


SCENARIOS: dict[str, DriftSpec] = {
    "no_drift": DriftSpec(name="no_drift", notes="Same process as reference, new random claims"),
    "billing_inflation": DriftSpec(name="billing_inflation", affected_frac=0.50, reimb_multiplier=2.5,
                                   notes="50% of providers bill 2.5 times as much per claim"),
    "subtle_billing": DriftSpec(name="subtle_billing", affected_frac=0.20, reimb_multiplier=1.3,
                                notes="20% of providers bill 30% more: hard to see in population PSI"),
    "volume_surge": DriftSpec(name="volume_surge", affected_frac=0.60, claims_multiplier=3.0,
                              notes="60% of providers file 3 times as many claims"),
    "upcoding": DriftSpec(name="upcoding", affected_frac=0.50, upcoding_rate=0.7, inpatient_shift=0.20,
                          notes="50% of providers add diagnosis codes and shift to inpatient care"),
    "population_shift": DriftSpec(name="population_shift", affected_frac=1.0, patient_age_shift=6.0,
                                  notes="Older patient population for every provider"),
}


@dataclass
class ProviderProfiles:
    table: pd.DataFrame          # one row per provider with latent behaviour parameters
    beneficiary: pd.DataFrame
    labels: pd.DataFrame
    seed: int = 0
    meta: dict = field(default_factory=dict)


def make_profiles(n_providers: int = 1200, n_beneficiaries: int = 9000, fraud_rate: float = 0.094,
                  seed: int = 42) -> ProviderProfiles:
    """Fixed provider population and beneficiary file. Shared by every time window."""
    rng = np.random.default_rng(seed)
    ids = [f"PRV{50000 + i}" for i in range(n_providers)]
    fraud = rng.random(n_providers) < fraud_rate

    # Fraud providers are larger, bill more and see patients more often. The overlap is
    # large on purpose so the model is good but not perfect (like the real data).
    base_claims = rng.lognormal(mean=3.0, sigma=0.9, size=n_providers)
    profiles = pd.DataFrame({
        "Provider": ids,
        "fraud": fraud.astype(int),
        "claims_rate": base_claims * np.where(fraud, 4.0, 1.0),
        "inpatient_share": np.clip(rng.beta(1.2, 12, n_providers) + np.where(fraud, 0.20, 0.0), 0, 0.9),
        "reimb_scale": rng.lognormal(0.0, 0.25, n_providers) * np.where(fraud, 1.6, 1.0),
        "repeat_patient": np.clip(rng.beta(2, 8, n_providers) + np.where(fraud, 0.25, 0.0), 0, 0.9),
        "n_attending": rng.integers(1, 12, n_providers),
        "diag_intensity": rng.uniform(2, 6, n_providers) + np.where(fraud, 1.0, 0.0),
    })

    bene_ids = [f"BENE{100000 + i}" for i in range(n_beneficiaries)]
    dob = pd.to_datetime("1918-01-01") + pd.to_timedelta(rng.integers(0, 365 * 30, n_beneficiaries), unit="D")
    bene = pd.DataFrame({
        "BeneID": bene_ids,
        "DOB": dob.strftime("%Y-%m-%d"),
        "DOD": np.where(rng.random(n_beneficiaries) < 0.01, "2009-11-01", None),
        "Gender": rng.integers(1, 3, n_beneficiaries),
        "RenalDiseaseIndicator": np.where(rng.random(n_beneficiaries) < 0.15, "Y", "0"),
    })
    for col in CHRONIC_COLS:
        bene[col] = np.where(rng.random(n_beneficiaries) < 0.35, 1, 2)

    labels = pd.DataFrame({"Provider": ids, "PotentialFraud": np.where(fraud, "Yes", "No")})
    return ProviderProfiles(profiles, bene, labels, seed, {"n_providers": n_providers, "fraud_rate": fraud_rate})


def make_raw_tables(profiles: ProviderProfiles, start: str = "2009-01-01", end: str = "2009-06-30",
                    drift: DriftSpec | None = None, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Claims for one time window, in the Kaggle raw layout (same keys as ``features.load_raw``)."""
    drift = drift or SCENARIOS["no_drift"]
    rng = np.random.default_rng(seed + 1000 * profiles.seed + drift.seed_offset)
    p = profiles.table.copy()
    n = len(p)
    days = (pd.Timestamp(end) - pd.Timestamp(start)).days + 1

    # Which providers are affected by drift (fixed per scenario so results are reproducible).
    affected = np.random.default_rng(profiles.seed + 7).random(n) < drift.affected_frac
    p["claims_rate"] *= np.where(affected, drift.claims_multiplier, 1.0)
    p["reimb_scale"] *= np.where(affected, drift.reimb_multiplier, 1.0)
    p["inpatient_share"] = np.clip(p["inpatient_share"] + np.where(affected, drift.inpatient_shift, 0), 0, 0.95)

    # Claim volume is proportional to the window length (a 6-month window gets ~half a year).
    n_claims = np.maximum(1, rng.poisson(p["claims_rate"].to_numpy() * days / 182.5))
    prov_idx = np.repeat(np.arange(n), n_claims)
    m = len(prov_idx)

    bene_ids = profiles.beneficiary["BeneID"].to_numpy()
    # Repeat patients: with prob repeat_patient reuse one of a provider's 5 "regular" patients.
    regular = rng.integers(0, len(bene_ids), size=(n, 5))
    use_regular = rng.random(m) < p["repeat_patient"].to_numpy()[prov_idx]
    bene_pick = np.where(use_regular, regular[prov_idx, rng.integers(0, 5, m)], rng.integers(0, len(bene_ids), m))

    is_ip = rng.random(m) < p["inpatient_share"].to_numpy()[prov_idx]
    start_dt = pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, days, m), unit="D")
    dur = np.where(is_ip, rng.integers(1, 12, m), rng.integers(0, 3, m))
    end_dt = start_dt + pd.to_timedelta(dur, unit="D")

    base_amt = np.where(is_ip, rng.lognormal(8.9, 0.6, m), rng.lognormal(5.3, 0.9, m))
    amt = np.round(base_amt * p["reimb_scale"].to_numpy()[prov_idx], -1)
    deductible = np.where(is_ip, 1068.0, np.where(rng.random(m) < 0.3, 0, rng.integers(0, 200, m)))

    phys_n = p["n_attending"].to_numpy()[prov_idx]
    attending = np.array([f"PHY{100000 + pi * 20 + k}" for pi, k in zip(prov_idx, rng.integers(0, 1000, m) % phys_n)])
    operating = np.where(rng.random(m) < np.where(is_ip, 0.6, 0.15), attending, None)
    other = np.where(rng.random(m) < 0.3, attending, None)

    claims = pd.DataFrame({
        "BeneID": bene_ids[bene_pick],
        "ClaimID": [f"CLM{seed}{i:07d}" for i in range(m)],
        "ClaimStartDt": start_dt.strftime("%Y-%m-%d"),
        "ClaimEndDt": end_dt.strftime("%Y-%m-%d"),
        "Provider": p["Provider"].to_numpy()[prov_idx],
        "InscClaimAmtReimbursed": amt,
        "AttendingPhysician": attending,
        "OperatingPhysician": operating,
        "OtherPhysician": other,
        "DeductibleAmtPaid": deductible,
    })

    # Diagnosis codes: count depends on provider intensity; upcoding adds new codes.
    n_diag = np.clip(rng.poisson(p["diag_intensity"].to_numpy()[prov_idx]), 1, 10)
    upcode = affected[prov_idx] & (rng.random(m) < drift.upcoding_rate)
    n_diag = np.where(upcode, np.minimum(10, n_diag + 3), n_diag)
    for i, col in enumerate(DIAG_COLS):
        codes = rng.choice(DIAG_POOL, m)
        codes = np.where(upcode & (i >= 6), rng.choice(UPCODE_POOL, m), codes)
        claims[col] = np.where(n_diag > i, codes, None)
    n_proc = np.where(is_ip, rng.integers(0, 4, m), 0)
    for i, col in enumerate(PROC_COLS):
        claims[col] = np.where(n_proc > i, rng.choice(PROC_POOL, m), None)

    ip = claims[is_ip].copy()
    ip["AdmissionDt"] = ip["ClaimStartDt"]
    ip["DischargeDt"] = ip["ClaimEndDt"]
    ip["DiagnosisGroupCode"] = rng.choice(DRG_POOL, len(ip))
    op = claims[~is_ip].copy()

    bene = profiles.beneficiary.copy()
    if drift.patient_age_shift:
        bene["DOB"] = (pd.to_datetime(bene["DOB"]) - pd.to_timedelta(int(drift.patient_age_shift * 365.25), unit="D")
                       ).dt.strftime("%Y-%m-%d")

    # Providers with zero claims in a window simply do not appear, like real data.
    return {"labels": profiles.labels.copy(), "inpatient": ip.reset_index(drop=True),
            "outpatient": op.reset_index(drop=True), "beneficiary": bene}


# ---------------------------------------------------------------------------
# Gold-level drift injection (works on the real Databricks Gold table too)
# ---------------------------------------------------------------------------

GOLD_INJECTIONS = {
    "billing_inflation": "Multiply reimbursement columns by 2.5 for 50% of providers",
    "volume_surge": "Multiply claim-count columns by 3.0 for 60% of providers",
    "population_shift": "Add 6 years to patient age columns for every provider",
    "missing_values": "Set 20% of reimbursement columns to null (pipeline bug, data quality)",
    "upcoding": "For 50% of providers: 1.5x diagnosis codes per claim, +0.20 inpatient share, "
                "1.5x reimbursement per claim",
}


def match_columns(columns, patterns) -> list[str]:
    """Columns whose lower-case name contains any of the patterns."""
    return [c for c in columns if any(pt in c.lower() for pt in patterns)]


def inject_drift(gold: pd.DataFrame, scenario: str, seed: int = 7,
                 id_col: str = "Provider") -> tuple[pd.DataFrame, dict]:
    """Return a drifted copy of a Gold feature table plus a record of what was changed.

    Column groups are matched by name, so this works for both the local feature names
    (``reimb_sum``) and the Databricks Gold names (``total_reimbursed``).
    """
    if scenario not in GOLD_INJECTIONS:
        raise ValueError(f"Unknown scenario {scenario}; choose from {sorted(GOLD_INJECTIONS)}")
    rng = np.random.default_rng(seed)
    out = gold.copy()
    numeric = [c for c in out.columns if c != id_col and pd.api.types.is_numeric_dtype(out[c])]
    # Money amounts only: shares (zero_reimbursed_share) and peer z-scores are not amounts, so scaling them is wrong.
    reimb = [c for c in match_columns(numeric, ["reimb", "amt", "amount", "deductible"])
             if not c.startswith(("log_", "peer_")) and "share" not in c.lower()]
    counts = [c for c in match_columns(numeric, ["n_claims", "claim_count", "num_claims", "n_inpatient", "n_outpatient",
                                                 "total_claims", "inpatient_claims", "outpatient_claims"])
              if not c.startswith("log_")]
    ages = match_columns(numeric, ["age"])

    changed: list[str] = []
    if scenario == "billing_inflation":
        mask = rng.random(len(out)) < 0.50
        for c in reimb:
            out.loc[mask, c] = out.loc[mask, c] * 2.5
        changed = reimb
    elif scenario == "volume_surge":
        mask = rng.random(len(out)) < 0.60
        for c in counts:
            out.loc[mask, c] = np.round(out.loc[mask, c] * 3.0)
        changed = counts
    elif scenario == "population_shift":
        mask = np.ones(len(out), dtype=bool)
        for c in ages:
            out[c] = out[c] + 6.0
        changed = ages
    elif scenario == "missing_values":
        mask = rng.random(len(out)) < 0.20
        for c in reimb:
            out[c] = out[c].astype(float)
            out.loc[mask, c] = np.nan
        changed = reimb
    elif scenario == "upcoding":
        # Same idea as the synthetic "upcoding" scenario: more codes per claim and a shift to
        # inpatient care, which also raises the amount paid per claim. Peer z-scores are left as is.
        mask = rng.random(len(out)) < 0.50
        own = [c for c in numeric if not c.startswith(("log_", "peer_"))]
        diag = [c for c in match_columns(own, ["diag"]) if "per_claim" in c.lower()]
        inpatient = [c for c in own if c.lower() == "inpatient_share"]
        per_claim_pay = [c for c in match_columns(own, ["reimb"]) if "per_claim" in c.lower()]
        for c in diag + per_claim_pay:
            out[c] = out[c].astype(float)
            out.loc[mask, c] = out.loc[mask, c] * 1.5
        for c in inpatient:
            out[c] = out[c].astype(float)
            out.loc[mask, c] = (out.loc[mask, c] + 0.20).clip(upper=1.0)
        changed = diag + inpatient + per_claim_pay

    # Keep log columns consistent with their source columns.
    for c in list(out.columns):
        if c.startswith("log_") and c[4:] in out.columns and c[4:] in changed:
            out[c] = np.log1p(out[c[4:]].clip(lower=0))
            changed.append(c)

    record = {"scenario": scenario, "description": GOLD_INJECTIONS[scenario], "seed": seed,
              "providers_affected": int(mask.sum()), "columns_changed": changed}
    return out, record
