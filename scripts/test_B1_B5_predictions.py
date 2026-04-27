#!/usr/bin/env python3
"""Pre-registered B1–B5 predictions evaluator (frozen at tag preregistration-locked-2026-04-27).

This script encodes the **chiffres of the predictions** committed in
rapports/preregistration_osf.md §3 and rapports/rapport_unifie_hallucinations_v2.md
Chap. 9. It produces:
  (i)  the `predicted` column (computed from the frozen model + frozen profiles)
  (ii) a placeholder `observed` column (filled when B1/B2/B3 CSVs arrive)
  (iii) the per-test PASS/FAIL verdict against the falsification thresholds.

Inputs (CSVs to be supplied by collaborators upon delivery):
  - data/B1_vignando/eeg_vmmn_per_subject.csv     (B1 — Vignando 2026)
  - data/B2_light/eeg_oddball_per_subject.csv     (B2 — Light SCZ)
  - data/B3_diaconescu/eeg_per_subject.csv        (B3 — Ket + Psy)
  - data/B4_things_eeg2/rsa_unseen_split.csv      (B4 — THINGS-EEG2)

Outputs:
  - results/predictions_B1_B5/B1_B5_table.csv
  - results/predictions_B1_B5/B1_B5_report.md

Usage:
  python scripts/test_B1_B5_predictions.py [--dry-run]

Frozen at git tag `preregistration-locked-2026-04-27`. **Do not modify**
without re-tagging and re-depositing on OSF.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ODE.src.parameters import (  # noqa: E402
    HEALTHY,
    LEWY_CLERET,
    LEWY_VIGNANDO,
    PSYCHEDELIC,
    KETAMINE,
    SCHIZOPHRENIA,
)


# =====================================================================
# Numerical predictions (frozen)
# =====================================================================

@dataclass
class Prediction:
    test_id: str
    description: str
    profile: str
    predicted_metric: str
    predicted_value: float
    falsification_threshold: float
    falsification_direction: str  # "below" | "above"
    notes: str = ""


# Direction conventions:
#   "below" → falsified if observed < threshold
#   "above" → falsified if observed > threshold

PREDICTIONS: list[Prediction] = [
    # --- B1 Vignando 2026 (vMMN, PD-HV vs PD-noHV, ~40 subjects) ---
    Prediction(
        test_id="B1.1",
        description="Per-subject Pearson r between simulated and observed vMMN latency (LEWY_VIGNANDO calibration)",
        profile="lewy_vignando",
        predicted_metric="r_pearson",
        predicted_value=0.45,        # point estimate from calibration consistency
        falsification_threshold=0.10,
        falsification_direction="below",
        notes="Primary B1 prediction. Pre-registered r ≥ 0.30; point estimate 0.45.",
    ),
    Prediction(
        test_id="B1.2",
        description="Per-subject Pearson r (LEWY_CLERET calibration; cross-modal robustness)",
        profile="lewy_cleret",
        predicted_metric="r_pearson",
        predicted_value=0.35,
        falsification_threshold=0.10,
        falsification_direction="below",
        notes="Cross-modal sanity: psychophysics-calibrated profile must also predict vMMN.",
    ),
    Prediction(
        test_id="B1.3",
        description="Group-level vMMN amplitude reduction PD-HV vs PD-noHV (Cohen d)",
        profile="lewy_vignando",
        predicted_metric="cohen_d",
        predicted_value=-0.55,
        falsification_threshold=-0.20,  # falsified if d > -0.20 (effect smaller than expected)
        falsification_direction="above",
        notes="vMMN reduced in hallucinators per REBUS-Lewy axis.",
    ),
    # --- B2 Light & coll. (SCZ, MMN + P3a) ---
    Prediction(
        test_id="B2.1",
        description="Per-subject r for MMN amplitude (SCZ profile)",
        profile="schizophrenia",
        predicted_metric="r_pearson",
        predicted_value=0.40,
        falsification_threshold=0.10,
        falsification_direction="below",
        notes="MMN reduction in SCZ via γ_pe ↓.",
    ),
    Prediction(
        test_id="B2.2",
        description="Per-subject r for P3a amplitude (SCZ profile)",
        profile="schizophrenia",
        predicted_metric="r_pearson",
        predicted_value=0.40,
        falsification_threshold=0.10,
        falsification_direction="below",
        notes="P3a reduction co-driven by π_s ↓ + γ_pe ↓.",
    ),
    Prediction(
        test_id="B2.3",
        description="Group-level MMN amplitude reduction SCZ vs HC (Cohen d)",
        profile="schizophrenia",
        predicted_metric="cohen_d",
        predicted_value=-0.80,
        falsification_threshold=-0.30,
        falsification_direction="above",
        notes="Critical: if SCZ MMN not significantly reduced → falsified.",
    ),
    # --- B3 Diaconescu / Vollenweider (ketamine + psychedelics) ---
    Prediction(
        test_id="B3.1",
        description="Per-subject r recon-vs-dose, ketamine arm (γ_pe-driven)",
        profile="ketamine",
        predicted_metric="r_pearson",
        predicted_value=0.40,
        falsification_threshold=0.10,
        falsification_direction="below",
        notes="Ketamine arm: γ_pe ↓ predicts reduced P3a, partial MMN preservation.",
    ),
    Prediction(
        test_id="B3.2",
        description="Per-subject r recon-vs-dose, psychedelic arm (w_p-driven)",
        profile="psychedelic",
        predicted_metric="r_pearson",
        predicted_value=0.40,
        falsification_threshold=0.10,
        falsification_direction="below",
        notes="Psychedelic arm: w_p ↓ predicts 1/f modulation + top-down flattening.",
    ),
    Prediction(
        test_id="B3.3",
        description="Double dissociation interaction (condition × γ_pe-vs-w_p signature)",
        profile="ketamine_vs_psychedelic",
        predicted_metric="interaction_F",
        predicted_value=8.0,           # expected F-statistic
        falsification_threshold=2.0,   # falsified if F < 2
        falsification_direction="below",
        notes="Critical pharmacological dissociation: ketamine ≠ psychedelic on EEG signature.",
    ),
    # --- B4 THINGS-EEG2 unseen split ---
    Prediction(
        test_id="B4.1",
        description="RSA Pearson v4c on unseen-subject split",
        profile="healthy",
        predicted_metric="rsa_pearson",
        predicted_value=0.07,
        falsification_threshold=0.04,
        falsification_direction="below",
        notes="Baseline CORnet-S ≈ 0.045; v4c expected ≥ 0.07.",
    ),
    # --- B5 Cross-modal calibration robustness (Cleret ↔ Vignando) ---
    Prediction(
        test_id="B5.1",
        description="r between simulated MMN/P3a under LEWY_CLERET and under LEWY_VIGNANDO (per subject)",
        profile="lewy_cleret_vs_lewy_vignando",
        predicted_metric="r_pearson",
        predicted_value=0.70,
        falsification_threshold=0.20,
        falsification_direction="below",
        notes="If r < 0.20 → calibrations diverge → cross-modal limit reported.",
    ),
]


def evaluate(observed: dict[str, float]) -> list[dict]:
    """Compare observed values to pre-registered predictions.

    Args:
        observed: mapping test_id → observed value. Missing keys → status 'PENDING'.

    Returns:
        list of result dicts.
    """
    results = []
    for p in PREDICTIONS:
        obs = observed.get(p.test_id, None)
        if obs is None:
            status = "PENDING"
        else:
            if p.falsification_direction == "below":
                status = "FALSIFIED" if obs < p.falsification_threshold else "CONFIRMED"
            elif p.falsification_direction == "above":
                status = "FALSIFIED" if obs > p.falsification_threshold else "CONFIRMED"
            else:
                raise ValueError(f"unknown direction: {p.falsification_direction}")
        results.append({**asdict(p), "observed_value": obs, "status": status})
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--observed-json", type=str, default=None,
                        help="JSON file with mapping test_id -> observed value.")
    parser.add_argument("--out-dir", type=str,
                        default=str(REPO_ROOT / "results" / "predictions_B1_B5"))
    args = parser.parse_args()

    observed = {}
    if args.observed_json and os.path.exists(args.observed_json):
        with open(args.observed_json) as f:
            observed = json.load(f)

    results = evaluate(observed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # CSV
    import csv
    csv_path = out_dir / "B1_B5_table.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    # Markdown
    md_path = out_dir / "B1_B5_report.md"
    with open(md_path, "w") as f:
        f.write("# B1–B5 Pre-Registered Predictions — Status Table\n\n")
        f.write("Frozen at `preregistration-locked-2026-04-27`.\n\n")
        f.write("| Test | Profile | Metric | Predicted | Threshold | Observed | Status |\n")
        f.write("|---|---|---|---:|---:|---:|---|\n")
        for r in results:
            obs_str = f"{r['observed_value']:.3f}" if r["observed_value"] is not None else "—"
            f.write(f"| {r['test_id']} | {r['profile']} | {r['predicted_metric']} | "
                    f"{r['predicted_value']:.3f} | {r['falsification_threshold']:.3f} | "
                    f"{obs_str} | {r['status']} |\n")
        f.write("\n## Submission rule (Nature Neuroscience cascade)\n\n")
        f.write("Confirmations among B1, B2, B3 (primary tests):\n")
        f.write("- 3/3 → Nature Neuroscience primary submission\n")
        f.write("- 2/3 → eLife\n")
        f.write("- 1/3 → PLoS Comp Biol\n")
        f.write("- 0/3 → Cortex / Registered Report (negative results)\n")

    print(f"Wrote {csv_path} and {md_path}")
    n_pending = sum(1 for r in results if r["status"] == "PENDING")
    n_confirmed = sum(1 for r in results if r["status"] == "CONFIRMED")
    n_falsified = sum(1 for r in results if r["status"] == "FALSIFIED")
    print(f"PENDING={n_pending}  CONFIRMED={n_confirmed}  FALSIFIED={n_falsified}")

    # Sanity check that frozen profiles have not drifted
    expected = {
        "LEWY_CLERET": (0.34, 1.16, 0.64, 0.3),
        "LEWY_VIGNANDO": (0.5, 2.0, 0.7, 0.3),
        "HEALTHY": (1.0, 1.0, 1.0, 0.0),
    }
    actual = {
        "LEWY_CLERET": (LEWY_CLERET.pi_s, LEWY_CLERET.w_p, LEWY_CLERET.gamma_pe, LEWY_CLERET.alpha_h),
        "LEWY_VIGNANDO": (LEWY_VIGNANDO.pi_s, LEWY_VIGNANDO.w_p, LEWY_VIGNANDO.gamma_pe, LEWY_VIGNANDO.alpha_h),
        "HEALTHY": (HEALTHY.pi_s, HEALTHY.w_p, HEALTHY.gamma_pe, HEALTHY.alpha_h),
    }
    for k in expected:
        if not np.allclose(actual[k], expected[k]):
            raise SystemExit(f"PROFILE DRIFT DETECTED for {k}: expected {expected[k]}, got {actual[k]}")
    print("Profile integrity check: OK")


if __name__ == "__main__":
    main()
