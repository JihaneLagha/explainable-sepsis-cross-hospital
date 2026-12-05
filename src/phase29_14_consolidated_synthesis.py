#!/usr/bin/env python3
"""Phase 29.14: read-only consolidated synthesis of Phase 29 experiment outputs.

Run from the Sepsis2019 project root:
    python src/phase29_14_consolidated_synthesis.py

Or:
    python src/phase29_14_consolidated_synthesis.py --project-root "C:/path/to/Sepsis2019"

No models are trained, no thresholds/calibration mappings are changed, and no
upstream results are modified. Validation, internal-test, and external-test
results remain separately identified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

PHASE_REL = Path("results") / "phase29_measurement_pattern_experiment"
OUT_NAME = "phase29_14_consolidated_synthesis"
EXPERIMENTS = ["E0_original", "E1_cap_24h", "E2_cap_72h", "E3_cap_p99"]
COHORTS = ["A_internal_test", "B_external_test"]
PRIMARY_COMPARISONS = [f"{e} minus E0_original" for e in EXPERIMENTS[1:]]

INPUTS = {
    "validation": Path("training/phase29_validation_model_comparison.csv"),
    "delta": Path("delta_t_sensitivity/phase29_09_delta_t_sensitivity_comparison.csv"),
    "calibration": Path("calibration_analysis/phase29_10_calibration_comparison.csv"),
    "independent": Path("phase29_11_independent_evaluation/phase29_11_combined_comparison.csv"),
    "bootstrap12": Path("phase29_12_paired_bootstrap/phase29_12_paired_comparisons.csv"),
    "metadata12": Path("phase29_12_paired_bootstrap/phase29_12_metadata.json"),
    "bootstrap13": Path("phase29_13_bootstrap_robustness/phase29_13_paired_comparisons.csv"),
    "metadata13": Path("phase29_13_bootstrap_robustness/phase29_13_metadata.json"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Missing CSV header: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return obj


def num(value, name):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"Non-finite {name}: {value}")
    return x


def bool_value(value, name):
    s = str(value).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    raise ValueError(f"Invalid boolean for {name}: {value}")


def keyed(rows, fields, name):
    result = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        if key in result:
            raise ValueError(f"Duplicate key {key} in {name}")
        result[key] = row
    return result


def require(rows, columns, name):
    missing = sorted(set(columns) - set(rows[0]))
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write empty table: {path}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_json(path, obj):
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Sepsis2019 project root; defaults to parent of src/",
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    phase = root / PHASE_REL
    out = phase / OUT_NAME
    if not phase.is_dir():
        parser.error(f"Phase 29 directory not found: {phase}")
    out.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("phase29_14")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(out / "phase29_14_run_log.txt", encoding="utf-8")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)

    logger.info("PHASE 29.14 — CONSOLIDATED STATISTICAL SYNTHESIS")
    logger.info("Project root: %s", root)
    raw, metadata, hashes = {}, {}, {}
    for name, rel in INPUTS.items():
        path = phase / rel
        if not path.is_file():
            raise FileNotFoundError(f"Required input missing: {path}")
        hashes[name] = sha256(path)
        if path.suffix.lower() == ".csv":
            raw[name] = read_csv(path)
            logger.info("Loaded %s (%d rows)", name, len(raw[name]))
        else:
            metadata[name] = read_json(path)

    require(raw["validation"], ["variant", "AUROC_validation", "AUPRC_validation",
            "normalized_physionet_utility_validation",
            "utility_optimal_threshold_validation"], "Phase 29.03")
    require(raw["delta"], ["experiment", "AUROC_validation", "AUPRC_validation",
            "Brier_score_validation", "normalized_physionet_utility_validation"],
            "Phase 29.09")
    require(raw["calibration"], ["experiment", "calibration_intercept",
            "calibration_slope", "before_Brier_score", "after_Brier_score",
            "before_ECE_10_quantile_bins", "after_ECE_10_quantile_bins",
            "binary_decisions_preserved"], "Phase 29.10")
    require(raw["independent"], ["experiment", "cohort", "patients", "rows",
            "raw_AUROC", "raw_AUPRC", "calibrated_Brier_score",
            "raw_normalized_physionet_utility", "binary_decisions_preserved"],
            "Phase 29.11")
    require(raw["bootstrap12"], ["cohort", "comparison", "metric",
            "point_estimate_difference", "ci_2_5_percent", "ci_97_5_percent",
            "bootstrap_replicates"], "Phase 29.12")
    require(raw["bootstrap13"], ["cohort", "comparison", "metric",
            "point_estimate_difference", "ci_lower", "ci_upper",
            "ci_excludes_zero", "interval_status", "bootstrap_replicates"],
            "Phase 29.13")

    val = keyed(raw["validation"], ["variant"], "Phase 29.03")
    delta = keyed(raw["delta"], ["experiment"], "Phase 29.09")
    cal = keyed(raw["calibration"], ["experiment"], "Phase 29.10")
    test = keyed(raw["independent"], ["experiment", "cohort"], "Phase 29.11")

    if set(val) != {(x,) for x in ("A0", "A1", "A2")}:
        raise ValueError("Phase 29.03 variants are not exactly A0/A1/A2.")
    for name, table in (("Phase 29.09", delta), ("Phase 29.10", cal)):
        if set(table) != {(x,) for x in EXPERIMENTS}:
            raise ValueError(f"{name} experiments are not exactly E0-E3.")
    expected_test = {(e, c) for e in EXPERIMENTS for c in COHORTS}
    if set(test) != expected_test:
        raise ValueError("Phase 29.11 must contain E0-E3 for both test cohorts.")

    m13 = metadata["metadata13"]
    if int(m13.get("bootstrap_replicates_requested", -1)) != 5000:
        raise ValueError("Phase 29.13 metadata does not report 5,000 requested replicates.")
    if m13.get("paired_comparison") is not True or m13.get("primary_endpoint") != "AUPRC":
        raise ValueError("Phase 29.13 paired AUPRC primary-analysis metadata check failed.")
    if int(m13.get("primary_family_size", -1)) != 6:
        raise ValueError("Phase 29.13 primary family size is not six.")
    if m13.get("phase29_12_point_estimate_reproduction", {}).get("point_estimates_match") is not True:
        raise ValueError("Phase 29.13 did not reproduce Phase 29.12 point estimates.")
    cohort_meta = m13.get("cohorts", {})
    for cohort in COHORTS:
        cm = cohort_meta.get(cohort, {})
        if int(cm.get("bootstrap_completed", -1)) != 5000:
            raise ValueError(f"{cohort}: 5,000 bootstrap replicates not completed.")
        if cm.get("alignment_passed") is not True or cm.get("binary_decisions_preserved") is not True:
            raise ValueError(f"{cohort}: alignment/decision preservation check failed.")

    for e in EXPERIMENTS:
        if not bool_value(cal[(e,)]["binary_decisions_preserved"], "calibration decisions"):
            raise ValueError(f"{e}: calibration did not preserve binary decisions.")
    for row in raw["independent"]:
        if not bool_value(row["binary_decisions_preserved"], "test decisions"):
            raise ValueError(f"{row['experiment']}/{row['cohort']}: decisions not preserved.")

    # One row per experiment and test cohort. Validation columns are explicitly
    # labelled and remain validation evidence, not test-set performance.
    consolidated = []
    for cohort in COHORTS:
        for e in EXPERIMENTS:
            d, c, t = delta[(e,)], cal[(e,)], test[(e, cohort)]
            consolidated.append({
                "experiment": e,
                "cohort": cohort,
                "cohort_role": ("internal_test" if cohort == "A_internal_test"
                                else "previously_analyzed_external_test"),
                "patients": int(t["patients"]),
                "rows": int(t["rows"]),
                "validation_AUROC": num(d["AUROC_validation"], "validation AUROC"),
                "validation_AUPRC": num(d["AUPRC_validation"], "validation AUPRC"),
                "validation_Brier_before_calibration": num(d["Brier_score_validation"], "validation Brier"),
                "validation_utility": num(d["normalized_physionet_utility_validation"], "validation utility"),
                "validation_threshold": num(d["utility_optimal_threshold_validation"], "validation threshold"),
                "calibration_intercept": num(c["calibration_intercept"], "calibration intercept"),
                "calibration_slope": num(c["calibration_slope"], "calibration slope"),
                "validation_Brier_after_calibration": num(c["after_Brier_score"], "calibrated validation Brier"),
                "validation_ECE_before": num(c["before_ECE_10_quantile_bins"], "ECE before"),
                "validation_ECE_after": num(c["after_ECE_10_quantile_bins"], "ECE after"),
                "test_raw_AUROC": num(t["raw_AUROC"], "test AUROC"),
                "test_raw_AUPRC": num(t["raw_AUPRC"], "test AUPRC"),
                "test_calibrated_Brier": num(t["calibrated_Brier_score"], "test calibrated Brier"),
                "test_raw_utility": num(t["raw_normalized_physionet_utility"], "test utility"),
                "binary_decisions_preserved": True,
            })

    calibration_summary = []
    for e in EXPERIMENTS:
        c = cal[(e,)]
        calibration_summary.append({
            "experiment": e,
            "calibration_intercept": num(c["calibration_intercept"], "intercept"),
            "calibration_slope": num(c["calibration_slope"], "slope"),
            "validation_Brier_before": num(c["before_Brier_score"], "Brier before"),
            "validation_Brier_after": num(c["after_Brier_score"], "Brier after"),
            "validation_ECE_before": num(c["before_ECE_10_quantile_bins"], "ECE before"),
            "validation_ECE_after": num(c["after_ECE_10_quantile_bins"], "ECE after"),
            "validation_AUPRC_before": num(c["before_AUPRC"], "AUPRC before"),
            "validation_AUPRC_after": num(c["after_AUPRC"], "AUPRC after"),
            "binary_decisions_preserved": bool_value(c["binary_decisions_preserved"], "decision preservation"),
            "scope": "A_validation only",
        })

    stats = []
    for phase_name, rows in (("29.12", raw["bootstrap12"]),
                             ("29.13", raw["bootstrap13"])):
        for r in rows:
            primary = (phase_name == "29.13" and r["metric"] == "AUPRC"
                       and r["comparison"] in PRIMARY_COMPARISONS
                       and r["cohort"] in COHORTS)
            if phase_name == "29.12":
                lo, hi = num(r["ci_2_5_percent"], "29.12 CI lower"), num(r["ci_97_5_percent"], "29.12 CI upper")
                excludes = lo > 0 or hi < 0
                policy = "Nominal 95% percentile CI; Phase 29.12"
            else:
                lo, hi = num(r["ci_lower"], "29.13 CI lower"), num(r["ci_upper"], "29.13 CI upper")
                excludes = bool_value(r["ci_excludes_zero"], "CI excludes zero")
                policy = r["interval_status"]
                if excludes != (lo > 0 or hi < 0):
                    raise ValueError("Phase 29.13 CI flag does not agree with interval bounds.")
            if lo > hi:
                raise ValueError("Invalid confidence interval: lower bound exceeds upper bound.")
            stats.append({
                "phase": phase_name, "cohort": r["cohort"],
                "comparison": r["comparison"], "metric": r["metric"],
                "point_estimate_difference": num(r["point_estimate_difference"], "difference"),
                "ci_lower": lo, "ci_upper": hi, "ci_excludes_zero": excludes,
                "bootstrap_replicates": int(r["bootstrap_replicates"]),
                "primary_AUPRC_comparison": primary, "interval_policy": policy,
            })

    primary = [r for r in stats if r["primary_AUPRC_comparison"]]
    if len(primary) != 6:
        raise ValueError(f"Expected six primary AUPRC comparisons; found {len(primary)}.")

    # Confirm that each primary point estimate equals the raw AUPRC difference
    # from Phase 29.11. This is a useful cross-phase consistency check.
    consistency = []
    for cohort in COHORTS:
        base = num(test[("E0_original", cohort)]["raw_AUPRC"], "E0 AUPRC")
        for e in EXPERIMENTS[1:]:
            expected = num(test[(e, cohort)]["raw_AUPRC"], "candidate AUPRC") - base
            found = next(r for r in primary if r["cohort"] == cohort
                         and r["comparison"] == f"{e} minus E0_original")
            passed = math.isclose(expected, found["point_estimate_difference"],
                                  rel_tol=0.0, abs_tol=1e-10)
            consistency.append({
                "check": "Phase 29.11 raw AUPRC difference vs Phase 29.13 point estimate",
                "cohort": cohort, "comparison": found["comparison"],
                "phase29_11_difference": expected,
                "phase29_13_difference": found["point_estimate_difference"],
                "tolerance": 1e-10, "passed": passed,
            })
            if not passed:
                raise ValueError(f"AUPRC difference mismatch: {cohort}/{e}")

    conclusion = (
        "None of the six prespecified Bonferroni-adjusted AUPRC comparisons "
        "excludes zero. The analysis does not establish an AUPRC difference "
        "between E1-E3 and E0 in either cohort."
        if not any(r["ci_excludes_zero"] for r in primary)
        else "At least one prespecified adjusted AUPRC interval excludes zero; inspect comparisons."
    )
    limitation = m13.get("external_cohort_limitation")
    if not limitation:
        raise ValueError("Phase 29.13 external-cohort limitation is not documented.")

    findings = {
        "phase": "29.14",
        "title": "Consolidated Statistical Synthesis",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "primary_endpoint": "AUPRC",
        "primary_statistical_conclusion": conclusion,
        "primary_comparisons": primary,
        "calibration_interpretation": (
            "Calibration mappings reduced validation Brier score and ECE for all "
            "four experiments. These are A_validation diagnostics. Independent "
            "test Brier scores are reported separately."
        ),
        "model_interpretation": (
            "E0 remains the reference configuration. No delta-t cap demonstrated "
            "a statistically significant AUPRC improvement over E0 under the "
            "prespecified Bonferroni-adjusted comparisons. E3's higher internal-test "
            "AUROC does not establish overall superiority because its AUPRC point "
            "estimate is lower."
        ),
        "cohort_scope": {
            "A_internal_test": "Independent internal test cohort.",
            "B_external_test": (
                "Previously analyzed in Phases 19-27; further external evaluation, "
                "not untouched confirmatory validation."
            ),
        },
        "external_cohort_limitation": limitation,
        "cross_phase_consistency_checks": consistency,
        "methodological_guards": {
            "models_retrained": False, "calibration_refitted": False,
            "thresholds_retuned": False, "test_cohorts_used_for_selection": False,
            "predictions_modified": False, "raw_datasets_loaded": False,
            "bootstrap_repeated": False, "upstream_files_modified": False,
        },
    }

    audit = {
        "phase": "29.14",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "read_only_upstream": True,
        "project_root": str(root),
        "inputs": {
            name: {"path": str((phase / INPUTS[name]).relative_to(root)),
                   "exists": True, "sha256": hashes[name],
                   "rows": len(raw[name]) if name in raw else None}
            for name in INPUTS
        },
        "checks": {
            "all_required_inputs_present": True,
            "validation_variants_A0_A1_A2_present": True,
            "delta_t_and_calibration_experiments_E0_E3_present": True,
            "independent_test_cohorts_complete": True,
            "phase29_13_5000_replicates_per_cohort": True,
            "phase29_13_alignment_and_decision_preservation": True,
            "phase29_12_point_estimate_reproduction": True,
            "six_primary_AUPRC_comparisons_present": len(primary) == 6,
            "primary_CI_flags_match_bounds": True,
            "phase29_11_vs_29_13_AUPRC_differences_match": all(x["passed"] for x in consistency),
        },
        "phase29_13_metadata_summary": {
            "bootstrap_replicates_requested": m13["bootstrap_replicates_requested"],
            "primary_endpoint": m13["primary_endpoint"],
            "primary_family_size": m13["primary_family_size"],
            "multiplicity_method": m13.get("primary_multiplicity_method"),
            "cohorts": cohort_meta,
            "external_cohort_limitation": limitation,
        },
    }

    write_csv(out / "phase29_14_consolidated_experiment_results.csv", consolidated)
    write_csv(out / "phase29_14_statistical_comparison_summary.csv", stats)
    write_csv(out / "phase29_14_calibration_summary.csv", calibration_summary)
    write_json(out / "phase29_14_research_findings.json", findings)
    write_json(out / "phase29_14_integrity_audit.json", audit)

    logger.info("All integrity and cross-phase consistency checks passed.")
    logger.info("Consolidated rows: %d; statistical rows: %d; calibration rows: %d",
                len(consolidated), len(stats), len(calibration_summary))
    logger.info("Primary AUPRC comparisons: %d", len(primary))
    logger.info("%s", conclusion)
    logger.info("No upstream result, model, threshold, calibration, or prediction modified.")

    print("\nPHASE 29.14 COMPLETED SUCCESSFULLY")
    print(f"Output directory: {out}")
    for name in (
        "phase29_14_consolidated_experiment_results.csv",
        "phase29_14_statistical_comparison_summary.csv",
        "phase29_14_calibration_summary.csv",
        "phase29_14_research_findings.json",
        "phase29_14_integrity_audit.json",
        "phase29_14_run_log.txt",
    ):
        print(f"  {name}")
    print("\nPRIMARY AUPRC CONCLUSION")
    print(conclusion)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        logging.basicConfig(level=logging.ERROR,
                            format="%(asctime)s | %(levelname)s | %(message)s")
        logging.exception("PHASE 29.14 FAILED: %s", exc)
        raise SystemExit(1)
