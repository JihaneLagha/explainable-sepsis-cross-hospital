#!/usr/bin/env python3
"""
Phase 29.15 — Publication figures and tables
============================================

Creates publication-oriented figures and CSV tables from the frozen Phase 29.14
consolidated outputs. This script is read-only with respect to all upstream
results: it does not retrain models, refit calibration, retune thresholds,
reload raw datasets, or modify predictions.

Expected project layout:
  <project>/
    src/phase29_15_publication_figures.py
    results/phase29_measurement_pattern_experiment/
      phase29_14_consolidated_synthesis/
        phase29_14_consolidated_experiment_results.csv
        phase29_14_statistical_comparison_summary.csv
        phase29_14_calibration_summary.csv
        phase29_14_research_findings.json
      calibration_analysis/phase29_10_reliability_diagrams.png

Run from the project root or from any working directory:
  python .\\src\\phase29_15_publication_figures.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PHASE_DIR_NAME = "phase29_measurement_pattern_experiment"
SYNTHESIS_DIR_NAME = "phase29_14_consolidated_synthesis"
EXPERIMENT_ORDER = ["E0_original", "E1_cap_24h", "E2_cap_72h", "E3_cap_p99"]
EXPERIMENT_LABELS = {
    "E0_original": "E0 — Original",
    "E1_cap_24h": "E1 — 24 h cap",
    "E2_cap_72h": "E2 — 72 h cap",
    "E3_cap_p99": "E3 — P99 cap",
}
COHORT_ORDER = ["A_internal_test", "B_external_test"]
COHORT_LABELS = {
    "A_internal_test": "A — Internal test",
    "B_external_test": "B — Further external evaluation",
}


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def find_project_root() -> Path:
    """Find project root by locating the expected results directory."""
    here = Path(__file__).resolve()
    for candidate in [here.parent, *here.parents]:
        expected = candidate / "results" / PHASE_DIR_NAME / SYNTHESIS_DIR_NAME
        if expected.is_dir():
            return candidate
    cwd = Path.cwd()
    expected = cwd / "results" / PHASE_DIR_NAME / SYNTHESIS_DIR_NAME
    if expected.is_dir():
        return cwd
    raise FileNotFoundError(
        "Could not locate the project root. Expected "
        f"results/{PHASE_DIR_NAME}/{SYNTHESIS_DIR_NAME}."
    )


def require_columns(df: pd.DataFrame, columns: List[str], label: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def numeric(df: pd.DataFrame, columns: List[str], label: str) -> None:
    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="raise")
    if df[columns].isna().any().any():
        raise ValueError(f"{label} contains missing numeric values in {columns}")


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> List[str]:
    png = output_dir / f"{stem}.png"
    pdf = output_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png.name, pdf.name]


def ordered_experiments(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["experiment"] = pd.Categorical(
        df["experiment"], categories=EXPERIMENT_ORDER, ordered=True
    )
    return df.sort_values("experiment")


def figure_forest_plot(stats: pd.DataFrame, output_dir: Path) -> List[str]:
    primary = stats[
        stats["primary_AUPRC_comparison"].astype(str).str.lower().isin(["true", "1"])
    ].copy()
    require_columns(
        primary,
        ["cohort", "comparison", "point_estimate_difference",
         "ci_lower", "ci_upper", "ci_excludes_zero"],
        "Primary AUPRC comparisons",
    )
    if len(primary) != 6:
        raise ValueError(f"Expected exactly six primary AUPRC comparisons; found {len(primary)}")

    primary["point_estimate_difference"] = pd.to_numeric(primary["point_estimate_difference"])
    primary["ci_lower"] = pd.to_numeric(primary["ci_lower"])
    primary["ci_upper"] = pd.to_numeric(primary["ci_upper"])
    primary["cohort"] = pd.Categorical(primary["cohort"], COHORT_ORDER, ordered=True)
    primary = primary.sort_values(["cohort", "comparison"]).reset_index(drop=True)

    labels = []
    for _, row in primary.iterrows():
        candidate = row["comparison"].split(" minus ")[0]
        cohort_short = {
            "A_internal_test": "A — Internal",
            "B_external_test": "B — External",
        }
        experiment_short = {
            "E1_cap_24h": "E1 — 24 h",
            "E2_cap_72h": "E2 — 72 h",
            "E3_cap_p99": "E3 — P99",
        }
        if candidate not in experiment_short:
            raise ValueError(
                f"Unexpected candidate in primary AUPRC comparison: {candidate}"
            )
        labels.append(
            f'{cohort_short.get(str(row["cohort"]), str(row["cohort"]))} | '
            f'{experiment_short[candidate]} vs E0'
        )

    y = np.arange(len(primary))
    point = primary["point_estimate_difference"].to_numpy()
    low = primary["ci_lower"].to_numpy()
    high = primary["ci_upper"].to_numpy()

    fig, ax = plt.subplots(figsize=(14.0, 6.0))
    ax.axvline(0, linewidth=1.2, linestyle="--")
    ax.errorbar(
        point, y,
        xerr=np.vstack([point - low, high - point]),
        fmt="o", capsize=4, markersize=5, linewidth=1.5,
    )
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("AUPRC difference versus E0 (candidate − E0)")
    ax.set_title("Paired patient-bootstrap differences in AUPRC")
    ax.grid(axis="x", alpha=0.25)
    ax.text(
        0.01, -0.19,
        "Bonferroni simultaneous 95% family-wise confidence intervals; "
        "5,000 patient-level paired bootstrap replicates per cohort. "
        "Intervals crossing zero do not establish a difference.",
        transform=ax.transAxes, fontsize=8.5, va="top",
    )
    fig.tight_layout()
    return save_figure(fig, output_dir, "figure_01_primary_auprc_forest")


def metric_figure(
    results: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    stem: str,
    output_dir: Path,
) -> List[str]:
    require_columns(results, ["experiment", "cohort", metric], f"Consolidated results ({metric})")
    data = results.copy()
    data[metric] = pd.to_numeric(data[metric], errors="raise")

    x = np.arange(len(EXPERIMENT_ORDER))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for index, cohort in enumerate(COHORT_ORDER):
        subset = data[data["cohort"] == cohort].copy()
        subset = ordered_experiments(subset)
        if len(subset) != 4:
            raise ValueError(f"Expected four {cohort} rows for {metric}; found {len(subset)}")
        values = subset[metric].to_numpy(dtype=float)
        offset = (index - 0.5) * width
        bars = ax.bar(
            x + offset, values, width,
            label=COHORT_LABELS[cohort],
        )
        ax.bar_label(bars, fmt="%.4f", padding=2, fontsize=7, rotation=0)

    ax.set_xticks(x, [EXPERIMENT_LABELS[e] for e in EXPERIMENT_ORDER])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.margins(y=0.15)
    fig.tight_layout()
    return save_figure(fig, output_dir, stem)


def figure_calibration(calibration: pd.DataFrame, output_dir: Path) -> List[str]:
    required = [
        "experiment", "validation_Brier_before", "validation_Brier_after",
        "validation_ECE_before", "validation_ECE_after",
    ]
    require_columns(calibration, required, "Calibration summary")
    data = ordered_experiments(calibration)
    numeric(
        data,
        ["validation_Brier_before", "validation_Brier_after",
         "validation_ECE_before", "validation_ECE_after"],
        "Calibration summary",
    )

    x = np.arange(len(data))
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    panels = [
        ("validation_Brier_before", "validation_Brier_after", "Brier score"),
        ("validation_ECE_before", "validation_ECE_after", "10-bin ECE"),
    ]
    for ax, (before, after, title) in zip(axes, panels):
        b1 = ax.bar(x - width / 2, data[before], width, label="Before calibration")
        b2 = ax.bar(x + width / 2, data[after], width, label="After calibration")
        ax.set_title(title)
        ax.set_xticks(x, [EXPERIMENT_LABELS[str(e)] for e in data["experiment"]], rotation=20, ha="right")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        ax.bar_label(b1, fmt="%.4f", padding=2, fontsize=7)
        ax.bar_label(b2, fmt="%.4f", padding=2, fontsize=7)
    fig.suptitle("Calibration diagnostics on A_validation", y=1.02)
    fig.text(
        0.5, -0.04,
        "Validation-only calibration diagnostics; these are not independent test-cohort estimates.",
        ha="center", fontsize=8.5,
    )
    fig.tight_layout()
    return save_figure(fig, output_dir, "figure_04_validation_calibration_diagnostics")


def build_tables(
    results: pd.DataFrame,
    stats: pd.DataFrame,
    calibration: pd.DataFrame,
    output_dir: Path,
) -> List[str]:
    outputs: List[str] = []

    result_columns = [
        "experiment", "cohort", "cohort_role", "patients", "rows",
        "validation_AUROC", "validation_AUPRC",
        "validation_Brier_before_calibration", "validation_Brier_after_calibration",
        "validation_utility", "validation_threshold",
        "test_raw_AUROC", "test_raw_AUPRC", "test_calibrated_Brier",
        "test_raw_utility", "binary_decisions_preserved",
    ]
    available = [column for column in result_columns if column in results.columns]
    results_table = results[available].copy()
    results_table.to_csv(output_dir / "table_01_consolidated_experiment_results.csv", index=False)
    outputs.append("table_01_consolidated_experiment_results.csv")

    stats_table = stats.copy()
    stats_table.to_csv(output_dir / "table_02_statistical_comparisons.csv", index=False)
    outputs.append("table_02_statistical_comparisons.csv")

    calibration_table = calibration.copy()
    calibration_table.to_csv(output_dir / "table_03_calibration_summary.csv", index=False)
    outputs.append("table_03_calibration_summary.csv")
    return outputs


def write_captions(output_dir: Path) -> str:
    captions = """# Phase 29.15 — Figure captions and interpretation notes

1. **Figure 1 — Primary AUPRC comparisons.** Paired patient-level bootstrap
   differences in AUPRC for E1, E2, and E3 relative to E0 in the internal test
   cohort and further external evaluation cohort. Error bars are Bonferroni
   simultaneous 95% family-wise confidence intervals across six prespecified
   comparisons, based on 5,000 paired patient-level bootstrap replicates per
   cohort. All six intervals include zero; the analysis does not establish an
   AUPRC difference.

2. **Figure 2 — AUROC comparison.** Raw-probability AUROC point estimates for
   the four experiments in the internal test and further external evaluation
   cohorts. Descriptive comparison only; this figure does not display
   confidence intervals.

3. **Figure 3 — AUPRC comparison.** Raw-probability AUPRC point estimates for
   the four experiments in the internal test and further external evaluation
   cohorts. Descriptive comparison only; inferential conclusions are based on
   Figure 1 and Table 2.

4. **Figure 4 — Calibration diagnostics.** Brier score and 10-quantile-bin
   expected calibration error before and after calibration on A_validation.
   These values are calculated on the validation cohort used in the calibration
   analysis. They are validation-set diagnostics, not independent estimates of
   calibration performance or generalization on either test cohort.

5. **Figure 5 — Normalized PhysioNet utility comparison.** Utility point
   estimates for the four experiments in both evaluation cohorts. Descriptive
   comparison only; do not infer statistical significance from bar heights.

**Cohort qualification:** Set B was analyzed in Phases 19–27. It is therefore
further external evaluation, not untouched confirmatory validation.

**Methodological qualification:** No model retraining, calibration refitting,
threshold retuning, test-set selection, or prediction modification is
performed by Phase 29.15.
"""
    path = output_dir / "phase29_15_figure_captions.md"
    path.write_text(captions, encoding="utf-8")
    return path.name


def main() -> int:
    configure_logging()
    project_root = find_project_root()
    phase_dir = project_root / "results" / PHASE_DIR_NAME
    synthesis_dir = phase_dir / SYNTHESIS_DIR_NAME
    output_dir = phase_dir / "phase29_15_publication_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "results": synthesis_dir / "phase29_14_consolidated_experiment_results.csv",
        "stats": synthesis_dir / "phase29_14_statistical_comparison_summary.csv",
        "calibration": synthesis_dir / "phase29_14_calibration_summary.csv",
        "findings": synthesis_dir / "phase29_14_research_findings.json",
    }
    for label, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required {label} input not found: {path}")

    logging.info("PHASE 29.15 — PUBLICATION FIGURES AND TABLES")
    logging.info("Project root: %s", project_root)
    logging.info("Output directory: %s", output_dir)

    results = pd.read_csv(paths["results"])
    stats = pd.read_csv(paths["stats"])
    calibration = pd.read_csv(paths["calibration"])
    findings = json.loads(paths["findings"].read_text(encoding="utf-8"))

    require_columns(
        results,
        ["experiment", "cohort", "test_raw_AUROC", "test_raw_AUPRC",
         "test_calibrated_Brier", "test_raw_utility"],
        "Consolidated experiment results",
    )
    require_columns(
        stats,
        ["phase", "cohort", "comparison", "metric",
         "point_estimate_difference", "ci_lower", "ci_upper",
         "ci_excludes_zero", "bootstrap_replicates",
         "primary_AUPRC_comparison"],
        "Statistical comparison summary",
    )

    if len(results) != 8:
        raise ValueError(f"Expected 8 consolidated result rows; found {len(results)}")
    for cohort in COHORT_ORDER:
        subset = results[results["cohort"] == cohort]
        if set(subset["experiment"]) != set(EXPERIMENT_ORDER):
            raise ValueError(f"Incomplete experiment set for {cohort}")

    primary = stats[
        stats["primary_AUPRC_comparison"].astype(str).str.lower().isin(["true", "1"])
    ]
    if len(primary) != 6:
        raise ValueError(f"Expected six primary AUPRC comparisons; found {len(primary)}")
    if not (pd.to_numeric(primary["bootstrap_replicates"]) == 5000).all():
        raise ValueError("Primary AUPRC comparisons do not all report 5,000 replicates.")
    if primary["ci_excludes_zero"].astype(str).str.lower().isin(["true", "1"]).any():
        raise ValueError("Unexpected primary CI excludes zero; review findings before plotting.")
    if findings.get("methodological_guards", {}).get("predictions_modified") is not False:
        raise ValueError("Phase 29.14 does not confirm predictions_modified=false.")

    generated: List[str] = []
    generated += figure_forest_plot(stats, output_dir)
    generated += metric_figure(
        results, "test_raw_AUROC",
        "Raw AUROC across experiments and evaluation cohorts",
        "AUROC", "figure_02_raw_auroc_comparison", output_dir,
    )
    generated += metric_figure(
        results, "test_raw_AUPRC",
        "Raw AUPRC across experiments and evaluation cohorts",
        "AUPRC", "figure_03_raw_auprc_comparison", output_dir,
    )
    generated += figure_calibration(calibration, output_dir)
    generated += metric_figure(
        results, "test_raw_utility",
        "Normalized PhysioNet utility across evaluation cohorts",
        "Normalized PhysioNet utility", "figure_05_normalized_utility_comparison",
        output_dir,
    )
    generated += build_tables(results, stats, calibration, output_dir)
    generated.append(write_captions(output_dir))

    # Record whether the pre-existing Phase 29.10 reliability diagram is available.
    existing_reliability = phase_dir / "calibration_analysis" / "phase29_10_reliability_diagrams.png"
    manifest = {
        "phase": "29.15",
        "purpose": "Publication-quality figures and tables from frozen Phase 29.14 outputs",
        "project_root": str(project_root),
        "output_directory": str(output_dir),
        "input_files": {key: str(value.relative_to(project_root)) for key, value in paths.items()},
        "outputs": generated,
        "existing_phase29_10_reliability_diagram_available": existing_reliability.is_file(),
        "primary_endpoint": "AUPRC",
        "primary_comparisons": 6,
        "bootstrap_replicates_per_cohort": 5000,
        "multiplicity": "Bonferroni simultaneous 95% family-wise confidence intervals",
        "all_primary_intervals_include_zero": True,
        "cohort_limitation": findings.get("external_cohort_limitation", ""),
        "upstream_results_modified": False,
        "models_retrained": False,
        "calibration_refitted": False,
        "thresholds_retuned": False,
        "predictions_modified": False,
    }
    manifest_path = output_dir / "phase29_15_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logging.info("Generated %d figure/table/caption files.", len(generated))
    logging.info("Existing Phase 29.10 reliability diagram available: %s", existing_reliability.is_file())
    logging.info("Primary conclusion: all six Bonferroni-adjusted AUPRC intervals include zero.")
    logging.info("No upstream results, models, calibration mappings, thresholds, or predictions modified.")
    print("\nPHASE 29.15 COMPLETED")
    print(f"Output directory: {output_dir}")
    for name in generated:
        print(f"  {name}")
    print(f"  {manifest_path.name}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        logging.exception("Phase 29.15 failed: %s", exc)
        raise
