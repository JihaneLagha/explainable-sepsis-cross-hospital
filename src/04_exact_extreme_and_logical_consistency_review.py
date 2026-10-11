from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
SETS = {
    "A": BASE_DIR / "training_setA",
    "B": BASE_DIR / "training_setB",
}
OUTPUT_DIR = BASE_DIR / "audit_output"
OUTPUT_DIR.mkdir(exist_ok=True)

BEDSIDE_VARS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]

# "Hard" checks below are for impossible/strongly inconsistent records only.
# They are intentionally different from the broad review thresholds used in Phase 3.
def hard_invalid_mask(df, var):
    s = pd.to_numeric(df[var], errors="coerce")

    if var == "O2Sat":
        return s.notna() & ((s < 0) | (s > 100))
    if var == "HR":
        return s.notna() & (s <= 0)
    if var == "Temp":
        return s.notna() & (s <= 0)
    if var in ["SBP", "MAP", "DBP"]:
        return s.notna() & (s <= 0)
    if var == "Resp":
        return s.notna() & (s <= 0)
    if var == "EtCO2":
        return s.notna() & (s < 0)

    return pd.Series(False, index=df.index)

hard_issue_rows = []
bp_issue_rows = []
summary_rows = []

for set_name, folder in SETS.items():
    print("\n" + "=" * 78)
    print(f"PHASE 4 - EXACT EXTREME / LOGICAL CONSISTENCY REVIEW - SET {set_name}")
    print("=" * 78)

    var_values = {v: [] for v in BEDSIDE_VARS}
    hard_counts = {v: 0 for v in BEDSIDE_VARS}

    total_rows = 0
    rows_sbp_lt_dbp = 0
    rows_map_outside_bp = 0

    for i, fp in enumerate(sorted(folder.glob("*.psv")), start=1):
        if i == 1 or i % 2000 == 0:
            print(f"  Processed {i:,} patient files")

        df = pd.read_csv(fp, sep="|")
        total_rows += len(df)

        for var in BEDSIDE_VARS:
            if var not in df.columns:
                continue

            s = pd.to_numeric(df[var], errors="coerce")
            vals = s.dropna()
            if len(vals):
                var_values[var].append(vals)

            invalid = hard_invalid_mask(df, var)
            hard_counts[var] += int(invalid.sum())

            if invalid.any():
                for idx in df.index[invalid]:
                    hard_issue_rows.append({
                        "set": set_name,
                        "patient_file": fp.name,
                        "row_number_1_based": int(idx + 1),
                        "ICULOS": df.loc[idx, "ICULOS"] if "ICULOS" in df.columns else np.nan,
                        "variable": var,
                        "value": df.loc[idx, var],
                        "issue": "hard_invalid"
                    })

        # Blood-pressure internal consistency checks
        if all(c in df.columns for c in ["SBP", "DBP"]):
            sbp = pd.to_numeric(df["SBP"], errors="coerce")
            dbp = pd.to_numeric(df["DBP"], errors="coerce")
            mask = sbp.notna() & dbp.notna() & (sbp < dbp)
            rows_sbp_lt_dbp += int(mask.sum())

            if mask.any():
                for idx in df.index[mask]:
                    bp_issue_rows.append({
                        "set": set_name,
                        "patient_file": fp.name,
                        "row_number_1_based": int(idx + 1),
                        "ICULOS": df.loc[idx, "ICULOS"] if "ICULOS" in df.columns else np.nan,
                        "SBP": df.loc[idx, "SBP"],
                        "MAP": df.loc[idx, "MAP"] if "MAP" in df.columns else np.nan,
                        "DBP": df.loc[idx, "DBP"],
                        "issue": "SBP_less_than_DBP"
                    })

        if all(c in df.columns for c in ["SBP", "MAP", "DBP"]):
            sbp = pd.to_numeric(df["SBP"], errors="coerce")
            mapv = pd.to_numeric(df["MAP"], errors="coerce")
            dbp = pd.to_numeric(df["DBP"], errors="coerce")
            mask = (
                sbp.notna() & mapv.notna() & dbp.notna()
                & ((mapv < dbp) | (mapv > sbp))
            )
            rows_map_outside_bp += int(mask.sum())

            if mask.any():
                for idx in df.index[mask]:
                    bp_issue_rows.append({
                        "set": set_name,
                        "patient_file": fp.name,
                        "row_number_1_based": int(idx + 1),
                        "ICULOS": df.loc[idx, "ICULOS"] if "ICULOS" in df.columns else np.nan,
                        "SBP": df.loc[idx, "SBP"],
                        "MAP": df.loc[idx, "MAP"],
                        "DBP": df.loc[idx, "DBP"],
                        "issue": "MAP_outside_DBP_SBP"
                    })

    print("\nExact observed ranges:")
    for var in BEDSIDE_VARS:
        if not var_values[var]:
            print(f"{var:>6}: no observed values")
            continue

        combined = pd.concat(var_values[var], ignore_index=True)
        print(
            f"{var:>6}: "
            f"min={combined.min():.4g}, "
            f"p0.1={combined.quantile(0.001):.4g}, "
            f"p1={combined.quantile(0.01):.4g}, "
            f"median={combined.median():.4g}, "
            f"p99={combined.quantile(0.99):.4g}, "
            f"p99.9={combined.quantile(0.999):.4g}, "
            f"max={combined.max():.4g}, "
            f"hard_invalid={hard_counts[var]:,}"
        )

        summary_rows.append({
            "set": set_name,
            "variable": var,
            "observed_count": int(len(combined)),
            "min": float(combined.min()),
            "p0_1": float(combined.quantile(0.001)),
            "p1": float(combined.quantile(0.01)),
            "median": float(combined.median()),
            "p99": float(combined.quantile(0.99)),
            "p99_9": float(combined.quantile(0.999)),
            "max": float(combined.max()),
            "hard_invalid_count": int(hard_counts[var]),
        })

    print("\nBlood-pressure consistency:")
    print(f"  SBP < DBP rows: {rows_sbp_lt_dbp:,}")
    print(f"  MAP outside [DBP, SBP] rows: {rows_map_outside_bp:,}")

summary_df = pd.DataFrame(summary_rows)
hard_df = pd.DataFrame(hard_issue_rows)
bp_df = pd.DataFrame(bp_issue_rows)

summary_df.to_csv(
    OUTPUT_DIR / "04_bedside_exact_ranges_A_vs_B.csv",
    index=False
)
hard_df.to_csv(
    OUTPUT_DIR / "04_hard_invalid_bedside_values.csv",
    index=False
)
bp_df.to_csv(
    OUTPUT_DIR / "04_blood_pressure_consistency_issues.csv",
    index=False
)

print("\n" + "=" * 78)
print("PHASE 4 SUMMARY")
print("=" * 78)

if hard_df.empty:
    print("Hard-invalid bedside values: 0")
else:
    print(f"Hard-invalid bedside values: {len(hard_df):,}")
    print("\nHard-invalid counts by set and variable:")
    print(
        hard_df.groupby(["set", "variable"])
        .size()
        .reset_index(name="count")
        .to_string(index=False)
    )

print(f"\nBlood-pressure consistency flags: {len(bp_df):,}")

print("\nOutputs saved to:")
print(OUTPUT_DIR)
print("\nIMPORTANT:")
print("This script is read-only. No source value is changed or removed.")
