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

BEDSIDE = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]

# High-priority REVIEW thresholds.
# These are not automatic deletion rules.
REVIEW_RULES = {
    "HR": lambda s: (s < 20) | (s > 250),
    "O2Sat": lambda s: (s < 20) | (s > 100),
    "Temp": lambda s: (s < 30) | (s > 43),
    "SBP": lambda s: (s < 30) | (s > 260),
    "MAP": lambda s: (s < 20) | (s > 200),
    "DBP": lambda s: (s < 20) | (s > 180),
    "Resp": lambda s: (s < 2) | (s > 80),
    "EtCO2": lambda s: (s < 5) | (s > 100),
}

flagged_rows = []
context_rows = []

for set_name, folder in SETS.items():
    print("\n" + "=" * 78)
    print(f"PHASE 5 - CONTEXT REVIEW OF HIGH-PRIORITY EXTREMES - SET {set_name}")
    print("=" * 78)

    set_flag_count = 0

    for i, fp in enumerate(sorted(folder.glob("*.psv")), start=1):
        if i == 1 or i % 2000 == 0:
            print(f"  Processed {i:,} patient files")

        df = pd.read_csv(fp, sep="|")

        for var, rule in REVIEW_RULES.items():
            if var not in df.columns:
                continue

            s = pd.to_numeric(df[var], errors="coerce")
            mask = s.notna() & rule(s)

            for idx in df.index[mask]:
                set_flag_count += 1

                flagged_rows.append({
                    "set": set_name,
                    "patient_file": fp.name,
                    "row_number_1_based": int(idx + 1),
                    "ICULOS": df.loc[idx, "ICULOS"] if "ICULOS" in df.columns else np.nan,
                    "variable": var,
                    "flagged_value": df.loc[idx, var],
                    "SepsisLabel": df.loc[idx, "SepsisLabel"] if "SepsisLabel" in df.columns else np.nan,
                })

                start = max(0, idx - 2)
                end = min(len(df) - 1, idx + 2)

                for j in range(start, end + 1):
                    row = {
                        "set": set_name,
                        "patient_file": fp.name,
                        "flagged_variable": var,
                        "flagged_row_1_based": int(idx + 1),
                        "context_row_1_based": int(j + 1),
                        "relative_hour": int(j - idx),
                        "is_flagged_row": bool(j == idx),
                        "ICULOS": df.loc[j, "ICULOS"] if "ICULOS" in df.columns else np.nan,
                        "SepsisLabel": df.loc[j, "SepsisLabel"] if "SepsisLabel" in df.columns else np.nan,
                    }

                    for bedside_var in BEDSIDE:
                        row[bedside_var] = (
                            df.loc[j, bedside_var]
                            if bedside_var in df.columns
                            else np.nan
                        )

                    context_rows.append(row)

    print(f"\nHigh-priority values flagged in Set {set_name}: {set_flag_count:,}")

flags_df = pd.DataFrame(flagged_rows)
context_df = pd.DataFrame(context_rows)

flags_df.to_csv(
    OUTPUT_DIR / "05_high_priority_extreme_values.csv",
    index=False
)
context_df.to_csv(
    OUTPUT_DIR / "05_high_priority_extreme_context.csv",
    index=False
)

print("\n" + "=" * 78)
print("PHASE 5 SUMMARY")
print("=" * 78)

if flags_df.empty:
    print("No high-priority extreme values were identified.")
else:
    counts = (
        flags_df.groupby(["set", "variable"])
        .size()
        .reset_index(name="count")
    )
    print("\nCounts by set and variable:")
    print(counts.to_string(index=False))

    print("\nObserved flagged-value ranges:")
    range_table = (
        flags_df.groupby(["set", "variable"])["flagged_value"]
        .agg(["min", "max", "count"])
        .reset_index()
    )
    print(range_table.to_string(index=False))

    print("\nFirst 30 flagged readings:")
    print(
        flags_df.head(30).to_string(index=False)
    )

print("\nOutputs saved to:")
print(OUTPUT_DIR)
print("\nIMPORTANT:")
print("This is a read-only review.")
print("No source value was deleted, clipped, replaced, or imputed.")
