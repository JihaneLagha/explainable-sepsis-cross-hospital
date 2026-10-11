from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
SETS = {
    "A": BASE_DIR / "training_setA",
    "B": BASE_DIR / "training_setB",
}

INTERIM_DIR = BASE_DIR / "interim"
INTERIM_DIR.mkdir(exist_ok=True)

manifest_rows = []

for set_name, folder in SETS.items():
    print("\n" + "=" * 72)
    print(f"BUILDING INTERIM HOURLY FILE - SET {set_name}")
    print("=" * 72)

    frames = []
    files = sorted(folder.glob("*.psv"))

    for i, fp in enumerate(files, start=1):
        if i == 1 or i % 2000 == 0 or i == len(files):
            print(f"  Reading {i:,} / {len(files):,} patient files")

        df = pd.read_csv(fp, sep="|")

        # Unique patient identity across both hospital systems.
        df.insert(0, "patient_id", f"{set_name}_{fp.stem}")
        df.insert(1, "source_set", set_name)

        frames.append(df)

    hourly = pd.concat(frames, ignore_index=True)

    unique_patients = hourly["patient_id"].nunique()
    septic_by_patient = (
        hourly.groupby("patient_id")["SepsisLabel"].max()
    )
    septic_patients = int((septic_by_patient == 1).sum())
    non_septic_patients = int((septic_by_patient == 0).sum())

    # Preserve raw clinical values exactly as downloaded.
    # This is an analysis-ready copy only: no imputation, clipping,
    # outlier removal, feature scaling, or row deletion is performed.
    output_path = INTERIM_DIR / f"set{set_name}_hourly_raw.pkl.gz"
    hourly.to_pickle(output_path, compression="gzip")

    manifest_rows.append({
        "set": set_name,
        "source_folder": str(folder),
        "interim_file": str(output_path),
        "patient_files": len(files),
        "unique_patients": unique_patients,
        "hourly_rows": len(hourly),
        "septic_patients": septic_patients,
        "non_septic_patients": non_septic_patients,
        "clinical_values_modified": False,
    })

    print(f"\nSaved: {output_path}")
    print(f"Patients: {unique_patients:,}")
    print(f"Hourly rows: {len(hourly):,}")
    print(f"Septic patients: {septic_patients:,}")
    print(f"Non-septic patients: {non_septic_patients:,}")

manifest = pd.DataFrame(manifest_rows)
manifest_path = INTERIM_DIR / "interim_manifest.csv"
manifest.to_csv(manifest_path, index=False)

print("\n" + "=" * 72)
print("INTERIM BUILD COMPLETE")
print("=" * 72)
print(manifest.to_string(index=False))
print("\nManifest saved to:")
print(manifest_path)

print("\nIMPORTANT:")
print("The original PSV files were not changed.")
print("No missing values were imputed.")
print("No outliers were deleted or clipped.")
print("No patient rows were removed.")
print("Set A and Set B remain separate.")
