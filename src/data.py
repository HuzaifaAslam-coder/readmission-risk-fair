"""Load and clean the UCI 'Diabetes 130-US Hospitals (1999-2008)' dataset.

Target: readmitted within 30 days (readmitted == "<30") -> 1, else 0.
Used by every notebook in this repo so the cleaning rules live in one place.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "diabetic_data.csv"
CLEAN_CSV = ROOT / "data" / "processed" / "readmission_clean.csv.gz"

# Discharge to hospice or patient died. These patients cannot be readmitted,
# so they are removed (same rule as Strack et al., 2014).
EXCLUDE_DISCHARGE_IDS = {11, 13, 14, 19, 20, 21}

# Columns that describe groups. Audited for fairness, never used as features.
SENSITIVE_COLS = ["race", "gender", "age_group"]


def load_raw() -> pd.DataFrame:
    """Use a local CSV if present, otherwise download from the UCI repository."""
    if RAW_CSV.exists():
        return pd.read_csv(RAW_CSV, low_memory=False)

    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=296)
    df = pd.concat([ds.data.ids, ds.data.features, ds.data.targets], axis=1)
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_CSV, index=False)
    return df


def icd9_group(code) -> str:
    """Map an ICD-9 code to a broad diagnosis group."""
    if pd.isna(code):
        return "Missing"
    code = str(code)
    if code.startswith(("V", "E")):
        return "Other"
    try:
        num = float(code)
    except ValueError:
        return "Other"
    if 250 <= num < 251:
        return "Diabetes"
    if 390 <= num <= 459 or int(num) == 785:
        return "Circulatory"
    if 460 <= num <= 519 or int(num) == 786:
        return "Respiratory"
    if 520 <= num <= 579 or int(num) == 787:
        return "Digestive"
    if 580 <= num <= 629 or int(num) == 788:
        return "Genitourinary"
    if 710 <= num <= 739:
        return "Musculoskeletal"
    if 140 <= num <= 239:
        return "Neoplasms"
    if 800 <= num <= 999:
        return "Injury"
    return "Other"


def age_group(band: str) -> str:
    """Collapse 10-year bands like '[70-80)' into four groups for the audit."""
    lower = int(str(band).strip("[").split("-")[0])
    if lower < 40:
        return "<40"
    if lower < 60:
        return "40-59"
    if lower < 80:
        return "60-79"
    return "80+"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().replace("?", np.nan)

    # Remove patients who died or went to hospice
    df = df[~df["discharge_disposition_id"].isin(EXCLUDE_DISCHARGE_IDS)]

    # Three records have gender 'Unknown/Invalid'
    df = df[df["gender"].isin(["Male", "Female"])]

    # Weight is ~97% missing and payer code is ~40% missing and not clinical
    df = df.drop(columns=[c for c in ["weight", "payer_code"] if c in df.columns])

    df["race"] = df["race"].fillna("Unknown")
    df["medical_specialty"] = df["medical_specialty"].fillna("Missing")
    for col in ["max_glu_serum", "A1Cresult"]:
        df[col] = df[col].fillna("None")

    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col + "_group"] = df[col].map(icd9_group)

    df["age_group"] = df["age"].map(age_group)

    # Total prior visits in the year before this encounter
    df["prior_visits"] = (
        df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
    )

    df["target"] = (df["readmitted"] == "<30").astype(int)
    return df.reset_index(drop=True)


def load_clean(refresh: bool = False) -> pd.DataFrame:
    if CLEAN_CSV.exists() and not refresh:
        return pd.read_csv(CLEAN_CSV)
    df = clean(load_raw())
    CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_CSV, index=False)
    return df
