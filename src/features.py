"""Feature lists and train/val/test split. Shared by notebooks 02 and 03."""
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

MEDS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]

NUMERIC = [
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses", "prior_visits",
]

CATEGORICAL = [
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "medical_specialty", "max_glu_serum", "A1Cresult", "change", "diabetesMed",
    "diag_1_group", "diag_2_group", "diag_3_group",
] + MEDS

# Age is clinically relevant, so it is tested as an optional feature.
# Race and gender are never model inputs. They are only used in the audit.
AGE = ["age"]


def feature_cols(with_age: bool = True):
    cat = CATEGORICAL + (AGE if with_age else [])
    return NUMERIC, cat


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in CATEGORICAL + AGE:
        df[col] = df[col].astype(str)
    return df


def patient_split(df: pd.DataFrame, seed: int = 42):
    """60/20/20 split by patient so no patient appears in two sets."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    trainval_idx, test_idx = next(gss.split(df, groups=df["patient_nbr"]))
    trainval, test = df.iloc[trainval_idx], df.iloc[test_idx]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train_idx, val_idx = next(gss.split(trainval, groups=trainval["patient_nbr"]))
    train, val = trainval.iloc[train_idx], trainval.iloc[val_idx]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
