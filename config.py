"""
config.py — shared configuration, data loading and label definition.
Imported by every analysis/ script. Numeric-prefixed run scripts import from here
so that ordering stays human-readable while imports stay valid.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

# ---------------- GLOBAL CONFIG ----------------
RANDOM_STATE = 42          # report this as the manuscript random seed (item B4)
N_OUTER = 10
N_REPEATS = 10             # 10 x 10 nested CV -> 100 test folds
N_BOOT = 2000              # bootstrap resamples (calibration & SHAP CIs)
B_632 = 1000               # 0.632+ optimism-correction resamples

FEATURES_3 = ["AST", "GGT", "qHBsAg_log10"]                 # TH-Hien primary set
FEATURES_17 = FEATURES_3 + [
    "ARFI", "FIB4", "platelets", "age", "sex", "BMI",
    "diabetes", "hypertension", "smoking", "alcohol",
    "fhx_cirrhosis", "fhx_hcc", "hbv_duration",
]
LABEL_DEFINING = ["ALT", "HBV_DNA"]                         # excluded from all models
TARGET = "active_chb"

# >>> AUTHOR INPUT: de-identified analysis dataset (not redistributed)
DATA_PATH = Path(__file__).resolve().parent / "data" / "derived_cohort.csv"


def load_cohort() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Place your de-identified derived dataset here; "
            "required columns are listed in data/data_dictionary.csv."
        )
    df = pd.read_csv(DATA_PATH)
    if "qHBsAg" in df.columns and "qHBsAg_log10" not in df.columns:
        df["qHBsAg_log10"] = np.log10(df["qHBsAg"].clip(lower=1e-3))
    return df


def define_label(df: pd.DataFrame) -> pd.Series:
    """active_chb = ALT > sex-specific ULN AND HBV DNA >= 2000 IU/mL.
    Sex-specific ULN: 30 U/L men, 19 U/L women (Prati 2002)."""
    is_male = df["sex"].astype(str).str.lower().isin(["m", "male", "1"])
    uln = np.where(is_male, 30, 19)
    return ((df["ALT"] > uln) & (df["HBV_DNA"] >= 2000)).astype(int)
