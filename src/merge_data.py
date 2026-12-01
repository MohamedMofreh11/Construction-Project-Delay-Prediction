from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RISK_FILE = RAW_DIR / "project_risk_raw_dataset.csv"
OUTCOME_FILE = RAW_DIR / "project_delay_cost_overrun_summary_final.csv.xlsx"


def _read_outcome_workbook(path: Path) -> pd.DataFrame:
    """Read the source workbook, whose first column contains CSV lines."""
    sheet = pd.read_excel(path, header=None, dtype=str)
    if sheet.empty or sheet.shape[1] == 0:
        raise ValueError(f"Outcome workbook is empty: {path}")

    lines = sheet.iloc[:, 0].dropna().astype(str).tolist()
    parsed = list(csv.reader(lines))
    if len(parsed) < 2:
        raise ValueError("Outcome workbook must contain a header and project rows.")

    headers = [str(value).strip() for value in parsed[0]]
    records = []
    for row in parsed[1:]:
        if not row or all(not str(value).strip() for value in row):
            continue
        if len(row) != len(headers):
            raise ValueError(
                f"Malformed outcome row: expected {len(headers)} columns, got {len(row)}."
            )
        records.append([str(value).strip() for value in row])

    return pd.DataFrame(records, columns=headers)


def build_dataset() -> pd.DataFrame:
    """Merge the 50 project predictors with revised outcome labels."""
    if not RISK_FILE.exists():
        raise FileNotFoundError(f"Missing raw feature data: {RISK_FILE}")
    if not OUTCOME_FILE.exists():
        raise FileNotFoundError(f"Missing revised outcome workbook: {OUTCOME_FILE}")

    risk_df = pd.read_csv(RISK_FILE)
    outcome_df = _read_outcome_workbook(OUTCOME_FILE)

    risk_df.columns = [str(c).strip() for c in risk_df.columns]
    outcome_df.columns = [str(c).strip() for c in outcome_df.columns]
    risk_df["Project_ID"] = risk_df["Project_ID"].astype(str).str.strip()
    outcome_df["Project_ID"] = outcome_df["Project_ID"].astype(str).str.strip()

    required_outcome = [
        "Project_ID", "Estimated_Timeline_Months", "Actual_Duration_Months",
        "Planned_Budget", "Actual_Cost", "Schedule_Delay", "Cost_Overrun"
    ]
    missing = [c for c in required_outcome if c not in outcome_df.columns]
    if missing:
        raise ValueError(f"Outcome workbook is missing columns: {missing}")

    numeric_outcome = [c for c in required_outcome if c != "Project_ID"]
    for column in numeric_outcome:
        outcome_df[column] = pd.to_numeric(outcome_df[column], errors="raise")

    for name, frame in [("risk data", risk_df), ("outcome data", outcome_df)]:
        if frame["Project_ID"].isna().any():
            raise ValueError(f"{name} contains missing Project_ID values.")
        if frame["Project_ID"].duplicated().any():
            raise ValueError(f"{name} contains duplicate Project_ID values.")

    calculated_delay = (
        outcome_df["Actual_Duration_Months"]
        - outcome_df["Estimated_Timeline_Months"]
    )
    if not np.allclose(
        calculated_delay.to_numpy(dtype=float),
        outcome_df["Schedule_Delay"].to_numpy(dtype=float),
        rtol=0,
        atol=1e-9,
    ):
        raise ValueError(
            "Schedule_Delay validation failed: it must equal Actual_Duration_Months "
            "minus Estimated_Timeline_Months."
        )

    outcome_df["Delayed"] = (outcome_df["Schedule_Delay"] > 0).astype("int8")

    feature_columns = [c for c in risk_df.columns if c != "Project_ID"]
    if len(feature_columns) != 50:
        raise ValueError(
            f"Expected exactly 50 input features (excluding Project_ID), got {len(feature_columns)}."
        )

    merged = risk_df.merge(
        outcome_df[["Project_ID", "Delayed"]],
        on="Project_ID",
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != 4000:
        raise ValueError(f"Expected 4,000 merged projects, got {len(merged)}.")
    if merged.shape[1] != 52:
        raise ValueError(f"Expected 52 columns (ID + 50 features + target), got {merged.shape[1]}.")

    counts = merged["Delayed"].value_counts().to_dict()
    delayed = int(counts.get(1, 0))
    not_delayed = int(counts.get(0, 0))
    if delayed != 1600 or not_delayed != 2400:
        raise ValueError(
            "The revised scenario must contain exactly 1,600 delayed and 2,400 "
            f"not-delayed projects. Found Delayed={delayed}, Not_Delayed={not_delayed}."
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_csv(PROCESSED_DIR / "merged_dataset.csv", index=False)

    print("Dataset build completed successfully.")
    print(f"Merged shape: {merged.shape}")
    print(f"Projects: {len(merged):,}")
    print(f"Features: {len(feature_columns)} (Project_ID excluded)")
    print(f"Delayed: {delayed:,} ({delayed/len(merged):.1%})")
    print(f"Not Delayed: {not_delayed:,} ({not_delayed/len(merged):.1%})")
    print(f"Saved: {PROCESSED_DIR / 'merged_dataset.csv'}")
    return merged


if __name__ == "__main__":
    build_dataset()
