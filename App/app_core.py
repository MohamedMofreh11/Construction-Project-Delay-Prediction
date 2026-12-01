from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analysis import classify_features, clean_missing_values, association_strength_table
from src.glossary import get_feature_glossary


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
CLEAN_DATA_PATH = DATA_DIR / "merged_dataset_cleaned.csv"
MERGED_DATA_PATH = DATA_DIR / "merged_dataset.csv"
RESULTS_PATH = DATA_DIR / "FINAL_PROJECT_RESULTS.xlsx"
TARGET = "Delayed"
ID_COLUMN = "Project_ID"
BASELINE_DELAY_RATE = 0.40
SMOOTHING_STRENGTH = 25.0
NUMERIC_BINS = 5


@dataclass
class AppData:
    projects: pd.DataFrame
    feature_columns: list[str]
    numerical_features: list[str]
    categorical_features: list[str]
    ranking: pd.DataFrame
    feature_levels: pd.DataFrame
    glossary: pd.DataFrame
    baseline_rate: float


def _read_projects() -> pd.DataFrame:
    source = CLEAN_DATA_PATH if CLEAN_DATA_PATH.exists() else MERGED_DATA_PATH
    if not source.exists():
        raise FileNotFoundError(
            "Project dataset not found. Run: python -m src.run_analysis"
        )
    df = pd.read_csv(source)
    if TARGET not in df or ID_COLUMN not in df:
        raise ValueError("Dataset must contain Project_ID and Delayed columns.")
    if source == MERGED_DATA_PATH:
        df = clean_missing_values(df)
    return df


def _make_level_table(df: pd.DataFrame, numerical: list[str], categorical: list[str]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    y = df[TARGET].astype(int)
    for feature in numerical:
        s = pd.to_numeric(df[feature], errors="coerce")
        valid = s.notna()
        if valid.sum() == 0:
            continue
        q = min(NUMERIC_BINS, int(s.loc[valid].nunique()))
        if q <= 1:
            bins = pd.Series("All values", index=s.index[valid], dtype="object")
        else:
            bins = pd.qcut(s.loc[valid], q=q, duplicates="drop").astype(str)
        temp = pd.DataFrame({"Feature_Level": bins, "Delayed": y.loc[bins.index]})
        grouped = temp.groupby("Feature_Level", observed=True)["Delayed"].agg(
            Total_Projects="size", Delayed_Projects="sum"
        ).reset_index()
        for row in grouped.to_dict("records"):
            total = int(row["Total_Projects"])
            delayed = int(row["Delayed_Projects"])
            records.append({
                "Feature": feature,
                "Feature_Level": str(row["Feature_Level"]),
                "Total_Projects": total,
                "Delayed_Projects": delayed,
                "Not_Delayed_Projects": total - delayed,
                "Delay_Percentage": delayed / total * 100 if total else np.nan,
                "Not_Delayed_Percentage": (total - delayed) / total * 100 if total else np.nan,
            })
    for feature in categorical:
        temp = pd.DataFrame({
            "Feature_Level": df[feature].astype("string").fillna("Missing").astype(str),
            "Delayed": y,
        })
        grouped = temp.groupby("Feature_Level", observed=True)["Delayed"].agg(
            Total_Projects="size", Delayed_Projects="sum"
        ).reset_index()
        for row in grouped.to_dict("records"):
            total = int(row["Total_Projects"])
            delayed = int(row["Delayed_Projects"])
            records.append({
                "Feature": feature,
                "Feature_Level": str(row["Feature_Level"]),
                "Total_Projects": total,
                "Delayed_Projects": delayed,
                "Not_Delayed_Projects": total - delayed,
                "Delay_Percentage": delayed / total * 100 if total else np.nan,
                "Not_Delayed_Percentage": (total - delayed) / total * 100 if total else np.nan,
            })
    return pd.DataFrame(records)


def load_app_data() -> AppData:
    df = _read_projects()
    if len(df) != 4000:
        raise ValueError(f"Expected 4,000 projects, found {len(df):,}.")
    outcome_counts = df[TARGET].value_counts().to_dict()
    if outcome_counts != {0: 2400, 1: 1600}:
        raise ValueError(f"Expected 2,400 on-time and 1,600 delayed projects; found {outcome_counts}.")
    feature_columns = [c for c in df.columns if c not in [ID_COLUMN, TARGET]]
    if len(feature_columns) != 50:
        raise ValueError(f"Expected 50 features, found {len(feature_columns)}.")
    X = df[feature_columns].copy()
    numerical, categorical = classify_features(X)
    if len(numerical) != 23 or len(categorical) != 27:
        raise ValueError(
            f"Expected 23 numerical and 27 categorical features; found {len(numerical)} and {len(categorical)}."
        )
    if X.isna().sum().sum() != 0:
        raise ValueError("Cleaned data still contains missing values.")
    baseline = float(df[TARGET].mean())

    glossary = get_feature_glossary()
    if RESULTS_PATH.exists():
        try:
            ranking = pd.read_excel(RESULTS_PATH, sheet_name="Relative_Association_Share")
        except Exception:
            ranking = pd.DataFrame()
        try:
            feature_levels = pd.read_excel(RESULTS_PATH, sheet_name="Feature_Level_Delay")
        except Exception:
            feature_levels = pd.DataFrame()
    else:
        ranking = pd.DataFrame()
        feature_levels = pd.DataFrame()

    if ranking.empty or not {"Feature", "Relative_Association_Share_%"}.issubset(ranking.columns):
        association = association_strength_table(X, df[TARGET], numerical, categorical)
        total = association["Association_Strength"].fillna(0).sum()
        association["Relative_Association_Share_%"] = (
            association["Association_Strength"].fillna(0) / total * 100 if total else 0
        )
        ranking = association.merge(glossary[["Feature", "Arabic Translation"]], on="Feature", how="left")
        ranking = ranking.sort_values("Relative_Association_Share_%", ascending=False).reset_index(drop=True)
        ranking.insert(0, "Rank", range(1, len(ranking) + 1))

    if feature_levels.empty or not {"Feature", "Feature_Level", "Total_Projects", "Delayed_Projects"}.issubset(feature_levels.columns):
        feature_levels = _make_level_table(df, numerical, categorical)

    ranking = ranking.copy()
    if "Arabic Translation" not in ranking.columns:
        ranking = ranking.merge(glossary[["Feature", "Arabic Translation"]], on="Feature", how="left")
    if "Rank" not in ranking.columns:
        ranking = ranking.sort_values("Relative_Association_Share_%", ascending=False).reset_index(drop=True)
        ranking.insert(0, "Rank", range(1, len(ranking) + 1))
    return AppData(
        projects=df,
        feature_columns=feature_columns,
        numerical_features=numerical,
        categorical_features=categorical,
        ranking=ranking,
        feature_levels=feature_levels,
        glossary=glossary,
        baseline_rate=baseline,
    )


def _get_numerical_group(series: pd.Series, value: float) -> tuple[str, pd.Series]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    q = min(NUMERIC_BINS, int(clean.nunique()))
    if q <= 1:
        return "All values", pd.Series(clean.index == clean.index[0], index=clean.index)
    cut = pd.qcut(clean, q=q, duplicates="drop")
    interval = pd.cut(pd.Series([float(value)]), bins=cut.cat.categories, include_lowest=True).iloc[0]
    if pd.isna(interval):
        # Values can be microscopically outside the observed range due to rounding.
        if value < float(clean.min()):
            interval = cut.cat.categories[0]
        else:
            interval = cut.cat.categories[-1]
    label = str(interval)
    return label, cut.astype(str) == label


def assess_project(
    project_values: dict[str, Any],
    app_data: AppData,
    include_risk_level: bool = False,
) -> tuple[float, pd.DataFrame, str]:
    """Compute a transparent historical-association index; never a model prediction."""
    df = app_data.projects
    baseline = app_data.baseline_rate
    ranking = app_data.ranking.set_index("Feature")
    rows = []

    for feature in app_data.feature_columns:
        if feature == "Risk_Level" and not include_risk_level:
            continue
        value = project_values[feature]
        share = float(ranking.loc[feature, "Relative_Association_Share_%"])
        feature_data = df[feature]

        if feature in app_data.numerical_features:
            matched_label, mask = _get_numerical_group(feature_data, float(value))
            group_values = pd.to_numeric(feature_data, errors="coerce")
            q = min(NUMERIC_BINS, int(group_values.dropna().nunique()))
            if q <= 1:
                matched = group_values.dropna()
            else:
                bins = pd.qcut(group_values.dropna(), q=q, duplicates="drop")
                matched = group_values.dropna().loc[bins.astype(str).index[bins.astype(str) == matched_label]]
            group_df = df.loc[matched.index]
        else:
            matched_label = str(value)
            group_df = df.loc[feature_data.astype("string").fillna("Missing").astype(str) == matched_label]

        total = int(len(group_df))
        delayed = int(group_df[TARGET].sum()) if total else 0
        smoothed_rate = (delayed + SMOOTHING_STRENGTH * baseline) / (total + SMOOTHING_STRENGTH) if total else baseline
        arabic_name = ranking.loc[feature].get("Arabic Translation", "")
        rows.append({
            "Feature": feature,
            "Arabic Translation": arabic_name,
            "Entered Value": value,
            "Matched Historical Group": matched_label,
            "Historical Projects": total,
            "Delayed Projects": delayed,
            "Observed Delay Rate (%)": (delayed / total * 100) if total else np.nan,
            "Smoothed Reference Rate (%)": smoothed_rate * 100,
            "Relative Weight (%)": share,
            "Weighted Contribution": share * smoothed_rate,
        })

    detail = pd.DataFrame(rows)
    total_weight = detail["Relative Weight (%)"].sum()
    score = float(detail["Weighted Contribution"].sum() / total_weight * 100) if total_weight else baseline * 100
    delta = score - baseline * 100
    if delta <= -5:
        band = "Below historical baseline"
    elif delta < 5:
        band = "Around historical baseline"
    elif delta < 12:
        band = "Above historical baseline"
    else:
        band = "Substantially above historical baseline"
    detail = detail.sort_values("Relative Weight (%)", ascending=False).reset_index(drop=True)
    return score, detail, band


def get_feature_options(df: pd.DataFrame, feature: str) -> list[Any]:
    values = df[feature].dropna().unique().tolist()
    try:
        return sorted(values)
    except TypeError:
        return sorted(values, key=lambda x: str(x))


def build_assessment_csv(detail: pd.DataFrame) -> bytes:
    return detail.to_csv(index=False).encode("utf-8-sig")
