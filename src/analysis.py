from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, pointbiserialr

SPECIAL_CATEGORICAL = ["Geographical_Distribution", "Project_Start_Month"]
EXPECTED_NUMERICAL_FEATURES = 23
EXPECTED_CATEGORICAL_FEATURES = 27
EXPECTED_FEATURES = 50


def classify_features(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return numerical and categorical features, honoring semantically categorical codes."""
    categorical = []
    for col in X.columns:
        dtype = X[col].dtype
        if (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(dtype)
        ):
            categorical.append(col)
    for col in SPECIAL_CATEGORICAL:
        if col in X.columns and col not in categorical:
            categorical.append(col)
    numerical = [c for c in X.columns if c not in categorical]
    return numerical, categorical


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the documented missing-category policy without dropping projects or features."""
    cleaned = df.copy()
    if "Tech_Environment_Stability" in cleaned.columns:
        tech = "Tech_Environment_Stability"
        non_it_missing = (
            cleaned.loc[cleaned["Project_Type"] != "IT", tech].isna().all()
            if (cleaned["Project_Type"] != "IT").any() else False
        )
        it_available = (
            cleaned.loc[cleaned["Project_Type"] == "IT", tech].notna().all()
            if (cleaned["Project_Type"] == "IT").any() else False
        )
        replacement = (
            "Not Recorded for Non-IT Projects"
            if non_it_missing and it_available
            else "Unknown / Not Recorded"
        )
        cleaned[tech] = cleaned[tech].astype("string").fillna(replacement)

    for col in ["Risk_Management_Maturity", "Change_Control_Maturity"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype("string").fillna("Unknown / Not Recorded")

    return cleaned


def benjamini_hochberg(p_values: Iterable[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted p-values, preserving original order."""
    p = np.asarray(list(p_values), dtype=float)
    adjusted = np.full(p.shape, np.nan, dtype=float)
    valid = np.isfinite(p)
    pv = p[valid]
    if pv.size == 0:
        return adjusted
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    restored = np.empty(m, dtype=float)
    restored[order] = q
    adjusted[valid] = restored
    return adjusted


def _strength_label(value: float) -> str:
    if not np.isfinite(value):
        return "Not calculable"
    if value < 0.10:
        return "Very Weak"
    if value < 0.30:
        return "Weak"
    if value < 0.50:
        return "Moderate"
    return "Strong"


def feature_level_delay_table(
    X: pd.DataFrame,
    y: pd.Series,
    numerical_features: list[str],
    categorical_features: list[str],
    numeric_bins: int = 5,
) -> pd.DataFrame:
    """Counts and within-level delay rates for every feature and all projects."""
    y_aligned = pd.Series(y, index=X.index, name="Delayed").astype(int)
    records: list[dict] = []

    for feature in X.columns:
        temp = pd.DataFrame({"Value": X[feature], "Delayed": y_aligned}, index=X.index)
        if feature in numerical_features:
            level = pd.Series(index=temp.index, dtype="object")
            missing_mask = temp["Value"].isna()
            level.loc[missing_mask] = "Missing"
            values = temp.loc[~missing_mask, "Value"]
            if len(values) and values.nunique() > 1:
                bins = min(numeric_bins, int(values.nunique()))
                try:
                    cut = pd.qcut(values, q=bins, duplicates="drop")
                    level.loc[values.index] = cut.astype(str)
                except (ValueError, TypeError):
                    level.loc[values.index] = values.astype(str)
            elif len(values):
                level.loc[values.index] = values.astype(str)
            temp["Feature_Level"] = level.fillna("Missing")
        else:
            temp["Feature_Level"] = temp["Value"].astype("string").fillna("Missing")

        grouped = temp.groupby("Feature_Level", dropna=False, observed=True)["Delayed"].agg(
            Total_Projects="count", Delayed_Projects="sum"
        ).reset_index()
        grouped["Not_Delayed_Projects"] = grouped["Total_Projects"] - grouped["Delayed_Projects"]
        grouped["Delay_Percentage"] = grouped["Delayed_Projects"] / grouped["Total_Projects"] * 100
        grouped["Not_Delayed_Percentage"] = grouped["Not_Delayed_Projects"] / grouped["Total_Projects"] * 100
        grouped["Dominant_Outcome"] = np.select(
            [grouped["Delay_Percentage"] > grouped["Not_Delayed_Percentage"],
             grouped["Delay_Percentage"] < grouped["Not_Delayed_Percentage"]],
            ["Delay", "Not Delayed"], default="Equal"
        )
        grouped.insert(0, "Feature", feature)
        records.extend(grouped.to_dict("records"))

    result = pd.DataFrame(records)
    result = result.sort_values(["Feature", "Feature_Level"]).reset_index(drop=True)
    return result


def association_strength_table(
    X: pd.DataFrame,
    y: pd.Series,
    numerical_features: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:
    """Point-biserial for numerical fields and bias-corrected Cramer's V for categorical fields."""
    y_aligned = pd.Series(y, index=X.index, name="Delayed").astype(int)
    rows: list[dict] = []

    for feature in X.columns:
        values = X[feature].copy()
        if feature in numerical_features:
            analyzed = pd.to_numeric(values, errors="coerce")
            analyzed = analyzed.fillna(analyzed.median())
            valid = analyzed.notna() & y_aligned.notna()
            xv = analyzed.loc[valid].astype(float)
            yv = y_aligned.loc[valid]
            if xv.nunique() < 2 or yv.nunique() < 2:
                signed, strength, p_value = np.nan, np.nan, np.nan
            else:
                signed, p_value = pointbiserialr(xv, yv)
                signed = float(signed)
                strength = abs(signed)
            method = "Point-Biserial"
            direction = (
                "Positive: Higher values associated with Delay" if np.isfinite(signed) and signed > 0
                else "Negative: Higher values associated with Not Delayed" if np.isfinite(signed) and signed < 0
                else "No direction / not calculable"
            )
        else:
            analyzed = values.astype("string").fillna("Missing")
            contingency = pd.crosstab(analyzed, y_aligned)
            if contingency.shape[0] < 2 or contingency.shape[1] < 2:
                strength, p_value = np.nan, np.nan
            else:
                chi2, p_value, _, _ = chi2_contingency(contingency)
                n = int(contingency.to_numpy().sum())
                r, k = contingency.shape
                phi2 = chi2 / n
                phi2_corrected = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
                r_corrected = r - ((r - 1) ** 2) / (n - 1)
                k_corrected = k - ((k - 1) ** 2) / (n - 1)
                denominator = min(r_corrected - 1, k_corrected - 1)
                strength = float(np.sqrt(phi2_corrected / denominator)) if denominator > 0 else 0.0
            signed = np.nan
            method = "Bias-corrected Cramer's V"
            direction = "Non-directional; inspect category delay rates"

        rows.append({
            "Feature": feature,
            "Feature_Type": "Numerical" if feature in numerical_features else "Categorical",
            "Method": method,
            "Correlation": signed,
            "Association_Strength": strength,
            "Direction": direction,
            "Interpretation": _strength_label(strength),
            "P_Value": float(p_value) if np.isfinite(p_value) else np.nan,
        })

    table = pd.DataFrame(rows)
    table["Adjusted_P_Value_FDR"] = benjamini_hochberg(table["P_Value"])
    table = table.sort_values(
        "Association_Strength", ascending=False, na_position="last"
    ).reset_index(drop=True)
    return table


def risk_level_summary(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Summarize project counts and delay rate by the pre-existing Risk_Level category."""
    if "Risk_Level" not in df_clean.columns:
        return pd.DataFrame()
    table = df_clean.groupby("Risk_Level", dropna=False)["Delayed"].agg(
        Total_Projects="size", Delayed_Projects="sum"
    ).reset_index()
    table["Not_Delayed_Projects"] = table["Total_Projects"] - table["Delayed_Projects"]
    table["Delay_Rate_%"] = table["Delayed_Projects"] / table["Total_Projects"] * 100
    table["Not_Delay_Rate_%"] = table["Not_Delayed_Projects"] / table["Total_Projects"] * 100
    return table.sort_values("Delay_Rate_%", ascending=False).reset_index(drop=True)


def missingness_by_target_and_type(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Describe missingness for each feature by target and project type."""
    miss_target = []
    miss_type = []
    for feature in features:
        temp = df[[feature, "Delayed", "Project_Type"]].copy()
        temp["Missing_Status"] = np.where(temp[feature].isna(), "Missing", "Available")
        for status, group in temp.groupby("Missing_Status"):
            total = len(group)
            delayed = int(group["Delayed"].sum())
            miss_target.append({
                "Feature": feature, "Missing_Status": status,
                "Total_Projects": total, "Delayed_Projects": delayed,
                "Not_Delayed_Projects": total - delayed,
                "Delay_Rate_%": delayed / total * 100 if total else np.nan,
            })
        by_type = temp.groupby("Project_Type", observed=True)[feature].apply(
            lambda s: s.isna().mean() * 100
        )
        for project_type, pct in by_type.items():
            miss_type.append({"Feature": feature, "Project_Type": project_type, "Missing_Percentage": pct})
    return pd.DataFrame(miss_target), pd.DataFrame(miss_type)


def numerical_summary_by_target(X: pd.DataFrame, y: pd.Series, numerical_features: list[str]) -> pd.DataFrame:
    frame = X[numerical_features].copy()
    frame["Delayed"] = pd.Series(y, index=X.index)
    summary = frame.groupby("Delayed")[numerical_features].agg(["mean", "median"]).T
    summary.columns = ["Not Delayed" if c == 0 else "Delayed" for c in summary.columns]
    summary.index = [f"{feature}_{stat}" for feature, stat in summary.index]
    return summary.reset_index(names="Feature_Statistic")


def make_top_association_plot(association_table: pd.DataFrame, output_path: Path, top_n: int = 15) -> None:
    import matplotlib.pyplot as plt
    plot_data = association_table.dropna(subset=["Association_Strength"]).head(top_n).sort_values("Association_Strength")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(plot_data["Feature"], plot_data["Association_Strength"])
    ax.set_title(f"Top {len(plot_data)} Features by Association Strength")
    ax.set_xlabel("Association Strength (absolute r or bias-corrected Cramer's V)")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_target_plot(target_summary: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(target_summary["Class"], target_summary["Projects"])
    ax.set_title("Project Delay Distribution — 4,000 Projects")
    ax.set_ylabel("Number of Projects")
    ax.grid(axis="y", alpha=0.25)
    for bar, pct in zip(bars, target_summary["Percentage"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{int(bar.get_height()):,}\n{pct:.1f}%", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_risk_level_plot(risk_summary: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt
    plot_data = risk_summary.sort_values("Delay_Rate_%")
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.barh(plot_data["Risk_Level"].astype(str), plot_data["Delay_Rate_%"])
    ax.axvline(40, linestyle="--", linewidth=1.2, label="Overall delay rate: 40%")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Delay Rate (%)")
    ax.set_title("Delay Rate by Risk Level")
    ax.legend()
    ax.grid(axis="x", alpha=0.25)
    for bar, pct in zip(bars, plot_data["Delay_Rate_%"]):
        ax.text(pct + 1, bar.get_y() + bar.get_height() / 2, f"{pct:.1f}%", va="center")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
