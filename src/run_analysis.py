from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.merge_data import build_dataset, PROJECT_ROOT
from src.analysis import (
    classify_features,
    clean_missing_values,
    feature_level_delay_table,
    association_strength_table,
    risk_level_summary,
    missingness_by_target_and_type,
    numerical_summary_by_target,
    make_target_plot,
    make_top_association_plot,
    make_risk_level_plot,
)
from src.glossary import get_feature_glossary


def run_full_analysis() -> dict[str, pd.DataFrame]:
    """Build, clean, analyze and export the 4,000-project / 50-feature dataset.

    This is a descriptive/statistical workflow only. It does not train or evaluate
    machine-learning models and does not generate model predictions.
    """
    processed = PROJECT_ROOT / "data" / "processed"
    reports = PROJECT_ROOT / "reports"
    charts = reports / "charts"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    charts.mkdir(parents=True, exist_ok=True)

    # Remove legacy duplicate outputs from earlier project versions.
    legacy_processed_files = [
        "target_distribution.csv", "target_distribution.xlsx",
        "project_delay_cost_overrun_summary_revised.csv",
        "feature_inventory_50_features.xlsx", "feature_glossary_50_features.xlsx",
        "data_quality_before_cleaning.xlsx", "complete_feature_impact_analysis.xlsx",
        "feature_level_delay_distribution_50_features.xlsx",
        "statistical_feature_analysis.xlsx", "risk_level_delay_summary.xlsx",
        "missingness_vs_target.xlsx", "missingness_by_project_type.xlsx",
        "numerical_features_by_target.xlsx", "risk_level_target_crosstab.xlsx",
        "statistical_feature_analysis.csv", "complete_feature_impact_analysis.csv",
        "risk_level_delay_summary.csv",
    ]
    for filename in legacy_processed_files:
        stale = processed / filename
        if stale.exists():
            stale.unlink()

    # 1. Rebuild canonical source table.
    df = build_dataset()
    if df.shape != (4000, 52):
        raise ValueError(f"Expected (4000, 52), found {df.shape}")
    if df["Project_ID"].nunique() != 4000 or df["Project_ID"].duplicated().any():
        raise ValueError("Project_ID validation failed.")
    if df["Delayed"].value_counts().to_dict() != {0: 2400, 1: 1600}:
        raise ValueError("Expected exactly 2,400 Not Delayed and 1,600 Delayed projects.")

    # 2. Target distribution.
    counts = df["Delayed"].value_counts().reindex([0, 1], fill_value=0)
    target_summary = pd.DataFrame({
        "Class": ["Not Delayed", "Delayed"],
        "Projects": [int(counts.loc[0]), int(counts.loc[1])],
        "Percentage": [counts.loc[0] / len(df) * 100, counts.loc[1] / len(df) * 100],
    })

    # 3. Missingness before any transformations.
    raw_X = df.drop(columns=["Project_ID", "Delayed"]).copy()
    quality_before = pd.DataFrame({
        "Feature": raw_X.columns,
        "Data_Type": raw_X.dtypes.astype(str).values,
        "Missing_Values": raw_X.isna().sum().values,
        "Missing_Percentage": (raw_X.isna().mean().values * 100).round(2),
        "Unique_Values": raw_X.nunique(dropna=True).values,
    }).sort_values(["Missing_Percentage", "Feature"], ascending=[False, True])

    missing_features = quality_before.loc[quality_before["Missing_Values"] > 0, "Feature"].tolist()
    missing_target, missing_type = missingness_by_target_and_type(df, missing_features)

    # 4. Apply documented cleaning, keeping all rows and all features.
    df_clean = clean_missing_values(df)
    feature_cols = [c for c in df_clean.columns if c not in ["Project_ID", "Delayed"]]
    X = df_clean[feature_cols].copy()
    y = df_clean["Delayed"].astype(int).copy()
    numerical_features, categorical_features = classify_features(X)

    if len(feature_cols) != 50:
        raise ValueError(f"Expected 50 features, found {len(feature_cols)}")
    if len(numerical_features) != 23 or len(categorical_features) != 27:
        raise ValueError(
            "Feature classification changed: expected 23 numerical + 27 categorical; "
            f"found {len(numerical_features)} + {len(categorical_features)}."
        )
    if X.isna().sum().sum() != 0:
        raise ValueError("Missing values remain after the documented cleaning policy.")

    # Keep raw merged source unchanged, and publish a separate cleaned analysis copy.
    df_clean.to_csv(processed / "merged_dataset_cleaned.csv", index=False, encoding="utf-8-sig")

    # 5. Feature inventory and Arabic glossary.
    feature_glossary = get_feature_glossary()
    if len(feature_glossary) != 50 or set(feature_glossary["Feature"]) != set(X.columns):
        raise ValueError("Arabic glossary does not match the 50 dataset features.")

    feature_inventory = pd.DataFrame({
        "Feature": X.columns,
        "Feature_Type": ["Numerical" if c in numerical_features else "Categorical" for c in X.columns],
        "Original_Data_Type": [raw_X[c].dtype.name for c in X.columns],
        "Unique_Values_After_Cleaning": [X[c].nunique(dropna=False) for c in X.columns],
        "Missing_Before_Cleaning": [int(raw_X[c].isna().sum()) for c in X.columns],
        "Missing_After_Cleaning": [int(X[c].isna().sum()) for c in X.columns],
    })

    # 6. All-level outcome rates and association strength for all 50 features.
    feature_levels = feature_level_delay_table(
        X, y, numerical_features, categorical_features, numeric_bins=5
    )
    association = association_strength_table(
        X, y, numerical_features, categorical_features
    )

    # Relative association share: a normalized ranking aid across all 50 features.
    # It is NOT the percentage of delays caused by a feature.
    association_share = association.copy()
    association_share["Association_Strength"] = pd.to_numeric(
        association_share["Association_Strength"], errors="coerce"
    )
    total_association_strength = association_share["Association_Strength"].fillna(0).sum()
    if total_association_strength <= 0:
        raise ValueError("Cannot calculate relative association shares: total score is zero.")
    association_share["Relative_Association_Share_%"] = (
        association_share["Association_Strength"].fillna(0)
        / total_association_strength * 100
    )
    association_share = association_share.merge(
        feature_glossary[["Feature", "Arabic Translation"]],
        on="Feature", how="left", validate="one_to_one"
    ).sort_values("Association_Strength", ascending=False, na_position="last").reset_index(drop=True)
    association_share.insert(0, "Rank", range(1, len(association_share) + 1))
    if len(association_share) != 50 or not np.isclose(association_share["Relative_Association_Share_%"].sum(), 100.0):
        raise ValueError("Relative association ranking validation failed.")

    # Keep the all-50 ranking for completeness, but treat Risk_Level as exploratory:
    # its source-generation formula is undocumented, and the revised target was
    # generated from an undocumented subset of composite risk indicators.
    ranking_diagnostic_columns = {
        "Association_Strength", "Direction", "Interpretation", "Method",
        "Correlation", "P_Value", "Adjusted_P_Value_FDR"
    }
    ranking_columns = [
        column for column in association_share.columns
        if column not in ranking_diagnostic_columns
    ]
    association_share_display = association_share[ranking_columns].copy()

    # Primary ranking: 49 features, excluding the unverified Risk_Level field.
    primary_association = association.loc[association["Feature"] != "Risk_Level"].copy()
    if len(primary_association) != 49:
        raise ValueError("Primary ranking must contain 49 features after excluding Risk_Level.")
    primary_association_share = primary_association.copy()
    primary_total = primary_association_share["Association_Strength"].fillna(0).sum()
    if primary_total <= 0:
        raise ValueError("Cannot calculate primary 49-feature association shares.")
    primary_association_share["Relative_Association_Share_%"] = (
        primary_association_share["Association_Strength"].fillna(0) / primary_total * 100
    )
    primary_association_share = primary_association_share.merge(
        feature_glossary[["Feature", "Arabic Translation"]],
        on="Feature", how="left", validate="one_to_one"
    ).sort_values("Association_Strength", ascending=False, na_position="last").reset_index(drop=True)
    primary_association_share.insert(0, "Rank", range(1, len(primary_association_share) + 1))
    primary_ranking_display = primary_association_share[
        [c for c in primary_association_share.columns if c not in ranking_diagnostic_columns]
    ].copy()
    if not np.isclose(primary_ranking_display["Relative_Association_Share_%"].sum(), 100.0):
        raise ValueError("Primary 49-feature relative association shares must sum to 100%.")

    risk_summary = risk_level_summary(df_clean)
    numeric_summary = numerical_summary_by_target(X, y, numerical_features)

    # Explicit provenance and simulation-design notes for responsible interpretation.
    risk_level_provenance = pd.DataFrame([
        {"Check": "Present in original source", "Finding": "Yes. Risk_Level is present in project_risk_raw_dataset.csv before outcome merging.", "Interpretation": "It is not created by the merge step."},
        {"Check": "Derived from Delayed by merge code", "Finding": "No. merge_data.py creates Delayed from Schedule_Delay > 0 and carries Risk_Level unchanged from the source feature file.", "Interpretation": "No direct target copy is present in the merge logic."},
        {"Check": "Original Risk_Level generation formula", "Finding": "Not documented in the available source files.", "Interpretation": "Its independent provenance cannot be verified."},
        {"Check": "Possible overlap with revised target design", "Finding": "The revised synthetic target was generated using a composite score from selected indicators plus random noise; the exact selected-feature list was not archived.", "Interpretation": "A proxy relationship or overlap with Risk_Level cannot be ruled out."},
        {"Check": "Observed target mapping", "Finding": "Every Risk_Level category contains both Delayed and Not Delayed projects.", "Interpretation": "It is not a one-to-one copy of the target, but that alone does not establish independence."},
        {"Check": "Recommended reporting", "Finding": "Keep Risk_Level among the 50 exploratory features; exclude it from the primary 49-feature ranking and default risk index.", "Interpretation": "Present its association separately with a provenance caveat."},
    ])
    methodology_notes = pd.DataFrame([
        {"Topic": "Dataset type", "Details": "Synthetic/simulated educational data; not measured company or industry records."},
        {"Topic": "Target definition", "Details": "Delayed = 1 when Schedule_Delay > 0; Schedule_Delay = Actual_Duration_Months - Estimated_Timeline_Months."},
        {"Topic": "40% delay scenario", "Details": "The revised outcomes were recalibrated to 1,600 delayed and 2,400 not-delayed projects using a composite score from selected risk indicators plus random noise. The exact selected-feature list is not retained in the available project files."},
        {"Topic": "Interpretation", "Details": "Associations describe this designed simulation and must not be presented as real-world industry rates, causal effects, or validated predictive performance."},
        {"Topic": "Risk_Level", "Details": "Source-generation formula is undocumented; retained in exploratory 50-feature results but excluded from the primary 49-feature ranking and default app risk index."},
        {"Topic": "Application", "Details": "The Project Risk Assessment is a historical association index, not a trained machine-learning model or calibrated probability."},
        {"Topic": "Timing of inputs", "Details": "Several features are observed during execution; the assessment is not validated as a project-initiation forecast."},
    ])

    # 7. Validate coverage: all 4,000 projects represented in every feature table.
    level_counts = feature_levels.groupby("Feature")["Total_Projects"].sum()
    if len(level_counts) != 50 or not (level_counts == 4000).all():
        raise ValueError("Feature-level table does not account for all 4,000 projects for each feature.")
    if association["Feature"].nunique() != 50:
        raise ValueError("Association table does not include exactly 50 features.")

    # 8. Risk_Level cross-tab and caveat.
    risk_crosstab = pd.crosstab(
        df_clean["Risk_Level"], df_clean["Delayed"], margins=True,
        rownames=["Risk_Level"], colnames=["Delayed"]
    ).reset_index()

    # 9. Charts. The primary association chart excludes the unverified Risk_Level field.
    make_target_plot(target_summary, charts / "target_distribution.png")
    make_top_association_plot(primary_association, charts / "top_15_association_strength.png", top_n=15)
    make_top_association_plot(association, charts / "top_15_association_strength_all_50_exploratory.png", top_n=15)
    make_risk_level_plot(risk_summary, charts / "delay_rate_by_risk_level.png")

    # 10. One consolidated Excel workbook (avoids duplicate result files).
    results_workbook = processed / "FINAL_PROJECT_RESULTS.xlsx"
    with pd.ExcelWriter(results_workbook, engine="openpyxl") as writer:
        target_summary.to_excel(writer, index=False, sheet_name="Target_Distribution")
        association.to_excel(writer, index=False, sheet_name="Association_Ranking")
        association_share_display.to_excel(writer, index=False, sheet_name="Relative_Association_Share")
        primary_ranking_display.to_excel(writer, index=False, sheet_name="Primary_Ranking_49")
        risk_level_provenance.to_excel(writer, index=False, sheet_name="Risk_Level_Provenance")
        methodology_notes.to_excel(writer, index=False, sheet_name="Methodology_Notes")
        feature_levels.to_excel(writer, index=False, sheet_name="Feature_Level_Delay")
        risk_summary.to_excel(writer, index=False, sheet_name="Risk_Level_Summary")
        risk_crosstab.to_excel(writer, index=False, sheet_name="Risk_Level_Crosstab")
        quality_before.to_excel(writer, index=False, sheet_name="Data_Quality")
        missing_target.to_excel(writer, index=False, sheet_name="Missing_vs_Target")
        missing_type.to_excel(writer, index=False, sheet_name="Missing_by_Project")
        numeric_summary.to_excel(writer, index=False, sheet_name="Numeric_by_Target")
        feature_inventory.to_excel(writer, index=False, sheet_name="Feature_Inventory")
        feature_glossary.to_excel(writer, index=False, sheet_name="Arabic_Glossary")

    # 11. Arabic executive summary for quick review / presentation preparation.
    top = primary_association.sort_values("Association_Strength", ascending=False).head(10)
    exploratory_top = association.sort_values("Association_Strength", ascending=False).head(5)
    arabic_lines = [
        "# ملخص النتائج النهائية — تحليل مخاطر تأخر المشروعات",
        "",
        "## نطاق البيانات",
        f"- إجمالي المشروعات: **{len(df_clean):,}** مشروع.",
        f"- عدد العوامل: **{len(feature_cols)}** (23 رقمية و27 تصنيفية).",
        f"- المشروعات المتأخرة: **{int(y.sum()):,} ({y.mean():.1%})**.",
        f"- المشروعات غير المتأخرة: **{int((y == 0).sum()):,} ({(y == 0).mean():.1%})**.",
        f"- القيم الناقصة بعد المعالجة: **{int(X.isna().sum().sum())}**.",
        "",
        "## أعلى 10 عوامل في الترتيب الأساسي (باستبعاد Risk_Level غير الموثق المصدر)",
        "",
        "| الترتيب | العامل | قوة الارتباط |",
        "|---:|---|---:|",
    ]
    for i, row in enumerate(top.itertuples(index=False), start=1):
        arabic_lines.append(f"| {i} | {row.Feature} | {row.Association_Strength:.4f} |")
    arabic_lines += [
        "",
        "## ترتيب استكشافي يشمل Risk_Level",
        "",
        "أعلى 5 عوامل في الجدول الاستكشافي الشامل: " + "، ".join(exploratory_top["Feature"].tolist()) + ".",
        "يظل Risk_Level عاملًا استكشافيًا فقط لأن معادلة إنشائه في مصدر البيانات غير موثقة، ولا يمكن استبعاد تداخله مع تصميم توليد النتيجة المعدّلة.",
        "",
        "## معدل التأخير حسب مستوى المخاطر (تحليل وصفي استكشافي)",
        "",
        "| مستوى المخاطر | عدد المشروعات | مشروعات متأخرة | معدل التأخير |",
        "|---|---:|---:|---:|",
    ]
    for _, row in risk_summary.iterrows():
        arabic_lines.append(
            f"| {row['Risk_Level']} | {int(row['Total_Projects']):,} | {int(row['Delayed_Projects']):,} | {row['Delay_Rate_%']:.1f}% |"
        )
    arabic_lines += [
        "",
        "## طريقة فهم النتائج",
        "- الارتباط يقيس العلاقة الإحصائية ولا يثبت أن العامل يسبب التأخير.",
        "- Point-Biserial مستخدم للعوامل الرقمية، وCramér's V للعوامل التصنيفية.",
        "- تم تصحيح قيم P باستخدام Benjamini-Hochberg FDR عبر 50 عاملًا.",
        "- `Risk_Level` موجود في ملف الخصائص المصدر ولا ينشئه كود الدمج من `Delayed`. لكن معادلة إنشائه الأصلية غير موثقة، كما أن قائمة المتغيرات الكاملة المستخدمة في درجة المخاطر المركبة التي أعادت معايرة الهدف غير محفوظة؛ لذلك لا يمكن تأكيد استقلاله عن تصميم الهدف. أُبقي ضمن تحليل الـ50 عاملًا الاستكشافي، واستُبعد من الترتيب الأساسي للـ49 عاملًا ومن مؤشر التطبيق الافتراضي.",
        "- البيانات محاكاة تعليمية. أعيدت معايرة النتيجة إلى 40% تأخير باستخدام درجة مخاطر مركبة من مؤشرات مختارة مع ضوضاء عشوائية؛ لذلك الارتباطات تصف تصميم المحاكاة ولا تمثل نسبًا سوقية أو تأثيرات سببية مقاسة.",
        "- هذه النسخة تحليل إحصائي فقط: لا تتضمن تدريب موديل أو اختبارات أداء أو توقعات مشروعات.",
        "",
        "## ملفات النتائج",
        "الملف الموحد للجداول هو `data/processed/FINAL_PROJECT_RESULTS.xlsx`، والرسوم داخل `reports/charts/`.",
    ]
    (reports / "FINAL_RESULTS_AR.md").write_text("\n".join(arabic_lines), encoding="utf-8")

    manifest = {
        "projects": int(len(df_clean)),
        "features": int(len(feature_cols)),
        "numerical_features": int(len(numerical_features)),
        "categorical_features": int(len(categorical_features)),
        "delayed": int(y.sum()),
        "not_delayed": int((y == 0).sum()),
        "missing_after_cleaning": int(X.isna().sum().sum()),
        "duplicate_project_ids": int(df_clean["Project_ID"].duplicated().sum()),
        "duplicate_complete_rows": int(df_clean.duplicated().sum()),
        "top_5_associated_features": primary_association.sort_values("Association_Strength", ascending=False).head(5)["Feature"].tolist(),
        "exploratory_top_5_including_risk_level": exploratory_top["Feature"].tolist(),
        "primary_ranking_feature_count": 49,
        "primary_ranking_excludes": ["Risk_Level"],
        "risk_level_source_formula_documented": False,
        "risk_level_derived_from_delayed_in_merge_code": False,
        "revised_target_generation_exact_feature_list_archived": False,
        "synthetic_scenario_only": True,
        "workflow": "descriptive_statistical_analysis_only",
        "no_model_training": True,
        "no_model_testing": True,
    }
    (reports / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n========== FINAL ANALYSIS COMPLETED ==========")
    print(f"Projects: {len(df_clean):,}")
    print(f"Features: {len(feature_cols)} (23 numerical + 27 categorical)")
    print(f"Delayed: {int(y.sum()):,} (40.0%)")
    print(f"Not Delayed: {int((y == 0).sum()):,} (60.0%)")
    print(f"Missing after cleaning: {int(X.isna().sum().sum())}")
    print("Top 5 primary associated features (excluding unverified Risk_Level):", ", ".join(manifest["top_5_associated_features"]))
    print("Exploratory top 5 including Risk_Level:", ", ".join(manifest["exploratory_top_5_including_risk_level"]))
    print("Primary ranking: 49 features; exploratory ranking: all 50 features.")
    print("Main results workbook:", results_workbook)
    print("Arabic summary:", reports / "FINAL_RESULTS_AR.md")
    print("Charts:", charts)

    return {
        "dataset": df_clean,
        "X": X,
        "y": y,
        "feature_inventory": feature_inventory,
        "feature_levels": feature_levels,
        "association": association,
        "primary_association": primary_association,
        "primary_ranking": primary_ranking_display,
        "risk_level_provenance": risk_level_provenance,
        "methodology_notes": methodology_notes,
        "risk_summary": risk_summary,
        "missing_target": missing_target,
        "missing_type": missing_type,
        "numeric_summary": numeric_summary,
    }


if __name__ == "__main__":
    run_full_analysis()
