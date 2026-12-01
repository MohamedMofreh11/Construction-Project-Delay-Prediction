
from __future__ import annotations

from pathlib import Path
import sys

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import io

import numpy as np
import pandas as pd
import streamlit as st

from app_core import load_app_data, assess_project, get_feature_options, build_assessment_csv, RESULTS_PATH, TARGET



st.set_page_config(
    page_title="Construction Project Delay Analysis",
    page_icon="ðŸ—ï¸",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1450px;}
    [data-testid="stMetric"] {background: rgba(128,128,128,0.08); padding: 14px 16px; border-radius: 12px;}
    .small-note {font-size: 0.88rem; opacity: 0.82;}
    .app-subtitle {font-size: 1rem; opacity: 0.75; margin-top: -0.65rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading project data and statistical summaries...")
def get_data():
    return load_app_data()


try:
    app_data = get_data()
except Exception as exc:
    st.error("The application could not load the project data.")
    st.exception(exc)
    st.info("Run `python -m src.run_analysis` from the project folder, then refresh this app.")
    st.stop()


df = app_data.projects
ranking = app_data.ranking.copy()
feature_levels = app_data.feature_levels.copy()
base_rate = app_data.baseline_rate * 100

st.sidebar.title("ðŸ—ï¸ Project Delay Analysis")
st.sidebar.caption("4,000 projects â€¢ 50 project features")
page = st.sidebar.radio(
    "Navigation",
    ["Executive Dashboard", "Feature Ranking", "Feature Explorer", "Project Risk Assessment", "Project Data Explorer", "Methodology & Downloads"],
)
if st.sidebar.button("Refresh data and reports"):
    get_data.clear()
    st.rerun()
st.sidebar.divider()
st.sidebar.metric("Historical delay rate", f"{base_rate:.1f}%")
st.sidebar.caption("The risk assessment is a statistical index, not an ML prediction.")


def show_overview():
    st.title("Construction Project Delay Analysis")
    st.markdown('<p class="app-subtitle">Statistical insights across 4,000 simulated projects and 50 project features.</p>', unsafe_allow_html=True)
    total = len(df)
    delayed = int(df["Delayed"].sum())
    on_time = total - delayed
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Projects", f"{total:,}")
    c2.metric("Delayed Projects", f"{delayed:,}", f"{delayed/total:.1%} of dataset")
    c3.metric("Not Delayed Projects", f"{on_time:,}", f"{on_time/total:.1%} of dataset")
    c4.metric("Project Features", f"{len(app_data.feature_columns)}", "23 numerical â€¢ 27 categorical")

    st.divider()
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Project Outcome Distribution")
        distribution = pd.DataFrame({
            "Outcome": ["Not Delayed", "Delayed"],
            "Projects": [on_time, delayed],
            "Share (%)": [on_time / total * 100, delayed / total * 100],
        }).set_index("Outcome")
        st.bar_chart(distribution["Projects"], use_container_width=True)
        st.dataframe(distribution.reset_index(), hide_index=True, use_container_width=True)
    primary_ranking = ranking.loc[ranking["Feature"] != "Risk_Level"].copy()
    primary_ranking["Relative_Association_Share_%"] = (
        primary_ranking["Relative_Association_Share_%"]
        / primary_ranking["Relative_Association_Share_%"].sum() * 100
    )
    primary_ranking = primary_ranking.sort_values(
        "Relative_Association_Share_%", ascending=False
    ).reset_index(drop=True)
    primary_ranking["Rank"] = np.arange(1, len(primary_ranking) + 1)

    with right:
        st.subheader("Top 10 Primary Associated Features")
        top = primary_ranking.head(10).set_index("Feature")["Relative_Association_Share_%"]
        st.bar_chart(top, use_container_width=True)
        st.caption("Primary view excludes Risk_Level because its source-generation formula is undocumented. The 49-feature shares are renormalized to 100%.")

    st.subheader("Key Findings â€” Primary 49 Features")
    top5 = primary_ranking.head(5)
    cols = st.columns(5)
    for col, (_, row) in zip(cols, top5.iterrows()):
        col.metric(str(row["Feature"]).replace("_", " "), f"{float(row['Relative_Association_Share_%']):.2f}%", f"Rank #{int(row['Rank'])}")
    st.info("This is a descriptive statistical analysis, not a trained machine-learning model. The dataset is synthetic, and the 40% delay rate was designed through a composite-risk simulation with random noise; it is not a measured industry benchmark. The exact feature list used to generate the revised target is not archived.")


def show_ranking():
    st.title("Feature Ranking")
    st.write("Compare the primary 49-feature ranking with the exploratory 50-feature view.")

    primary = ranking.loc[ranking["Feature"] != "Risk_Level"].copy()
    primary["Relative_Association_Share_%"] = (
        primary["Relative_Association_Share_%"]
        / primary["Relative_Association_Share_%"].sum() * 100
    )
    primary = primary.sort_values(
        "Relative_Association_Share_%", ascending=False
    ).reset_index(drop=True)
    primary["Rank"] = np.arange(1, len(primary) + 1)

    tab_primary, tab_all = st.tabs(["Primary ranking â€” 49 features", "Exploratory ranking â€” all 50"])
    display_cols = [c for c in ["Rank", "Feature", "Arabic Translation", "Feature_Type", "Relative_Association_Share_%"] if c in ranking.columns]
    with tab_primary:
        primary_show = primary[display_cols].rename(columns={
            "Feature_Type": "Feature Type",
            "Relative_Association_Share_%": "Relative Association Share (%)",
        })
        st.dataframe(primary_show.round(4), hide_index=True, use_container_width=True, height=650)
        st.download_button(
            "Download primary ranking (49 features)",
            primary_show.to_csv(index=False).encode("utf-8-sig"),
            file_name="primary_feature_ranking_49.csv",
            mime="text/csv",
            key="download_primary_49",
        )
        st.caption("Risk_Level is excluded because its source-generation formula is undocumented. These 49 shares are normalized to 100%.")
    with tab_all:
        all_show = ranking.sort_values("Rank")[display_cols].copy()
        all_show["Source Note"] = np.where(
            all_show["Feature"] == "Risk_Level",
            "Exploratory only â€” source formula undocumented",
            "Synthetic dataset feature"
        )
        all_show = all_show.rename(columns={
            "Feature_Type": "Feature Type",
            "Relative_Association_Share_%": "Relative Association Share (%)",
        })
        st.dataframe(all_show.round(4), hide_index=True, use_container_width=True, height=650)
        st.download_button(
            "Download exploratory ranking (all 50 features)",
            all_show.to_csv(index=False).encode("utf-8-sig"),
            file_name="exploratory_feature_ranking_50.csv",
            mime="text/csv",
            key="download_exploratory_50",
        )
        st.warning("Risk_Level is included for completeness only. Its original generation formula is not documented, and possible overlap with the simulated target design cannot be ruled out.")
    st.caption("Relative association share is a normalized descriptive statistic. It is not causal impact, model feature importance, or a percentage of delays caused.")


def show_feature_explorer():
    st.title("Feature Explorer")
    selected = st.selectbox("Select a feature", app_data.feature_columns, index=0)
    metadata = ranking.loc[ranking["Feature"] == selected].iloc[0]
    glossary_row = app_data.glossary.loc[app_data.glossary["Feature"] == selected]
    arabic = glossary_row.iloc[0]["Arabic Translation"] if not glossary_row.empty else ""
    explanation = glossary_row.iloc[0]["Explanation"] if not glossary_row.empty else ""
    st.markdown(f"**Arabic name:** {arabic}")
    if explanation:
        st.write(explanation)
    if selected == "Risk_Level":
        st.warning("Risk_Level is retained for exploratory analysis only. It exists in the source file, but its original generation formula is undocumented and possible overlap with the simulated target design cannot be ruled out.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Ranking", f"#{int(metadata['Rank'])}")
    m2.metric("Relative Association Share", f"{float(metadata['Relative_Association_Share_%']):.2f}%")
    m3.metric("Feature Type", str(metadata.get("Feature_Type", "")))

    levels = feature_levels.loc[feature_levels["Feature"] == selected].copy()
    if levels.empty:
        st.warning("No feature-level summary is available for this feature.")
        return
    levels = levels.rename(columns={
        "Feature_Level": "Feature Level",
        "Total_Projects": "Projects",
        "Delayed_Projects": "Delayed Projects",
        "Not_Delayed_Projects": "Not Delayed Projects",
        "Delay_Percentage": "Delay Rate (%)",
        "Not_Delayed_Percentage": "Not Delayed Rate (%)",
    })
    st.subheader("Delay Rate by Feature Level")
    chart_data = levels.set_index("Feature Level")[["Delay Rate (%)", "Not Delayed Rate (%)"]]
    st.bar_chart(chart_data, use_container_width=True)
    show_cols = ["Feature Level", "Projects", "Delayed Projects", "Not Delayed Projects", "Delay Rate (%)", "Not Delayed Rate (%)"]
    st.dataframe(levels[show_cols].round(2), hide_index=True, use_container_width=True)
    st.caption("For numerical features, values are grouped into five quantile bins. Percentages are calculated within each level.")


def _numeric_input(feature: str, col, arabic_name: str = "", description: str = ""):
    series = pd.to_numeric(df[feature], errors="coerce").dropna()
    minimum = float(series.min())
    maximum = float(series.max())
    median = float(series.median())
    is_integer = feature in ["Team_Size", "Estimated_Timeline_Months", "Stakeholder_Count", "Past_Similar_Projects", "External_Dependencies_Count", "Historical_Risk_Incidents", "Geographical_Distribution", "Cross_Functional_Dependencies", "Project_Start_Month", "Current_Phase_Duration_Months"]
    if is_integer:
        return col.number_input(
            f"{feature.replace('_', ' ')}  |  {arabic_name}" if arabic_name else feature.replace("_", " "),
            min_value=int(np.floor(minimum)), max_value=int(np.ceil(maximum)),
            value=int(round(median)), step=1,
            help=(f"{description}\nObserved dataset range: {minimum:g} to {maximum:g}" if description else f"Observed dataset range: {minimum:g} to {maximum:g}"),
        )
    decimals = 2 if maximum - minimum < 100 else 0
    step = 0.01 if decimals == 2 else 100.0
    return col.number_input(
        f"{feature.replace('_', ' ')}  |  {arabic_name}" if arabic_name else feature.replace("_", " "),
        min_value=float(minimum), max_value=float(maximum),
        value=float(round(median, decimals)), step=float(step), format="%.2f" if decimals == 2 else "%.0f",
        help=(f"{description}\nObserved dataset range: {minimum:,.2f} to {maximum:,.2f}" if description else f"Observed dataset range: {minimum:,.2f} to {maximum:,.2f}"),
    )


def show_risk_assessment():
    st.title("Project Risk Assessment")
    st.write("Enter a project's characteristics to compare its profile with historical project groups in the dataset.")
    st.warning("This is a Historical Association Risk Index, not a machine-learning prediction or a calibrated probability of delay. It is based on univariate group delay rates from the simulated dataset.")

    use_risk_level = st.checkbox(
        "Include the pre-assessed Risk_Level feature in the index",
        value=False,
        help="Risk_Level is present in the source data, but its original derivation is not fully documented. Leave unchecked unless this rating is independently assigned before reviewing the delay outcome.",
    )
    values: dict = {}
    glossary_lookup = app_data.glossary.set_index("Feature").to_dict(orient="index")
    grouped_features = {
        "Project Profile": ["Project_Type", "Project_Budget_USD", "Project_Start_Month", "Geographical_Distribution", "Funding_Source", "Contract_Type", "Industry_Volatility", "Priority_Level"],
        "Scope, Complexity & Schedule": ["Estimated_Timeline_Months", "Complexity_Score", "External_Dependencies_Count", "Project_Phase", "Current_Phase_Duration_Months", "Schedule_Pressure", "Requirement_Stability", "Change_Request_Frequency", "Organizational_Change_Frequency", "Seasonal_Risk_Factor"],
        "Team & Stakeholders": ["Team_Size", "Team_Experience_Level", "Team_Turnover_Rate", "Communication_Frequency", "Stakeholder_Count", "Stakeholder_Engagement_Level", "Executive_Sponsorship", "Key_Stakeholder_Availability", "Client_Experience_Level", "Project_Manager_Experience", "Team_Colocation", "Cross_Functional_Dependencies"],
        "Resources, Vendors & Delivery": ["Budget_Utilization_Rate", "Resource_Availability", "Vendor_Reliability_Score", "Past_Similar_Projects", "Previous_Delivery_Success_Rate", "Historical_Risk_Incidents", "Resource_Contention_Level", "Market_Volatility"],
        "Technology, Governance & Controls": ["Technical_Debt_Level", "Tech_Environment_Stability", "Technology_Familiarity", "Integration_Complexity", "Regulatory_Compliance_Level", "Data_Security_Requirements", "Documentation_Quality", "Org_Process_Maturity", "Risk_Management_Maturity", "Change_Control_Maturity", "Methodology_Used", "Risk_Level"],
    }

    with st.form("project_risk_form"):
        st.caption("All fields are initialized to typical values from the dataset. Review each field and adjust it to describe the project.")
        for section, features in grouped_features.items():
            features = [f for f in features if f in app_data.feature_columns]
            if not features:
                continue
            with st.expander(section, expanded=(section == "Project Profile")):
                cols = st.columns(2)
                for i, feature in enumerate(features):
                    col = cols[i % 2]
                    feature_info = glossary_lookup.get(feature, {})
                    arabic_name = str(feature_info.get("Arabic Translation", ""))
                    description = str(feature_info.get("Explanation", ""))
                    if feature in app_data.numerical_features:
                        values[feature] = _numeric_input(feature, col, arabic_name, description)
                    else:
                        opts = get_feature_options(df, feature)
                        default = max(opts, key=lambda v: int((df[feature].astype(str) == str(v)).sum())) if opts else ""
                        def format_option(x):
                            if feature == "Project_Start_Month":
                                return f"{int(x)} â€” {pd.Timestamp(2025, int(x), 1).strftime('%B')}"
                            return str(x)
                        values[feature] = col.selectbox(
                            feature.replace("_", " "), opts,
                            index=opts.index(default) if default in opts else 0,
                            format_func=format_option,
                            help=(f"{arabic_name} â€” {description}" if description else arabic_name),
                        )
        submitted = st.form_submit_button("Assess Project Risk", type="primary", use_container_width=True)

    if submitted:
        try:
            score, detail, band = assess_project(values, app_data, include_risk_level=use_risk_level)
            delta = score - base_rate
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Historical Association Risk Index", f"{score:.1f}/100", f"{delta:+.1f} percentage points vs baseline")
            c2.metric("Dataset Baseline Delay Rate", f"{base_rate:.1f}%")
            c3.metric("Relative Assessment Band", band)
            c4.metric("Features Included", f"{len(detail)}/50")
            st.progress(min(max(score / 100, 0.0), 1.0))
            st.subheader("Feature-by-Feature Assessment")
            display_cols = [
                "Feature", "Arabic Translation", "Entered Value", "Matched Historical Group",
                "Historical Projects", "Observed Delay Rate (%)", "Relative Weight (%)",
            ]
            st.dataframe(detail[display_cols].round(2), hide_index=True, use_container_width=True, height=560)
            st.download_button(
                "Download assessment details (CSV)",
                build_assessment_csv(detail),
                file_name="project_historical_risk_assessment.csv",
                mime="text/csv",
            )
            st.info("Interpretation: the index is a weighted summary of historical delay rates for the selected feature groups. It is not an individual project's predicted probability, and relationships may overlap or be confounded. Use it as a discussion aid, not as a contractual or investment decision.")
            if not use_risk_level:
                st.caption("Risk_Level was collected in the form but excluded from the index by default because its source derivation is not fully documented.")
        except Exception as exc:
            st.error("The assessment could not be calculated for the entered values.")
            st.exception(exc)
    else:
        st.info("Adjust the project fields and click **Assess Project Risk** to generate the historical association index.")


def show_data_explorer():
    st.title("Project Data Explorer")
    c1, c2, c3 = st.columns(3)
    project_types = ["All"] + sorted(df["Project_Type"].dropna().unique().tolist())
    risk_levels = ["All"] + sorted(df["Risk_Level"].dropna().unique().tolist())
    with c1:
        selected_type = st.selectbox("Project Type", project_types)
    with c2:
        selected_risk = st.selectbox("Risk Level", risk_levels)
    with c3:
        outcome = st.selectbox("Outcome", ["All", "Delayed", "Not Delayed"])
    filtered = df.copy()
    if selected_type != "All":
        filtered = filtered[filtered["Project_Type"] == selected_type]
    if selected_risk != "All":
        filtered = filtered[filtered["Risk_Level"] == selected_risk]
    if outcome == "Delayed":
        filtered = filtered[filtered[TARGET] == 1]
    elif outcome == "Not Delayed":
        filtered = filtered[filtered[TARGET] == 0]
    st.caption(f"Showing {len(filtered):,} of {len(df):,} projects.")
    st.dataframe(filtered, hide_index=True, use_container_width=True, height=550)
    st.download_button(
        "Download filtered projects (CSV)",
        filtered.to_csv(index=False).encode("utf-8-sig"),
        file_name="filtered_project_dataset.csv",
        mime="text/csv",
    )


def show_methodology():
    st.title("Methodology & Downloads")
    st.subheader("Dataset Scope")
    st.write(f"{len(df):,} projects, {len(app_data.feature_columns)} features, {len(app_data.numerical_features)} numerical and {len(app_data.categorical_features)} categorical.")
    st.write(f"The dataset contains {int(df[TARGET].sum()):,} delayed projects ({base_rate:.1f}%) and {int((df[TARGET] == 0).sum()):,} not-delayed projects.")
    st.subheader("Statistical Methods")
    st.markdown("- **Numerical features:** Point-biserial correlation with the binary `Delayed` outcome.\n- **Categorical features:** Bias-corrected CramÃ©r's V for association strength.\n- **Multiple testing:** Benjaminiâ€“Hochberg false-discovery-rate adjustment.\n- **Feature-level rates:** delay and on-time percentages calculated within each category or numerical quantile bin.")
    st.subheader("Important Limitations")
    st.markdown("- This is a descriptive/statistical project; no trained machine-learning model is included.\n- The dataset is synthetic. The revised 40% delay target was created using a composite score from selected risk indicators plus random noise; the exact feature list used in that score is not archived. All observed associations therefore describe this simulation design, not measured industry relationships.\n- Risk_Level exists in the original feature file and is not created from Delayed by the merge code. However, its original source-generation formula is undocumented, and possible overlap with the revised target design cannot be ruled out. It is excluded from the primary 49-feature ranking and from the default risk index, but shown separately in the exploratory 50-feature view.\n- Relative association share is a normalized ranking statistic. It is not the percentage of delay caused by a feature, a causal contribution, or machine-learning feature importance.\n- The Project Risk Assessment is a historical association index, not an individual probability or calibrated prediction.\n- Several fields describe conditions during project execution, so this tool is not a validated project-start forecasting system.")
    st.subheader("Download Project Reports")
    if RESULTS_PATH.exists():
        st.download_button(
            "Download consolidated Excel results",
            RESULTS_PATH.read_bytes(),
            file_name="FINAL_PROJECT_RESULTS.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    summary_path = Path(__file__).resolve().parent.parent / "reports" / "FINAL_RESULTS_AR.md"
    if summary_path.exists():
        st.download_button(
            "Download Arabic executive summary",
            summary_path.read_bytes(),
            file_name="FINAL_RESULTS_AR.md",
            mime="text/markdown",
        )


if page == "Executive Dashboard":
    show_overview()
elif page == "Feature Ranking":
    show_ranking()
elif page == "Feature Explorer":
    show_feature_explorer()
elif page == "Project Risk Assessment":
    show_risk_assessment()
elif page == "Project Data Explorer":
    show_data_explorer()
else:
    show_methodology()

st.sidebar.divider()
st.sidebar.caption("Statistical analysis â€¢ Simulated dataset â€¢ No trained ML model")

