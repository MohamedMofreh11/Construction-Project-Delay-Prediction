# Dataset Revision — Lower-Delay Scenario (Synthetic)

## Important interpretation
This is a **recalibrated synthetic scenario**, not a replacement for measured company/project records and not a claim that 40% is the true industry-wide delay rate. The original project files explicitly describe the data as simulated.

## Before and after
- Original merged dataset: 4,000 projects; 2,448 delayed (61.2%); 1,552 not delayed (38.8%).
- Revised scenario: 4,000 projects; 1,600 delayed (40.0%); 2,400 not delayed (60.0%).
- Target definition is unchanged: `Delayed = 1` exactly when `Schedule_Delay > 0`.
- `Schedule_Delay = Actual_Duration_Months - Estimated_Timeline_Months` is validated for all 4,000 records.

## What changed
The 50 project input features in `project_risk_raw_dataset.csv` were **not modified**. This preserves the original project descriptions and avoids inventing new team sizes, budgets, risk values, or project characteristics without a real source.

The outcome workbook `data/raw/project_delay_cost_overrun_summary_final.csv.xlsx` was recalibrated:
- `Actual_Duration_Months` and `Schedule_Delay` were adjusted consistently.
- `Actual_Cost` and `Cost_Overrun` were recalibrated to a moderate cost scenario.
- `Estimated_Timeline_Months` and `Planned_Budget` were preserved.
- `merged_dataset.csv` was rebuilt from the unchanged risk inputs plus the revised target.

## Recalibration method
- A transparent composite risk score was calculated from selected numeric risk indicators and categorical project-management maturity/experience indicators.
- Random noise was added so the revised labels are not a deterministic translation of the risk score.
- The highest-risk 40% of projects were assigned positive schedule overruns. The remaining 60% were assigned on-time or early completion.
- Delays were generated as a right-skewed distribution: most overruns are modest, with fewer longer overruns.
- Cost outcomes were separately calibrated to 55% over-budget and 45% under-budget, with bounded moderate deviations.
- Random seeds: 20261201 (risk-score noise) and 20261202 (duration/cost outcomes).

This procedure deliberately creates a learnable relationship between the existing risk factors and the target. Consequently, model performance on this revised synthetic dataset measures how well the model learns this simulation design; it is **not** evidence of real-world predictive accuracy.

## Revised outcome profile
- Schedule delay: mean 0.53 months; median 0 months across all projects.
- Among delayed projects, median schedule overrun is 13.3% of planned duration; 90th percentile is 22.7%.
- Schedule delay range: -6 to 12 months.
- Cost overrun: 55.0% of projects exceed planned budget in this scenario; mean cost deviation is 3.62% of planned budget.

## Files
- `data/raw/project_risk_raw_dataset.csv`: unchanged source features (50 predictors + Project_ID).
- `data/raw/project_delay_cost_overrun_summary_final.csv.xlsx`: revised outcomes in the original workbook layout, compatible with the existing `src/merge_data.py`.
- `data/processed/merged_dataset.csv`: revised 4,000 x 52 dataset.
- `data/processed/project_delay_cost_overrun_summary_revised.csv`: parsed copy of the outcome table.
- `data/processed/delay_rate_by_project_type.csv`: group-level delay rates in this scenario.
- `data/processed/delay_rate_by_risk_level.csv`: group-level delay rates in this scenario.

## Important modeling caution
The 50-feature set contains fields that may be measured during project execution (for example, current phase duration, budget utilization, schedule pressure, communication/change frequencies, and resource availability). If the intended prediction is at project initiation, only features demonstrably available at that time should be retained. Otherwise, frame the task as an in-progress project risk assessment.
