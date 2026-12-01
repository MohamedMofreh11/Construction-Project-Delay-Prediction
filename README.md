# Construction Project Delay Prediction — 50 Features

An exploratory data analysis and statistical study of construction project delays using 4,000 simulated project records and 50 predictor features.

[![Launch Web Application](https://img.shields.io/badge/Launch-Web%20Application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://construction-project-delay-prediction.streamlit.app/)

[![Open Jupyter Notebook](https://img.shields.io/badge/Open-Jupyter%20Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://github.com/MohamedMofreh11/Construction-Project-Delay-Prediction/blob/main/notebooks/01_Final_Statistical_Analysis_50_Features.ipynb)

[![Main Dataset](https://img.shields.io/badge/Main-Dataset-0077B5?style=for-the-badge)](https://data.mendeley.com/datasets/2p5sz57wh2/2)

## Project Overview

This project investigates the relationship between construction project characteristics and schedule delays.

The analysis covers **4,000 projects** and examines **50 features**, excluding `Project_ID`, which is retained only as a unique record identifier.

The project aims to:
- Explore the distribution of delayed and non-delayed projects.
- Analyze the relationship between all 50 features and project delays.
- Measure statistical association strength.
- Compare the relative importance of different project factors.
- Identify patterns that may help understand construction project delay risks.

## Dataset Summary

| Item | Description |
|---|---|
| Total Projects | 4,000 |
| Predictor Features | 50 |
| Target Variable | `Delayed` |
| Delayed Projects | 1,600 (40%) |
| Not Delayed Projects | 2,400 (60%) |
| Project ID | Excluded from feature analysis |

> **Important — Synthetic Dataset:** The dataset consists of simulated project records. The 40% delay distribution is a designed scenario, not a verified industry-wide delay rate. Results should be interpreted as an educational and analytical demonstration, not as proven real-world relationships.

## Project Structure

```text
Construction-Project-Delay-Prediction/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── metadata/
│
├── notebooks/
│   └── 01_Final_Statistical_Analysis_50_Features.ipynb
│
├── reports/
│   ├── FINAL_RESULTS_AR.md
│   ├── analysis_manifest.json
│   └── charts/
│
├── src/
│   ├── analysis.py
│   ├── glossary.py
│   ├── merge_data.py
│   └── run_analysis.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Key Analysis Components

### 1. Dataset Preparation
- Combining the original project datasets.
- Validating project identifiers and records.
- Preparing the final dataset for statistical analysis.
- Checking the 4,000-project dataset and its target distribution.

### 2. Feature-Level Delay Analysis
- Analyzing all 50 features.
- Comparing delayed and non-delayed project counts.
- Calculating delay rates across feature categories and numerical ranges.
- Presenting the results in consolidated tables.

### 3. Statistical Association Analysis
- Point-Biserial Correlation for numerical features.
- Bias-Corrected Cramér's V for categorical features.
- Statistical significance testing and False Discovery Rate adjustment.

### 4. Feature Ranking
- Comparing the statistical association strength of project features.
- Calculating normalized association shares.
- Providing an exploratory ranking of all 50 features and a primary ranking excluding `Risk_Level`.

**Note:** Statistical association and normalized
