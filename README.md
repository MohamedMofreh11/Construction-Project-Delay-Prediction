# Construction Project Delay Prediction — 50 Features

An exploratory data analysis and statistical study of construction project delays using 4,000 simulated project records and 50 predictor features.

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

**Note:** Statistical association and normalized shares do not represent causal effects or actual percentage changes in delay probability.

## Visual Reports

The repository includes charts covering:

- Target variable distribution.
- Delay rate by risk level.
- Top 15 features by statistical association strength.

Additional results and explanations are available in the `reports/` directory.

## Getting Started

### Requirements

- Python 3.10 or later
- Jupyter Notebook
- Libraries listed in `requirements.txt`

### Installation

Clone the repository:

```bash
git clone https://github.com/MohamedMofreh11/Construction-Project-Delay-Prediction.git
```

Navigate to the project directory:

```bash
cd Construction-Project-Delay-Prediction
```

Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

### Run the Analysis

Run the complete statistical analysis using the Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
notebooks/01_Final_Statistical_Analysis_50_Features.ipynb
```

Run the notebook cells sequentially.

## Important Limitations

- The dataset is synthetic and does not represent actual construction project records.
- Statistical association does not establish causation.
- Feature importance should not be interpreted as proof that a factor directly causes project delays.
- Some features may describe conditions observed during project execution rather than at project initiation.
- Independent validation using real construction project data is required before practical deployment.

## Author

**Mohamed Mofreh**

Civil Engineer | Machine Learning Enthusiast

GitHub: [MohamedMofreh11](https://github.com/MohamedMofreh11)

---

*This project was developed as a machine learning and statistical analysis study focused on construction project delay prediction.*

