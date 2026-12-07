# readmission-risk-fair

**Does a hospital readmission risk score work equally well for every patient?**

This project builds a 30-day readmission model for diabetic inpatients, then audits it for fairness by race, gender and age. It tests a fix and documents everything in a [model card](MODEL_CARD.md).

![True positive rate by group](reports/figures/03_tpr_by_group.png)

## Key findings

- **The model works as expected for this data.** Test ROC-AUC is 0.674 and PR-AUC is 0.237 (base rate 11.4%). Flagging the top 20% catches 39% of readmissions, and calibration is good.
- **Race and gender: no meaningful gap.** Caucasian and African American patients have almost the same true positive rate (39.6% vs 39.8%).
- **Age: a clear gap.** The model catches **57%** of readmitted under-40s but only **33%** of readmitted over-80s. The cause is weak ranking for older patients (AUC 0.60 vs 0.78).
- **Threshold mitigation only partly helps.** The gap fell from 24.8 to 19.5 points, mostly by lowering performance for younger patients. The real fix is better features for older patients, such as frailty and comorbidity.

## Why this matters

Readmission scores are used to decide who gets extra support after discharge. If a score misses at-risk patients in one group, that group gets less help. Checking this **before** deployment is part of safe and fair AI in healthcare.

## Data

UCI [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296) (Strack et al., 2014). 101,766 encounters from 130 US hospitals. Licence CC BY 4.0. It downloads automatically on the first run.

## Method

| Step | Notebook | What it does |
|---|---|---|
| 1 | `01_data_eda` | Cleans the data. Shows readmission rates by group before modelling |
| 2 | `02_baseline_models` | Patient-level 60/20/20 split. Logistic regression vs gradient boosting, with and without age. Calibration and feature importance |
| 3 | `03_fairness_audit` | TPR, FPR, precision, AUC and calibration by group with 95% CIs (Fairlearn). Tests age-specific thresholds |
| 4 | [`MODEL_CARD.md`](MODEL_CARD.md) | Intended use, results, fairness findings, risks and recommendations |

**Design choices**
- Split **by patient**, so no one appears in both train and test.
- Race and gender are **audit columns only**, never model inputs.
- The **true positive rate** is the main fairness metric. Missing an at-risk patient is the main harm.
- Groups with fewer than 100 readmitted patients are shown but not judged.

## Results

| | |
|---|---|
| ![Calibration and deciles](reports/figures/02_calibration_deciles.png) | ![Mitigation](reports/figures/03_mitigation.png) |

Full tables are in `reports/` and the [model card](MODEL_CARD.md).

## Run it

```bash
git clone https://github.com/HuzaifaAslam-coder/readmission-risk-fair.git
cd readmission-risk-fair
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order: 01, 02, 03.

## Project structure

```
src/data.py                  cleaning rules
src/features.py              feature lists and patient-level split
notebooks/01_data_eda.ipynb
notebooks/02_baseline_models.ipynb
notebooks/03_fairness_audit.ipynb
reports/                     metrics, predictions, audit tables
reports/figures/             charts
MODEL_CARD.md
```

## Limitations

US hospital data from 1999–2008, diabetic patients only. This is a demonstration of an audit method, **not a model for clinical use**. See the [model card](MODEL_CARD.md) for full caveats.

## Author

Huzaifa Aslam · MSc Data Science, University of Chester · [GitHub](https://github.com/HuzaifaAslam-coder)

## Licence

Code: MIT. Data: CC BY 4.0 (UCI Machine Learning Repository).
