# readmission-risk-fair

Predicting 30-day hospital readmission for diabetic patients, then auditing the model for fairness across race, gender and age, and documenting it in a model card.

> Work in progress. Day 3 of 4: fairness audit.

## Why
Readmission risk scores are used to target discharge support. If a score works worse for some groups, those patients get less help. This project measures that gap and reports it openly.

## Data
UCI [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296) (Strack et al., 2014). About 100k inpatient encounters. Licence CC BY 4.0. The data downloads automatically on first run.

## Plan
| Day | Work |
|---|---|
| 1 | Clean data, EDA, readmission base rates by group |
| 2 | Baseline models with a patient-level split, calibration |
| 3 | Fairness audit (Fairlearn), threshold mitigation, trade-offs |
| 4 | Model card, final charts, README |

## Run
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
jupyter notebook notebooks/01_data_eda.ipynb
```

## Structure
```
src/data.py              cleaning rules, shared by all notebooks
src/features.py          feature lists and patient-level split
notebooks/01_data_eda.ipynb
notebooks/02_baseline_models.ipynb
notebooks/03_fairness_audit.ipynb
reports/                 metrics and predictions used by the audit
reports/figures/         saved charts
```

## Limitation
US hospital data from 1999–2008. This is a demonstration of a fairness audit method, not a model for clinical use in the NHS.
