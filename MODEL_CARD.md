# Model card: 30-day readmission risk (readmission-risk-fair)

Format based on Mitchell et al. (2019), *Model Cards for Model Reporting*.

> **Status:** portfolio and research demonstration. **Not for clinical use.** It has not been validated on NHS data and has no clinical safety assessment.

---

## 1. Model details

| | |
|---|---|
| Developer | Huzaifa Aslam |
| Date | December 2026 |
| Version | 1.0 |
| Model type | Gradient boosted trees (scikit-learn `HistGradientBoostingClassifier`) |
| Settings | learning rate 0.05, up to 300 iterations with early stopping, 31 leaf nodes, L2 = 1.0 |
| Output | Probability of readmission within 30 days of discharge |
| Decision rule | Flag the top ~20% highest-risk patients (score ≥ 0.1538, set on validation) |
| Code | `notebooks/02_baseline_models.ipynb`, `src/` |
| Licence | Code: MIT. Data: CC BY 4.0 |

**Inputs (43 features):** length of stay, lab tests, procedures, medicines, prior outpatient, emergency and inpatient visits, number of diagnoses, admission type and source, discharge destination, specialty, glucose and HbA1c results, diagnosis groups (ICD-9 chapters), and 23 diabetes medicine fields.

**Not used as inputs:** race, gender and age. Age was tested and added only 0.0015 PR-AUC on validation, so the simpler model without it was kept.

## 2. Intended use

- **Primary use:** show how to build, evaluate and **audit** a readmission risk score for fairness before it is used.
- **Intended users:** data scientists, clinical informatics teams and reviewers learning audit methods.
- **Example setting:** a discharge team with capacity to support about 1 in 5 patients uses the score to prioritise follow-up calls or community referrals.

## 3. Out-of-scope uses

- Any real clinical decision about real patients.
- Use in the NHS or any setting outside US hospitals from 1999–2008 without retraining and local validation.
- Denying care, insurance, or resources to any patient.
- Use as a performance measure for hospitals or clinicians.

## 4. Data

| | |
|---|---|
| Source | UCI *Diabetes 130-US Hospitals for Years 1999–2008* (Strack et al., 2014) |
| Size | 101,766 encounters → **99,340** after cleaning (69,987 patients) |
| Removed | Patients who died or went to hospice (cannot be readmitted); 3 rows with invalid gender |
| Dropped columns | `weight` (~97% missing), `payer_code` (~40% missing, not clinical) |
| Target | Readmitted within 30 days: **11.4%** |
| Split | 60 / 20 / 20 **by patient** (41,991 / 13,998 / 13,998 patients). No patient is in more than one set |

## 5. Performance (test set, 19,773 encounters)

| Metric | Value |
|---|---|
| ROC-AUC | **0.674** |
| PR-AUC | **0.237** (base rate 0.114) |
| Brier score | 0.095 |
| Recall at top 20% | **39.4%** of readmissions caught |
| Precision at top 20% | 23.1% (double the base rate) |
| Calibration | Close to the diagonal across the whole risk range |

Readmission rises steadily from about 4% in the lowest risk decile to about 27% in the highest. These results are in line with published work on this dataset (ROC-AUC about 0.65–0.70).

**Top drivers** (permutation importance): prior inpatient visits, discharge destination, primary diagnosis group.

## 6. Fairness audit

Audited by **race, gender and age group** on the test set. The main metric is the **true positive rate (TPR)**: the share of patients who were readmitted that the model flagged. A low TPR means that group's at-risk patients miss out on support.

Groups with fewer than 100 readmitted patients (Unknown, Hispanic, Other, Asian) are reported but **not judged**. Their 95% confidence intervals are too wide (about ±15 points or more).

### 6.1 Results by group

| Group | n | Readmit rate | Flagged | TPR (95% CI) | FPR | AUC |
|---|---|---|---|---|---|---|
| **Race** | | | | | | |
| Caucasian | 14,813 | 11.7% | 19.3% | 39.6% (37.4–42.0) | 16.6% | 0.673 |
| African American | 3,697 | 10.8% | 21.5% | 39.8% (35.2–44.7) | 19.3% | 0.664 |
| Unknown* | 447 | 7.2% | 12.3% | 31.2% (18.0–48.6) | 10.8% | 0.695 |
| Hispanic* | 398 | 9.0% | 18.3% | 44.4% (29.5–60.4) | 15.7% | 0.741 |
| Other* | 302 | 10.3% | 13.9% | 32.3% (18.6–49.9) | 11.8% | 0.709 |
| Asian* | 116 | 8.6% | 13.8% | 20.0% (5.7–51.0) | 13.2% | 0.601 |
| **Gender** | | | | | | |
| Female | 10,726 | 11.4% | 20.3% | 40.5% (37.8–43.2) | 17.7% | 0.682 |
| Male | 9,047 | 11.2% | 18.4% | 38.2% (35.3–41.2) | 15.9% | 0.665 |
| **Age** | | | | | | |
| <40 | 1,289 | 12.2% | 20.7% | **57.3%** (49.5–64.8) | 15.6% | **0.777** |
| 40–59 | 5,376 | 10.4% | 17.2% | 42.9% (38.8–47.0) | 14.2% | 0.707 |
| 60–79 | 9,277 | 11.4% | 19.5% | 38.0% (35.1–41.0) | 17.1% | 0.662 |
| 80+ | 3,831 | 12.2% | 21.8% | **32.5%** (28.5–36.9) | **20.3%** | **0.601** |

\* Fewer than 100 readmitted patients. Shown for transparency, not judged.

### 6.2 Findings

1. **Race: no meaningful TPR gap** between Caucasian (39.6%) and African American (39.8%) patients. African American patients are flagged slightly more often and have a higher false positive rate (19.3% vs 16.6%), because the model slightly over-predicts their risk (11.5% predicted vs 10.8% observed).
2. **Gender: no concern.** The TPR gap is 2.3 points (ratio 0.94).
3. **Age: a clear gap.** The model catches 57% of readmitted under-40s but only 33% of readmitted over-80s. The confidence intervals do not overlap, and the ratio of 0.57 fails the four-fifths rule.
4. **Why the age gap happens.** Over-80s are flagged **most** often and have the **highest** false positive rate, yet the lowest TPR. The cause is not the threshold. The model **ranks older patients poorly** (AUC 0.60 vs 0.78 for under-40s). It cannot tell which older patients will come back.

### 6.3 Mitigation tested

Age-specific thresholds were set on validation to equalise TPR, then checked on test.

| | Single threshold | Age thresholds | Change |
|---|---|---|---|
| Flagged share | 19.4% | 19.2% | −0.3 pts |
| Recall | 39.4% | 39.3% | −0.1 pts |
| Precision | 23.1% | 23.3% | +0.2 pts |
| TPR gap (age) | 24.8 pts | 19.5 pts | **−5.3 pts** |
| FPR gap (age) | 6.1 pts | 8.6 pts | +2.5 pts |

**The gap narrowed but did not close.** Most of the gain came from **lowering** TPR for under-40s (57% → 51%), not from raising it for over-80s (32.5% → 31.5%). This is "levelling down", and it does not help the group that was missing out. The false positive gap also grew. Threshold changes **cannot fix weak ranking**. **Age-specific thresholds are not recommended** as the fix.

Race was **not** used for mitigation, by design. Treating patients differently by race would be very hard to justify under the Equality Act 2010, and no meaningful race gap was found among the large groups. Age is also a protected characteristic, but age-based differences can be lawful if they are a proportionate way to reach a legitimate aim. Any age-specific rule would still need a documented justification.

## 7. Ethical considerations

- **Harm from missed patients.** Older patients at real risk are under-flagged. If this score were used to allocate discharge support, older patients could receive less help than they need.
- **Harm from false alarms.** Over-flagging (older and African American patients) uses up limited capacity and could label patients as "high risk" without reason.
- **Missing race data.** Patients with unknown race have a lower recorded readmission rate (7.2%). This may reflect how and where data was recorded, not real differences in health.
- **Readmission is an imperfect target.** It depends on access to care, social support and hospital practice, not only on health. Readmissions to other hospitals are not captured.
- **No patient involvement.** No patients or clinicians were consulted in this project. A real deployment would need both.

## 8. Caveats and recommendations

**Caveats**
- US data from 1999–2008, diabetic inpatients only. Coding (ICD-9), care pathways and populations differ from the NHS today.
- Single train/test split. Results for small groups are uncertain.
- Encounter-level data. No frailty, social care, deprivation or comorbidity index.

**Recommendations before any real use**
1. **Improve the model for older patients:** add frailty measures (e.g. the Electronic Frailty Index), comorbidity scores (Charlson), care home status and social support. Then re-audit.
2. **Retrain and validate on local NHS data**, e.g. Hospital Episode Statistics or trust EPR data, with an index of deprivation (IMD) added as an audit attribute.
3. **Monitor TPR, FPR and calibration by age, sex and ethnicity after deployment**, with an agreed alert threshold (e.g. a TPR ratio below 0.8).
4. **Follow NHS clinical safety standards** DCB0129 and DCB0160, and complete an equality impact assessment.
5. **Keep a human in the loop.** The score should support, not replace, clinical judgement at discharge.

## 9. References

- Strack, B. et al. (2014). Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records. *BioMed Research International*.
- Mitchell, M. et al. (2019). Model cards for model reporting. *Proceedings of FAT\* 2019*.
- Fairlearn: https://fairlearn.org
