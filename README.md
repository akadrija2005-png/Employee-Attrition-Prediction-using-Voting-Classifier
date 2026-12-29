# 💜 Employee Attrition Prediction using Voting Classifier

**Author:** Adrija Kundu
**Course:** 5th Semester, Computer Science and Engineering (CSE)

---

## Introduction
Employee attrition means employees leaving an organisation. It costs money to recruit and train replacements, and experience is lost. This project uses machine learning to estimate which employees are likely to leave, so that HR can support them early.

## Problem Statement
Predict the target `Attrition` (Yes = left, No = stayed) from demographic, job, pay, satisfaction and tenure details. This is a **supervised binary classification** problem with **imbalanced classes**: only 16.1% of employees left.

## Objectives
- Perform in-depth exploratory data analysis (EDA).
- Build Hard, Weighted Soft and Simple Soft Voting classifiers.
- Compare them with the individual models and a Logistic Regression baseline.
- Avoid data leakage and tune the decision threshold.
- Turn the results into practical HR suggestions.

## 📂 Repository Structure
```text
employee-attrition-voting-classifier/
│
├── Employee_Attrition_Voting_Classifier_Adrija_Kundu.ipynb   # Analysis, models, graphs, interpretations
├── HR_Employee_Attrition.csv                                 # Dataset
├── README.md                                                 # Project documentation
└── requirements.txt                                          # Python dependencies
```

## 📊 Dataset
| Property | Value |
|---|---|
| File | `HR_Employee_Attrition.csv` |
| Source | IBM HR Analytics sample data (fictional) |
| Rows | 1,470 |
| Columns | 35 (34 attributes and 1 target) |
| Missing values | None |
| Duplicate rows | None |
| Class balance | 1,233 stayed, 237 left |

| Group | Columns |
|---|---|
| Profile | Age, Gender, MaritalStatus, Education, EducationField, DistanceFromHome |
| Job | Department, JobRole, JobLevel, JobInvolvement, OverTime, BusinessTravel |
| Experience | TotalWorkingYears, NumCompaniesWorked, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager, TrainingTimesLastYear |
| Satisfaction | EnvironmentSatisfaction, JobSatisfaction, RelationshipSatisfaction, WorkLifeBalance |
| Pay and performance | MonthlyIncome, DailyRate, HourlyRate, MonthlyRate, PercentSalaryHike, PerformanceRating, StockOptionLevel |
| Removed before modelling | EmployeeCount, EmployeeNumber, StandardHours, Over18 |
| Target | Attrition |

**Engineered features:** `IncomePerJobLevel`, `TenureRatio`, `PromotionGap`, `SatisfactionScore`, `CompaniesPerYear`, `YoungOverTime`.

## 🔄 Workflow
```mermaid
flowchart TD
    A[Load dataset] --> B[Data quality checks]
    B --> C[Exploratory data analysis]
    C --> D[Drop static columns and engineer features]
    D --> E[Stratified train-test split, 75/25]
    E --> F[Encode and scale]
    F --> G[SMOTE inside each training fold]
    G --> H[Tune RF, GB, XGBoost and Logistic Regression]
    H --> I[Hard voting]
    H --> J[Weighted soft voting]
    H --> K[Simple soft voting]
    I --> L[Compare models]
    J --> L
    K --> L
    L --> M[Tune decision threshold]
    M --> N[Feature importance, risk tiers, fairness check]
    N --> O[Conclusions and recommendations]
```

Encoding, scaling and SMOTE sit inside one pipeline, so they learn only from training data. This prevents data leakage.

## Notebook Structure
| Section | Content |
|---|---|
| Start | Introduction, problem statement, notebook structure |
| 1 | Libraries and graph theme (lavender, yellow, purple, violet) |
| 2 | Dataset import and quality checks |
| 3 | EDA: distributions, category rates, interactions, correlation, statistical tests, risk segments |
| 4 | Feature engineering, preprocessing, leakage and imbalance experiments |
| 5 | Hyperparameter tuning |
| 6 | Hard, weighted soft and simple soft voting |
| 7 | Model comparison, ROC and Precision-Recall curves |
| 8 | Decision threshold tuning |
| 9 | Permutation feature importance |
| 10 | Risk tiers and fairness check |
| 11 | Conclusion and recommendations |

## 🤖 Models Used
| Model | Role |
|---|---|
| Random Forest | Base model (many independent trees) |
| Gradient Boosting | Base model (trees correct earlier errors) |
| XGBoost | Base model (regularised boosting) |
| Logistic Regression | Baseline for comparison |
| Hard Voting | Majority of predicted classes |
| Simple Soft Voting | Equal average of probabilities |
| Weighted Soft Voting | Weighted average, RF:GB:XGB = 1:1:3 |

**Cross-validated ROC-AUC (training data):** XGBoost 0.839, Logistic Regression 0.835, Gradient Boosting 0.829, Random Forest 0.825.

**Evaluation metrics**
- **Precision:** of those flagged, how many actually left.
- **Recall:** of those who left, how many were flagged.
- **F1-score:** balance of precision and recall.
- **ROC-AUC:** how well leavers are ranked above stayers.

## 🚀 Installation and Usage
**Local**
```bash
pip install -r requirements.txt
jupyter notebook Employee_Attrition_Voting_Classifier_Adrija_Kundu.ipynb
```
Keep the CSV in the same folder, then choose **Run All**.

**Google Colab**
1. Upload the notebook.
2. Upload `HR_Employee_Attrition.csv` to the session files.
3. Choose **Runtime → Run all**.

## 📈 Results
Test set: 368 employees, of whom 59 left.

| Model | Threshold | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Hard Voting | Majority | 0.77 | 0.34 | 0.47 | Not available |
| Simple Soft Voting | 0.50 | 0.75 | 0.36 | 0.48 | 0.824 |
| Weighted Soft Voting | 0.50 | 0.69 | 0.34 | 0.45 | 0.822 |
| **Weighted Soft Voting (final)** | **0.42** | **0.65** | **0.44** | **0.53** | **0.822** |

**Final model confusion matrix**
| | Predicted stayed | Predicted left |
|---|---|---|
| **Actually stayed** | 295 | 14 |
| **Actually left** | 33 | 26 |

- The final model was selected by training cross-validation, not by test scores.
- Differences between the ensembles are small.
- Lowering the threshold catches more leavers but adds false alarms.

## 💡 Key Insights
- Overtime: **30.5%** attrition, compared with 10.4% without it.
- First year or less at the company: **34.9%** attrition.
- Job level 1 with overtime: **52.6%** attrition.
- Sales Representatives have the highest attrition by role (**39.8%**).
- The lowest-paid fifth has 31.3% attrition, compared with 9.2% for the top fifth.
- The top 15% predicted risk tier had **53.6%** actual attrition.
- Applying SMOTE before cross-validation inflated ROC-AUC from 0.819 to 0.984.

## Recommendations
1. Review overtime, especially for junior staff.
2. Improve onboarding and mentoring in the first year.
3. Review pay and career progression at Job Level 1.
4. Follow up on low satisfaction scores.
5. Review travel load for frequent travellers.

## ⚠️ Limitations and Future Work
**Limitations**
- The dataset is small and fictional, so results may not apply to a real company.
- The patterns are associations, not proven causes.
- Recall differs between groups (women 0.61, men 0.37), so fairness needs monitoring.
- Predictions should only be used to support employees, never to penalise them.

**Future work**
- Probability calibration and nested cross-validation.
- CatBoost or stacking ensembles.
- SHAP explanations for individual employees.
- Time-based data for survival analysis.

---
**Made by Adrija Kundu** | 5th Semester, CSE 💜
