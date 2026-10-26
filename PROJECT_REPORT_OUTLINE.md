# Project Report Outline — Student Performance Prediction Using Machine Learning

Suggested length: 12–18 pages. Every number in the report should be copied from
`reports/model_comparison.csv` or the executed notebook. Do not type in numbers
from memory.

---

**Title page:** project title, your name, roll number, branch (B.Tech CSE – AI/ML), semester, guide name, institute, date.

**Certificate / Declaration / Acknowledgement:** use your college's format.

**Abstract (150–200 words):** problem, dataset (UCI, 649 → cleaned rows), four models, 5-fold CV, best model with its test RMSE / R², and the Streamlit app.

---

## 1. Introduction
1.1 Background: why predicting student performance helps (early support for students at risk).
1.2 Problem statement: regression, predicting final grade G3 (0–20).
1.3 Objectives: the list from the README.
1.4 Scope and limitations (one paragraph).

## 2. Literature / Background (short)
2.1 Educational data mining in brief.
2.2 The original dataset paper: Cortez & Silva (2008), with its citation.
2.3 Short theory of the four algorithms: Linear Regression, Decision Tree, Random Forest (bagging), Gradient Boosting (boosting).

## 3. Dataset
3.1 Source, licence (CC BY 4.0), collection context (two Portuguese schools, 2005–06).
3.2 Feature table: the 12 features used, with type and range (copy from the README).
3.3 Target variable G3 and its distribution (Fig. 01).
3.4 Data quality: missing values, duplicates, the 15 students with G3 = 0, and why they were removed.

## 4. Exploratory Data Analysis
4.1 Correlation heatmap (Fig. 02) and what it shows.
4.2 G1/G2 vs G3 (Fig. 03).
4.3 Study time, failures, higher-education goal (Fig. 04).
4.4 Absences (Fig. 05).
4.5 Key EDA findings (3–5 bullet points).

## 5. Methodology
5.1 Workflow diagram: Load → Clean → EDA → Split → Pipeline (impute + scale + encode) → 5-fold CV → Test → Select → Save → App.
5.2 Train/test split (80/20, random_state = 42).
5.3 Preprocessing pipeline and **how data leakage is prevented**.
5.4 Cross-validation: KFold(5, shuffle, random_state = 42) on the training set only.
5.5 Evaluation metrics: MAE, MSE, RMSE, R² (formula plus a plain-language explanation).
5.6 Model-selection rule: lowest mean CV RMSE, with the test set used only for the final check.

## 6. Results
6.1 Comparison table (from `reports/model_comparison.csv`).
6.2 Charts: Fig. 06 (test metrics) and Fig. 07 (CV box plot).
6.3 Discussion: which model wins and by how much compared with the fold-to-fold spread.

## 7. Overfitting and Underfitting Analysis
7.1 Definitions and how to detect them (train vs CV vs test error).
7.2 Fig. 08 and the "Fit diagnosis" column.
7.3 Decision-tree depth experiment (Fig. 10).
7.4 Suggested improvements.

## 8. Final Model
8.1 Chosen model and justification.
8.2 Feature importance (Fig. 11) and interpretation.
8.3 Actual vs predicted and residuals (Fig. 09).
8.4 Advantages, limitations and how it could be improved.

## 9. Web Application
9.1 Streamlit architecture (the saved joblib model is loaded once and cached).
9.2 Screenshots: the empty form, a prediction, and a validation error.
9.3 Input validation and the disclaimer.

## 10. Conclusion and Future Work

## References
- Cortez, P., & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance.* Proc. 5th FUture BUsiness TEChnology Conference (FUBUTEC 2008), pp. 5–12.
- UCI Machine Learning Repository: Student Performance dataset. https://doi.org/10.24432/C5TG7T
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12, 2825–2830.
- Streamlit documentation: https://docs.streamlit.io

## Appendix
- A. Folder structure
- B. Key code excerpts (pipeline, CV loop)
- C. Commands to reproduce the results
