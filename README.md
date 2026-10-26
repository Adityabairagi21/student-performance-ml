# Student Performance Prediction Using Machine Learning

*Machine Learning Application & Model Evaluation, college ML internship assignment*

**Author:** Aaditya Bairagi (Roll No. 0834AL241001), B.Tech CSE (AI/ML), Sushila Devi Bansal College of Engineering, Indore

This project predicts a secondary-school student's **final grade (0–20)** from earlier grades,
study time, absences, past failures and a few background factors. It trains and compares four
regression models with 5-fold cross-validation and a held-out test set, checks for overfitting,
and serves the best model through a **Streamlit** web app.

> **Real data, real results.** The project uses the public UCI *Student Performance* dataset.
> No synthetic data is used. Every number below comes from running `src/train_model.py`
> (`random_state = 42`), and re-running it reproduces the same values.

**Final report:** [`final_report/Student_Performance_Prediction_Report.pdf`](final_report/Student_Performance_Prediction_Report.pdf)
(editable versions: `.docx` and `.md` in the same folder).

![App screenshot](reports/screenshots/app_result.png)

---

## 1. Problem statement
Given information about a student that is available **before the final exam** (period-1 and
period-2 grades, study habits, attendance, background), predict their final grade **G3**.
The target is a continuous number, so this is a **supervised regression** problem.
An early estimate can help teachers spot students who may need support.

## 2. Objectives
1. Load, clean and explore a real student-performance dataset.
2. Build a leakage-free preprocessing + modelling pipeline.
3. Train **Linear Regression, Decision Tree, Random Forest and Gradient Boosting** regressors.
4. Compare them with **5-fold cross-validation** and a **held-out test set** using MAE, MSE, RMSE and R².
5. Analyse **overfitting / underfitting** by comparing training, validation and test error.
6. Select the final model from the evidence and save it with `joblib`.
7. Deploy it in a simple **Streamlit** app with input validation and a disclaimer.

## 3. Dataset

| | |
|---|---|
| **Name** | Student Performance (Cortez & Silva, 2008) |
| **Source** | UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/320/student+performance (DOI 10.24432/C5TG7T) |
| **Licence** | CC BY 4.0 |
| **File used** | `data/student-por.csv`: Portuguese-language course, 649 students × 33 columns |
| **Collected** | 2005–06, two Portuguese secondary schools, school reports + questionnaires |
| **Target** | `G3`, final grade on a 0–20 scale (10 = pass) |

**Why this dataset?** It is real, public and well documented, it is a standard benchmark for
this exact problem, and it contains the kinds of features the assignment asks for:

| Assignment asks for | Column in the dataset |
|---|---|
| Previous marks | `G1`, `G2` (period 1 and period 2 grades) |
| Study hours | `studytime` (weekly study time in 4 bands) |
| Attendance | `absences` (number of absences) |
| Assignment scores | **Not available in this dataset.** This is stated openly as a limitation. |

The Portuguese file (649 rows) was chosen over the Maths file (395 rows) because it has more
students. The two files were **not merged**: 382 students appear in both, so merging could put
the same student in both the training and the test set (leakage).

### Features used (12)

| Feature | Description | Range / values |
|---|---|---|
| `G1`, `G2` | first / second period grade | 0–20 |
| `studytime` | weekly study time: 1 = <2 h, 2 = 2–5 h, 3 = 5–10 h, 4 = >10 h | 1–4 |
| `absences` | number of school absences | 0–93 |
| `failures` | number of past class failures | 0–3 (3 = 3 or more) |
| `age` | student age | 15–22 |
| `Medu` | mother's education (0 none … 4 higher education) | 0–4 |
| `goout` | going out with friends | 1–5 |
| `Dalc` | workday alcohol consumption | 1–5 |
| `higher` | wants to take higher education | yes / no |
| `schoolsup` | extra educational support from school | yes / no |
| `internet` | internet access at home | yes / no |

A short, meaningful feature list keeps the web form usable. The notebook shows that using
**all 32 columns does not help** (Linear Regression CV RMSE 0.959 with all columns vs 0.922 with these 12).

### Cleaning
* **Missing values:** none in the raw file. The pipeline still contains `SimpleImputer`
  steps, so missing inputs are handled safely and filled using training-data statistics only.
* **Duplicates:** none.
* **Out-of-range values:** checked against the documented ranges; none found.
* **15 students with G3 = 0 were removed.** All 15 have 0 recorded absences and several have
  G2 = 0. They did not sit the final evaluation (dropped out), so their 0 is not an exam mark.
  Predicting drop-out is a separate classification problem. This rule comes from the task
  definition and is not learned from the data, so applying it before the split does not leak information.
* **Result: 634 students** → 507 training and 127 test rows (80 / 20 split).

## 4. Technologies
Python 3.12 · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · joblib · Streamlit · Jupyter · pytest

## 5. Methodology

```
Load CSV → Clean → EDA → Split 80/20 (random_state=42)
        → Pipeline[ impute + scale (numeric) | impute + one-hot (yes/no) → model ]
        → 5-fold CV on TRAINING set → fit on full training set → evaluate ONCE on test set
        → select by lowest mean CV RMSE → save with joblib → Streamlit app
```

**Leakage prevention**
1. The test set is split off first and used only for the final evaluation.
2. All learned preprocessing (median imputation, standard scaling, one-hot encoding) sits
   **inside an sklearn `Pipeline`**. During cross-validation it is re-fitted on each training
   fold only, so validation folds and the test set never influence it.
3. Model selection uses CV scores, not test scores, so the reported test score stays an honest estimate.
4. `G1`/`G2` are earlier-period grades that are really available before the final grade, so
   they are legitimate predictors, not leakage.

**Cross-validation:** `KFold(n_splits=5, shuffle=True, random_state=42)` on the training set.
All models use `random_state=42` where applicable.

## 6. Results

### Evaluation metrics in simple words
| Metric | Meaning | Better |
|---|---|---|
| **MAE** | average size of the error in grade points ("off by 0.7 points on average") | lower |
| **MSE** | average of *squared* errors; punishes big mistakes heavily (unit: points²) | lower |
| **RMSE** | square root of MSE, back in grade points; ≥ MAE, and grows when there are a few big errors | lower |
| **R²** | share of the variation in final grades the model explains (1 = perfect, 0 = no better than predicting the average) | higher |

### 5-fold cross-validation (training set, 507 students)

| Model | CV MAE | CV MSE | CV RMSE (mean ± std) | CV R² |
|---|---|---|---|---|
| **Linear Regression** | **0.647** | **0.883** | **0.922 ± 0.180** | **0.876** |
| Decision Tree | 0.822 | 1.542 | 1.237 ± 0.114 | 0.773 |
| Random Forest | 0.705 | 1.069 | 1.023 ± 0.152 | 0.846 |
| Gradient Boosting | 0.694 | 1.101 | 1.031 ± 0.194 | 0.840 |

### Held-out test set (127 students)

| Model | Test MAE | Test MSE | Test RMSE | Test R² |
|---|---|---|---|---|
| **Linear Regression** | **0.724** | **0.831** | **0.912** | **0.899** |
| Decision Tree | 0.980 | 3.010 | 1.735 | 0.633 |
| Random Forest | 0.773 | 1.126 | 1.061 | 0.863 |
| Gradient Boosting | 0.737 | 0.917 | 0.958 | 0.888 |

![Test metrics](reports/figures/06_model_comparison_test.png)
![CV box plot](reports/figures/07_cv_rmse_boxplot.png)

**Interpretation.** Linear Regression has the lowest CV error **and** the lowest test error,
so the two evaluations agree. Random Forest and Gradient Boosting are close: their gap to Linear
Regression (≈0.1 RMSE) is smaller than the fold-to-fold spread (std 0.15–0.19). The fair
conclusion is that these three perform similarly and Linear Regression is at least as good.
The single Decision Tree is clearly the worst. The EDA explains why: G3 is almost a
**linear** function of G2 (r = 0.93) and G1 (r = 0.87), so the extra flexibility of tree
models adds variance without capturing anything new.

## 7. Overfitting and underfitting analysis

| Model | Train RMSE | CV RMSE | Test RMSE | Train R² | CV R² | Test R² | Diagnosis |
|---|---|---|---|---|---|---|---|
| Linear Regression | 0.905 | 0.922 | 0.912 | 0.883 | 0.876 | 0.899 | Good fit |
| Decision Tree | 0.044 | 1.237 | 1.735 | 1.000 | 0.773 | 0.633 | Overfitting |
| Random Forest | 0.391 | 1.023 | 1.061 | 0.978 | 0.846 | 0.863 | Overfitting (large gap) |
| Gradient Boosting | 0.627 | 1.031 | 0.958 | 0.944 | 0.840 | 0.888 | Mild overfitting |

![Train vs test](reports/figures/08_train_vs_test_rmse.png)

**How to identify them**
* **Overfitting:** very low training error but much higher validation/test error (a large gap).
  The model memorised noise.
* **Underfitting:** high error on both training and validation data. The model is too simple
  or the features carry too little information.
* **Rule used in the code** (a teaching rule of thumb): gap = (CV RMSE − train RMSE) / CV RMSE;
  ≥ 0.40 → overfitting, 0.20–0.40 → mild; train and CV R² both < 0.60 → underfitting.

**Findings**
* **Decision Tree** overfits badly: it almost memorises the training set (train RMSE 0.04,
  R² 1.000) and does much worse on new data (test RMSE 1.73).
* **Random Forest** fits its training rows closely (0.39). Averaging 300 trees keeps its
  validation error far lower than a single tree's, but the large gap still shows variance.
* **Gradient Boosting** shows mild overfitting.
* **Linear Regression** has nearly identical train/CV/test errors, so it neither overfits nor underfits.
* **Experiment, tree depth** (`10_decision_tree_depth_curve.png`): depth 1–2 underfits
  (CV RMSE ≈ 1.7 at depth 1), depth 3–4 is best (CV RMSE ≈ 0.97), and deeper trees overfit
  (training error → 0 while CV error rises to ≈ 1.2–1.4).
* **Experiment, underfitting from missing information:** without G1/G2, every model drops to
  CV R² ≈ 0.27–0.32 (RMSE ≈ 2.2). The remaining features alone cannot explain final grades well.

![Depth curve](reports/figures/10_decision_tree_depth_curve.png)

**Suggested improvements:** limit tree depth (`max_depth≈4`, `min_samples_leaf`), tune the
ensembles with `GridSearchCV`, try Ridge/Lasso regularisation, and collect richer features
(assignment scores, attendance %) for earlier prediction.

## 8. Final model: Linear Regression

**Why it was selected:** it has the lowest mean 5-fold CV RMSE (the selection rule decided in
advance), it also ranks first on the untouched test set (RMSE 0.912, MAE 0.724, R² 0.899),
and its train/CV/test errors are almost identical.

**Why it suits this problem:** the relationship between earlier and final grades is
close to linear, the dataset is small (634 rows), and teachers benefit from a transparent model
whose coefficients can be read directly.

**Advantages:** interpretable, fast, tiny model file, low variance, no hyperparameters to tune.

**Limitations**
* It depends heavily on **G2**: shuffling G2 raises RMSE by about 2.19 points, G1 by about
  0.33, and every other feature by less than 0.04 (`11_feature_importance.png`).
* It models straight-line effects only. The few very weak students (G3 of 5–6) are
  over-predicted at about 8 (see the residual plot).
* It cannot predict drop-out, and raw predictions can slightly exceed 0–20 (the app clips them).
* Two Portuguese schools in 2005–06 may not represent other countries, grading systems or years.

**How it could be improved:** Ridge/Lasso to handle G1–G2 collinearity, interaction or
polynomial terms, more and more recent data, assignment-score features, and a separate
drop-out classifier.

![Actual vs predicted](reports/figures/09_actual_vs_predicted.png)

## 9. Web application
`app.py` loads `models/best_model.joblib` once (cached with `st.cache_resource`), so nothing is
retrained. It provides:
* 12 labelled inputs grouped into *Academic record*, *Study habits* and *Background & lifestyle*;
* input validation: widget min/max limits plus `validate_inputs()` (range, whole-number and
  yes/no checks), with a clear error if the model file is missing;
* a **Predict final grade** button, and the result shown as `x / 20`, as a percentage, with a
  progress bar, the model's typical error (±MAE) and a pass/fail note;
* a disclaimer that the prediction is an estimate, not a guarantee.

## 10. Project structure

```
student-performance-ml/
├── data/
│   ├── student-por.csv          # UCI dataset (Portuguese course)
│   └── student.txt              # official column documentation
├── notebooks/
│   └── student_performance_analysis.ipynb   # full walkthrough, executed with outputs
├── models/
│   ├── best_model.joblib        # saved pipeline (preprocessing + model)
│   └── model_metadata.json      # metrics, features, versions (read by the app)
├── reports/
│   ├── figures/                 # 11 charts (EDA + evaluation)
│   ├── screenshots/             # app screenshots
│   ├── model_comparison.csv     # full comparison table
│   ├── cv_fold_scores.csv       # RMSE of every CV fold
│   ├── decision_tree_depth.csv  # depth experiment
│   └── feature_importance.csv
├── src/
│   ├── config.py                # paths, seed, feature list, valid ranges
│   ├── data_utils.py            # loading, cleaning, input validation
│   ├── visualize.py             # all charts
│   └── train_model.py           # training, CV, evaluation, saving
├── tests/
│   └── test_pipeline.py         # 6 automated checks (incl. the app)
├── final_report/
│   ├── Student_Performance_Prediction_Report.pdf    # submission report
│   ├── Student_Performance_Prediction_Report.docx   # editable version
│   └── Student_Performance_Prediction_Report.md     # source text
├── app.py                       # Streamlit app
├── requirements.txt
├── PROJECT_REPORT_OUTLINE.md    # outline the final report was written from
├── README.md
└── .gitignore
```

## 11. Installation and execution

```bash
# 1. Go to the project folder
cd student-performance-ml

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train, evaluate and save the model (≈ 10–30 s; regenerates reports/ and models/)
python src/train_model.py

# 5. Run the automated checks
python -m pytest -q

# 6. Open the analysis notebook
jupyter notebook notebooks/student_performance_analysis.ipynb

# 7. Launch the web app (opens http://localhost:8501)
streamlit run app.py
```

### Using the web app
1. Run `streamlit run app.py`; the browser opens at http://localhost:8501 (if not, open it manually).
2. Enter the student's period grades G1 and G2, failures, absences, study time and the other fields.
3. Click **Predict final grade**. The estimate appears as a grade out of 20 and a percentage,
   together with the model's typical error (about ±0.7 points).
4. Stop the server with `Ctrl + C` in the terminal.

The repository already contains a trained model (`models/best_model.joblib`), so the app works
without step 4. If the app shows "Trained model not found", run step 4 first. If loading fails after
upgrading scikit-learn, re-run step 4 to re-save the model with your installed version.

## 12. Conclusion, limitations and future work
* All four required regression models were trained and compared with 5-fold CV and a held-out
  test set using MAE, MSE, RMSE and R².
* **Linear Regression** performed best (test RMSE 0.912 grade points, R² 0.899) with no sign
  of overfitting. The unpruned Decision Tree overfitted badly; limiting its depth fixes most of that.
* Earlier grades dominate the prediction. Without them, the remaining features explain only
  about 30% of the variance, so this tool estimates a final grade once mid-year grades exist;
  it cannot reliably warn about students before then.
* **Limitations:** a small (634-student) single-country dataset from 2005–06; no assignment
  scores; drop-outs excluded; results describe this dataset and may not generalise.
* **Future work:** regularised and tuned models, richer and more recent data, a drop-out
  classifier, prediction intervals instead of a single number, and fairness checks across
  student groups.

## References
1. P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student Performance.*
   In Proc. 5th FUture BUsiness TEChnology Conference (FUBUTEC 2008), pp. 5–12, Porto, Portugal, 2008.
2. UCI Machine Learning Repository: Student Performance. https://doi.org/10.24432/C5TG7T
3. F. Pedregosa et al. *Scikit-learn: Machine Learning in Python.* JMLR 12, pp. 2825–2830, 2011.
