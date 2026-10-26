# Student Performance Prediction Using Machine Learning

**Internship Assignment: Machine Learning Application & Model Evaluation** (Maximum Marks: 75)

| | |
|---|---|
| Submitted by | [Student Name] |
| Roll Number | [Roll Number] |
| Course | B.Tech Computer Science & Engineering (AI/ML) |
| Institute | Sushila Devi Bansal College of Engineering, Indore |
| Submission Date | [Submission Date] |
| Code Repository | https://github.com/Adityabairagi21/student-performance-ml |

<!-- BODY -->

# Declaration

I hereby declare that the project report titled "Student Performance Prediction Using Machine Learning", submitted as part of the internship assignment "Machine Learning Application & Model Evaluation", is a record of my own work. All experimental results in this report were produced by running the project code on the public UCI Student Performance dataset, and every external source used is acknowledged in the References section.

Name: [Student Name]

Roll Number: [Roll Number]

Signature: ____________________          Date: [Submission Date]

\pagebreak

# Abstract

Predicting how a student will perform in a final examination helps teachers identify students who need timely support. This project builds and evaluates a complete machine-learning system that predicts a secondary-school student's final grade (G3, on a 0–20 scale) from earlier period grades, weekly study time, absences, past failures and a few background factors. The real, publicly available UCI Student Performance dataset (Portuguese-language course, 649 students) was used. After removing 15 students who did not sit the final evaluation, 634 records remained; these were split 80/20 into 507 training and 127 test records. Four regression algorithms (Linear Regression, Decision Tree, Random Forest and Gradient Boosting) were trained inside a leakage-free scikit-learn pipeline and compared with 5-fold cross-validation on the training set, followed by a single evaluation on the held-out test set using MAE, MSE, RMSE and R². Linear Regression achieved the lowest cross-validation error (RMSE 0.922) and the best test performance (MAE 0.724, RMSE 0.912, R² 0.899), with almost no gap between training and test error. The unrestricted Decision Tree overfitted strongly (training RMSE 0.044 against test RMSE 1.735). The selected model was saved with joblib and deployed in a Streamlit web application that validates user input and presents the prediction with a clear disclaimer.

**Keywords:** educational data mining, regression, cross-validation, overfitting, scikit-learn, Streamlit

\pagebreak

[[TOC]]

\pagebreak

# 1. Introduction

## 1.1 Background

Academic performance at secondary level strongly influences a student's further education and career options. Schools collect a large amount of data about their students (grades in each term, attendance, support received and family background) but this data is rarely used to anticipate outcomes. Educational Data Mining (EDM) applies data-analysis and machine-learning techniques to such records so that teachers can act early, for example by offering remedial classes to students who are likely to fail.

## 1.2 Problem Statement

Given information that is available before the final examination, namely a student's first- and second-period grades, study habits, attendance, past failures and selected background attributes, predict the student's **final grade G3** on the Portuguese 0–20 scale. Because the target is a continuous numeric value, the task is a **supervised regression problem**.

## 1.3 Objectives

1. Load, clean and explore a real, publicly available student-performance dataset.
2. Build a preprocessing and modelling pipeline that prevents data leakage.
3. Train four regression algorithms: Linear Regression, Decision Tree, Random Forest and Gradient Boosting.
4. Compare the models using 5-fold cross-validation and a held-out test set with MAE, MSE, RMSE and R².
5. Analyse overfitting and underfitting by comparing training, validation and test performance.
6. Select the final model from the experimental evidence and save it with joblib.
7. Deploy the model in a Streamlit web application with input validation and a disclaimer.

## 1.4 Scope

The project covers the complete workflow from raw data to a working application. It deliberately stays at an intermediate level: classical scikit-learn algorithms, a single train/test split with cross-validation, and a local web application. Deep learning, cloud deployment and large-scale hyperparameter optimisation are outside the scope because they would not add value for a dataset of this size.

# 2. Background and Related Work

## 2.1 Educational Data Mining

EDM studies data generated in educational settings to understand students and improve learning outcomes. Typical tasks include predicting grades, detecting students at risk of dropping out, and recommending learning resources. Grade prediction is usually framed either as regression (predict the exact mark) or classification (predict pass/fail or a grade band).

## 2.2 The Original Study

The dataset used here was introduced by Cortez and Silva (2008), who collected data from two Portuguese secondary schools and compared Decision Trees, Random Forests, Neural Networks and Support Vector Machines for binary (pass/fail), five-level and regression formulations. Their key finding was that predictive accuracy is high when earlier period grades (G1 and G2) are available, and much lower without them. That finding is reproduced independently in Section 8.6 of this report.

## 2.3 Algorithms Used

**Linear Regression.** Models the target as a weighted sum of the input features plus an intercept, ŷ = b₀ + b₁x₁ + … + bₖxₖ. The weights are chosen to minimise the sum of squared errors on the training data (ordinary least squares). It is fast, interpretable and has low variance, but it can only represent straight-line (additive) relationships.

**Decision Tree Regressor.** Recursively splits the data with simple rules such as "G2 ≤ 11.5", choosing at each step the split that most reduces the squared error. A prediction is the mean target value of the training samples in the leaf reached. Trees capture non-linear effects and interactions, but an unrestricted tree keeps splitting until it memorises the training data, which makes it prone to overfitting.

**Random Forest Regressor.** An ensemble of many decision trees (300 in this project). Each tree is trained on a bootstrap sample of the training data and considers random subsets of features. The forest averages the trees' predictions, a technique called bagging. Averaging greatly reduces the variance of individual trees.

**Gradient Boosting Regressor.** Also an ensemble of trees, but built sequentially: each new shallow tree (depth 3 here) is fitted to the residual errors of the ensemble built so far, and its contribution is scaled by a learning rate (0.1). This technique, called boosting, mainly reduces bias. It can overfit if too many trees are added.

# 3. Dataset

## 3.1 Source and Description

| Property | Value |
|---|---|
| Name | Student Performance |
| Source | UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/320/student+performance) |
| DOI / Licence | 10.24432/C5TG7T / CC BY 4.0 |
| Original authors | P. Cortez and A. Silva (2008) |
| File used | student-por.csv (Portuguese-language course) |
| Size | 649 students × 33 attributes |
| Collection | 2005–2006, two Portuguese secondary schools (GP: 423 students, MS: 226 students), school reports and questionnaires |
| Target | G3, final grade, 0–20 (10 or more is a pass) |

Table 1: Dataset summary.

**Why this dataset was chosen.** The assignment asks for a dataset with features such as study hours, attendance, previous marks and assignment scores. The UCI dataset is real, public, well documented and widely used as a benchmark for exactly this problem. It is therefore preferable to generating synthetic data, whose "results" would not reflect real-world predictive accuracy. It covers most of the requested features: previous marks (G1, G2), study hours (studytime) and attendance (absences). **It does not contain assignment scores**, and this limitation is acknowledged throughout the report.

The Portuguese-course file (649 students) was preferred over the Mathematics file (395 students) because it is larger. The two files were not merged: the dataset documentation states that 382 students appear in both, so merging could place the same student in both the training and the test set, which would be a form of data leakage.

## 3.2 Features Used

Twelve features were selected to represent the themes required by the assignment while keeping the web-application form short and usable.

| Feature | Description | Type | Range |
|---|---|---|---|
| G1 | First-period grade | Numeric | 0–20 |
| G2 | Second-period grade | Numeric | 0–20 |
| studytime | Weekly study time (1: <2 h, 2: 2–5 h, 3: 5–10 h, 4: >10 h) | Ordinal | 1–4 |
| absences | Number of school absences | Numeric | 0–93 |
| failures | Number of past class failures (3 means 3 or more) | Numeric | 0–3 |
| age | Student's age | Numeric | 15–22 |
| Medu | Mother's education (0 none … 4 higher education) | Ordinal | 0–4 |
| goout | Going out with friends | Ordinal | 1–5 |
| Dalc | Workday alcohol consumption | Ordinal | 1–5 |
| higher | Wants to take higher education | Binary | yes/no |
| schoolsup | Extra educational support from school | Binary | yes/no |
| internet | Internet access at home | Binary | yes/no |
| **G3 (target)** | **Final grade** | **Numeric** | **0–20** |

Table 2: Features and target variable.

The choice of twelve features was checked experimentally. With all 32 available input columns, Linear Regression obtained a cross-validated RMSE of 0.959 (R² 0.866), which is slightly worse than the 0.922 (R² 0.876) obtained with the twelve selected features. The additional columns therefore add noise rather than information.

## 3.3 Data Quality and Cleaning

The cleaning steps, implemented in `src/data_utils.py`, and their outcomes on the real data were:

| Check | Result |
|---|---|
| Rows in raw file | 649 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Values outside documented ranges | 0 |
| Students with final grade G3 = 0 (removed) | 15 |
| Rows after cleaning | 634 |

Table 3: Data-cleaning summary.

**Missing values.** The raw file contains no missing values. The modelling pipeline nevertheless includes imputation steps (median for numeric features, most frequent value for yes/no features) so that the system remains robust if a value is missing. The imputation statistics are learned from training data only.

**Students with G3 = 0.** Fifteen students have a final grade of 0. All fifteen have zero recorded absences, and several also have G2 = 0. This pattern shows that they did not sit the final evaluation (they dropped out), so their 0 is not an examination mark. Predicting drop-out is a different, classification problem. Keeping these records would force a regression model to explain an event that the features do not describe, so they were removed. This rule follows from the definition of the task rather than from any statistic learned from the data, so applying it before the train/test split does not leak information. A consequence, discussed in Section 11, is that the model cannot predict drop-out.

# 4. Exploratory Data Analysis

After cleaning, the final grade has a mean of 12.19, a standard deviation of 2.69 and a median of 12, ranging from 1 to 19. 86.6% of the students pass (G3 ≥ 10).

![Figure 1: Distribution of the final grade G3 after cleaning.](../reports/figures/01_target_distribution.png)

## 4.1 Correlation Analysis

![Figure 2: Pearson correlation between the numeric features and the final grade.](../reports/figures/02_correlation_heatmap.png)

| Feature | Correlation with G3 |
|---|---|
| G2 | 0.934 |
| G1 | 0.866 |
| failures | −0.388 |
| Medu | 0.272 |
| studytime | 0.246 |
| Dalc | −0.211 |
| absences | −0.196 |
| goout | −0.120 |
| age | −0.038 |

Table 4: Correlation of numeric features with G3 (cleaned data).

The second-period grade G2 and the first-period grade G1 are by far the strongest predictors of the final grade. G1 and G2 are also strongly correlated with each other (0.88), a situation called multicollinearity, which affects how the coefficients of a linear model should be interpreted (Section 9.2).

## 4.2 Previous Grades and the Final Grade

![Figure 3: First- and second-period grades plotted against the final grade (small horizontal jitter added for visibility).](../reports/figures/03_previous_grades_vs_final.png)

Both scatter plots show a strong, almost straight-line relationship. This suggests that a linear model may perform very well, a hypothesis tested in Section 7.

## 4.3 Study Time, Failures and Aspirations

![Figure 4: Final grade by weekly study time, number of past failures and wish to pursue higher education.](../reports/figures/04_grade_by_category.png)

| Group | Students | Mean G3 |
|---|---|---|
| Study time < 2 h / 2–5 h / 5–10 h / > 10 h | 204 / 298 / 97 / 35 | 11.27 / 12.38 / 13.23 / 13.06 |
| Past failures 0 / 1 / 2 / 3+ | 543 / 63 / 15 / 13 | 12.65 / 9.60 / 9.40 / 8.69 |
| Wants higher education: no / yes | 64 / 570 | 9.48 / 12.49 |
| Extra school support: no / yes | 567 / 67 | 12.28 / 11.45 |
| Internet at home: no / yes | 144 / 490 | 11.56 / 12.37 |

Table 5: Mean final grade by group.

Students who study more, have no past failures and want to pursue higher education obtain higher grades on average. Students receiving extra school support score slightly lower, most likely because support is given to students who are already struggling. This is a reminder that these associations are not necessarily causal.

## 4.4 Absences

![Figure 5: Distribution of absences and their relationship with the final grade.](../reports/figures/05_absences.png)

Absences are heavily right-skewed (median 2, maximum 32 in the cleaned data, skewness 2.0) and only weakly related to the final grade (r = −0.20).

## 4.5 Key EDA Findings

- The final grade is approximately bell-shaped around 12 after removing students who did not sit the exam.
- Earlier grades (G2, then G1) dominate; the relationships look linear.
- Past failures are the strongest negative factor; study time, higher-education aspiration and mother's education are moderately positive.
- Absences, going out and alcohol use have weak negative associations.

# 5. Methodology

## 5.1 Workflow

```
Load CSV → Clean → EDA → Train/test split (80/20, random_state = 42)
   → Pipeline [ numeric: median imputation + standard scaling
                yes/no : most-frequent imputation + one-hot encoding
                → regression model ]
   → 5-fold cross-validation on the TRAINING set (model comparison)
   → fit each pipeline on the full training set
   → evaluate ONCE on the held-out test set
   → select the model with the lowest mean CV RMSE
   → save with joblib → Streamlit application
```

## 5.2 Separating Features and Target, and Splitting the Data

The feature matrix X contains the twelve features in Table 2 and the target vector y contains G3. The data was split with `train_test_split(test_size = 0.20, random_state = 42)` into **507 training** and **127 test** records. The two sets share no rows (verified: overlap = 0). The test set was not used for any modelling decision.

## 5.3 Preprocessing Pipeline

| Feature group | Step 1 | Step 2 |
|---|---|---|
| 9 numeric/ordinal features | SimpleImputer (median) | StandardScaler |
| 3 yes/no features | SimpleImputer (most frequent) | OneHotEncoder (drop = "if_binary") |

Table 6: Preprocessing steps (scikit-learn ColumnTransformer).

Scaling matters only for Linear Regression (tree-based models are unaffected by it). A single shared preprocessor keeps the comparison between models fair and simple.

## 5.4 Preventing Data Leakage

Data leakage occurs when information from outside the training data influences the model, which makes the measured performance unrealistically optimistic. It was prevented in four ways:

1. **Split first.** The test set was separated before any learned preprocessing and was used only once, for the final evaluation.
2. **Preprocessing inside the pipeline.** Imputation and scaling statistics are learned by the pipeline. During cross-validation, the whole pipeline is re-fitted on each set of training folds, so the validation fold never influences them. This was verified on the saved model: the scaler's means are equal to the training-set means and differ from the full-dataset means.
3. **Selection by cross-validation, not by test score.** Choosing the model with the test set would turn the test set into a validation set and inflate the reported score.
4. **Legitimate predictors only.** G1 and G2 are grades from earlier periods of the same school year. They really are available before the final grade, so using them is not leakage.

## 5.5 Cross-Validation

`KFold(n_splits = 5, shuffle = True, random_state = 42)` divides the 507 training records into five folds of about 101 records. Each model is trained five times, each time on four folds, and validated on the remaining fold. The mean and standard deviation of the five validation scores estimate how the model will perform on unseen data and how stable that estimate is. All models use `random_state = 42` where applicable, so every result in this report is reproducible. Re-running the training script produced identical values.

## 5.6 Models and Settings

| Model | Settings |
|---|---|
| Linear Regression | default (ordinary least squares) |
| Decision Tree | random_state = 42, no depth limit (scikit-learn default) |
| Random Forest | n_estimators = 300, random_state = 42 |
| Gradient Boosting | 100 trees, learning_rate = 0.1, max_depth = 3 (defaults), random_state = 42 |

Table 7: Model configurations.

The models were intentionally compared with default-style settings, so that the comparison reflects each algorithm's behaviour rather than the amount of tuning. The effect of controlling complexity is studied separately in Section 8.4.

## 5.7 Evaluation Metrics

Let yᵢ be the actual grade, ŷᵢ the predicted grade, ȳ the mean actual grade and n the number of students.

| Metric | Formula | Meaning in simple words | Better |
|---|---|---|---|
| MAE | (1/n) Σ abs(yᵢ − ŷᵢ) | Average size of the error in grade points | Lower |
| MSE | (1/n) Σ (yᵢ − ŷᵢ)² | Average squared error; punishes large mistakes heavily; unit is points² | Lower |
| RMSE | √MSE | Typical error in grade points; at least as large as MAE, and larger when a few big errors occur | Lower |
| R² | 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)² | Share of the variation in grades explained by the model (1 = perfect; 0 = no better than predicting the average) | Higher |

Table 8: Evaluation metrics.

## 5.8 Model-Selection Rule

The rule was fixed before looking at the test results: **select the model with the lowest mean 5-fold cross-validation RMSE on the training set.** RMSE was chosen because it is expressed in grade points and penalises large errors, which are the most harmful errors in an educational setting. The test set then provides an independent check of the selected model.

## 5.9 Tools

Python 3.12, pandas 2.3, NumPy 2.5, scikit-learn 1.7.2, Matplotlib 3.11, Seaborn 0.13, joblib 1.6, Streamlit 1.66, Jupyter and pytest, on Windows 11.

# 6. Implementation

| File | Purpose |
|---|---|
| src/config.py | Paths, random seed, feature lists and valid input ranges |
| src/data_utils.py | Data loading with error handling, cleaning, and input validation |
| src/visualize.py | All EDA and evaluation charts |
| src/train_model.py | Pipeline, cross-validation, evaluation, overfitting experiment, model saving |
| notebooks/student_performance_analysis.ipynb | Step-by-step executed analysis with explanations |
| app.py | Streamlit web application |
| tests/test_pipeline.py | Six automated tests, including an end-to-end test of the application |

Table 9: Main project files.

Running `python src/train_model.py` executes the complete workflow in about ten seconds. It regenerates all charts and tables in `reports/` and saves the selected pipeline (preprocessing and model together) to `models/best_model.joblib`, with its metrics in `models/model_metadata.json`.

# 7. Results

## 7.1 Cross-Validation Results

| Model | CV MAE | CV MSE | CV RMSE (mean ± std) | CV R² |
|---|---|---|---|---|
| **Linear Regression** | **0.647** | **0.883** | **0.922 ± 0.180** | **0.876** |
| Decision Tree | 0.822 | 1.542 | 1.237 ± 0.114 | 0.773 |
| Random Forest | 0.705 | 1.069 | 1.023 ± 0.152 | 0.846 |
| Gradient Boosting | 0.694 | 1.101 | 1.031 ± 0.194 | 0.840 |

Table 10: 5-fold cross-validation results on the training set (507 students). Best values in bold.

| Fold | Linear Regression | Decision Tree | Random Forest | Gradient Boosting |
|---|---|---|---|---|
| 1 | 1.246 | 1.328 | 1.255 | **1.216** |
| 2 | **0.736** | 1.085 | 0.830 | 0.783 |
| 3 | **0.776** | 1.404 | 0.915 | 0.837 |
| 4 | **0.946** | 1.190 | 0.986 | 1.055 |
| 5 | **0.906** | 1.176 | 1.127 | 1.265 |

Table 11: Validation RMSE in each fold. Lowest value per fold in bold.

![Figure 6: Distribution of the five cross-validation RMSE values for each model.](../reports/figures/07_cv_rmse_boxplot.png)

## 7.2 Test-Set Results

| Model | Test MAE | Test MSE | Test RMSE | Test R² |
|---|---|---|---|---|
| **Linear Regression** | **0.724** | **0.831** | **0.912** | **0.899** |
| Decision Tree | 0.980 | 3.010 | 1.735 | 0.633 |
| Random Forest | 0.773 | 1.126 | 1.061 | 0.863 |
| Gradient Boosting | 0.737 | 0.917 | 0.958 | 0.888 |

Table 12: Performance on the held-out test set (127 students). Best values in bold.

![Figure 7: Test-set RMSE, MAE and R² of the four models.](../reports/figures/06_model_comparison_test.png)

## 7.3 Discussion

Linear Regression has the lowest mean cross-validation error and is the best model in four of the five folds. It is also the best model on every test metric, so the two independent evaluations agree. On average it is off by about 0.72 grade points on a 20-point scale and explains about 90% of the variation in final grades among unseen students.

The results should be read with appropriate caution. Random Forest and Gradient Boosting are about 0.1 RMSE behind Linear Regression, which is smaller than the fold-to-fold standard deviation (0.15–0.19). The fair conclusion is that these three models perform similarly on this dataset and that Linear Regression is at least as good as the more complex ensembles. The single Decision Tree is clearly the weakest model on every metric.

The EDA explains why the simplest model wins: the final grade is almost a linear function of G2 and G1. With only 507 training records, the extra flexibility of tree-based models adds variance without capturing any important structure that a linear model misses.

The Decision Tree's test RMSE (1.735) is noticeably worse than its CV RMSE (1.237), while its MAE moves much less (0.822 → 0.980). The difference comes from a few large errors on individual test students, a typical behaviour of an overfitted tree whose leaves contain very few samples.

# 8. Overfitting and Underfitting Analysis

## 8.1 Definitions and How to Identify Them

- **Overfitting:** the model learns noise and details specific to the training data. Training error is very low, but validation and test errors are much higher. The symptom is a large gap between training and validation error.
- **Underfitting:** the model is too simple, or the features carry too little information. Error is high on the training data and on the validation data. The symptom is that both errors are poor.
- **Good fit:** training and validation errors are both low and close to each other.

The project applies a simple, documented rule of thumb. The gap is (CV RMSE − training RMSE) / CV RMSE; a gap of 0.40 or more is labelled overfitting and 0.20–0.40 mild overfitting. A model with training and CV R² both below 0.60 is labelled underfitting. These thresholds are a teaching aid, not a universal standard.

## 8.2 Training versus Validation versus Test Error

| Model | Train RMSE | CV RMSE | Test RMSE | Train R² | CV R² | Test R² | Diagnosis |
|---|---|---|---|---|---|---|---|
| Linear Regression | 0.905 | 0.922 | 0.912 | 0.883 | 0.876 | 0.899 | Good fit |
| Decision Tree | 0.044 | 1.237 | 1.735 | 1.000 | 0.773 | 0.633 | Overfitting |
| Random Forest | 0.391 | 1.023 | 1.061 | 0.978 | 0.846 | 0.863 | Overfitting (large gap) |
| Gradient Boosting | 0.627 | 1.031 | 0.958 | 0.944 | 0.840 | 0.888 | Mild overfitting |

Table 13: Training, validation and test performance.

![Figure 8: Training, cross-validation and test RMSE for each model.](../reports/figures/08_train_vs_test_rmse.png)

## 8.3 Findings per Model

- **Decision Tree: strong overfitting.** Its training error is almost zero (RMSE 0.044, R² 1.000) because the unrestricted tree grows a leaf for nearly every student. Its validation and test errors are the worst of all models.
- **Random Forest: large gap.** Its training error (0.391) is far below its validation error (1.023). A forest always fits its own training data closely, so this gap is partly built in. Averaging 300 trees still keeps its validation error much lower than the single tree's, but it does not beat the linear model.
- **Gradient Boosting: mild overfitting.** It has a moderate gap (0.627 against 1.031) and the second-best test score.
- **Linear Regression: good fit.** Training (0.905), validation (0.922) and test (0.912) errors are almost identical. With R² ≈ 0.9 on all three, it shows neither overfitting nor underfitting. Its test score is slightly better than its training score, which is normal random variation for a test set of 127 students.

## 8.4 Experiment: Controlling Decision-Tree Complexity

To show the transition from underfitting to overfitting, Decision Trees with max_depth from 1 to 15 were evaluated with the same 5-fold cross-validation on the training set.

![Figure 9: Training and cross-validation RMSE of a Decision Tree as its maximum depth increases.](../reports/figures/10_decision_tree_depth_curve.png)

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 15 |
|---|---|---|---|---|---|---|---|---|---|
| Train RMSE | 1.678 | 1.163 | 0.968 | 0.890 | 0.784 | 0.626 | 0.426 | 0.275 | 0.064 |
| CV RMSE | 1.678 | 1.182 | 0.975 | **0.971** | 1.022 | 1.216 | 1.312 | 1.349 | 1.225 |

Table 14: Decision-tree depth experiment (selected depths).

- **Depth 1–2 (underfitting):** training and validation errors are both high and almost equal.
- **Depth 3–4 (good fit):** validation error reaches its minimum, 0.971 at depth 4.
- **Depth 5 and above (overfitting):** training error keeps falling towards zero while validation error rises to about 1.2–1.4.

Limiting the depth to 4 reduces the tree's CV RMSE from 1.237 to 0.971, which confirms that complexity control is the right remedy. Even the best tree, however, remains slightly behind Linear Regression (0.922).

## 8.5 Suggested Improvements

- Decision Tree: limit max_depth (about 4), set min_samples_leaf, or apply cost-complexity pruning (ccp_alpha).
- Random Forest: limit max_depth or increase min_samples_leaf; tune with GridSearchCV inside cross-validation.
- Gradient Boosting: reduce the learning rate together with early stopping, or use shallower trees and subsampling.
- All models: more training data reduces variance.

## 8.6 Underfitting Caused by Missing Information

To test how much the models depend on earlier grades, they were retrained without G1 and G2 (10 features).

| Model (without G1, G2) | CV RMSE | CV R² |
|---|---|---|
| Linear Regression | 2.163 | 0.321 |
| Random Forest | 2.235 | 0.271 |
| Gradient Boosting | 2.225 | 0.279 |

Table 15: Cross-validation results without the period grades.

Every model drops to R² ≈ 0.27–0.32, with errors of more than 2 grade points. This is underfitting caused by **missing information**, not by a weak algorithm: background and habit features alone explain only about 30% of the variation in final grades. The result agrees with Cortez and Silva (2008), and it defines when this system is useful: once mid-year grades exist.

# 9. Final Model Selection

## 9.1 Selected Model: Linear Regression

| Criterion | Value |
|---|---|
| Mean CV RMSE (selection criterion) | 0.922, the lowest of the four models |
| Folds won | 4 out of 5 |
| Test MAE / MSE / RMSE / R² | 0.724 / 0.831 / 0.912 / 0.899 |
| Train vs CV vs Test RMSE | 0.905 / 0.922 / 0.912 (no overfitting) |

Table 16: Evidence for the final model.

Linear Regression was selected because it satisfies the pre-defined selection rule, its result is confirmed by the independent test set, and its generalisation behaviour is the most stable of the four models.

**Why it suits this problem.** The relationship between earlier and final grades is close to linear, the dataset is small (634 students), and in an educational setting teachers and parents need to understand and trust the prediction. A linear model is transparent: each coefficient states how much the predicted grade changes with a feature.

## 9.2 Interpreting the Model

The model's coefficients are expressed on standardised features. Each value is the change in predicted grade for a one-standard-deviation increase in a numeric feature, or for "yes" rather than "no" in a binary feature. The intercept is 11.99.

| Feature | Coefficient |
|---|---|
| G2 | +1.882 |
| G1 | +0.541 |
| higher = yes | +0.199 |
| age | +0.162 |
| schoolsup = yes | −0.111 |
| failures | −0.103 |
| Dalc | −0.086 |
| goout | −0.057 |
| absences | −0.055 |
| internet = yes | +0.049 |
| studytime | +0.036 |
| Medu | +0.001 |

Table 17: Linear Regression coefficients (standardised features).

Permutation importance measures how much the test RMSE increases when the values of one feature are randomly shuffled.

![Figure 10: Permutation importance of each feature for the final model (test set, 20 repetitions).](../reports/figures/11_feature_importance.png)

Shuffling G2 raises the RMSE by 2.19 points and shuffling G1 by 0.33 points. Every other feature changes it by less than 0.04 points. Once G1 and G2 are known, the remaining features add very little. Because of multicollinearity between G1 and G2, and because the coefficients describe effects *while holding the other features fixed*, individual coefficients should not be read as causal effects. For example, the small positive coefficient for age does not mean that older students perform better in general (the simple correlation is −0.04).

## 9.3 Actual versus Predicted Values

![Figure 11: Actual versus predicted final grades (left) and residuals (right) for the selected model on the test set.](../reports/figures/09_actual_vs_predicted.png)

Most predictions lie close to the diagonal, and the residuals are centred on zero with no strong pattern. Most errors fall within about ±1.5 points; the largest error is about 3 points. The few very weak students (actual G3 of 5–6) are over-predicted at about 8. A linear model fitted mainly to typical students pulls extreme cases towards the average.

## 9.4 Advantages and Limitations

**Advantages**

- Transparent and easy to explain.
- Very fast to train and predict; the model file is tiny.
- Stable: almost no gap between training and test error.
- No hyperparameters to tune.

**Limitations**

- Relies heavily on G2; it is not an early-warning tool before mid-year grades exist.
- Captures straight-line effects only; extreme low performers are over-predicted.
- Raw predictions can fall slightly outside 0–20; the application clips them to the valid range.
- It cannot predict drop-out, because those students were excluded from training.

## 9.5 How It Could Be Improved

- Ridge or Lasso regularisation to handle the collinearity between G1 and G2.
- Interaction or polynomial terms to capture non-linear effects for very weak students.
- A larger, more recent and more diverse dataset, including assignment scores and attendance percentage.
- Prediction intervals (for example, from quantile regression) instead of a single number.

# 10. Web Application

## 10.1 Design

The application (`app.py`) is built with Streamlit. It loads the saved pipeline from `models/best_model.joblib` once, using `st.cache_resource`, so the model is never retrained while the application runs. Because the saved object contains both the preprocessing steps and the model, raw user inputs can be passed to it directly. This guarantees that the application applies exactly the same transformations as training did. If the model file is missing or cannot be loaded, the application shows a clear message explaining how to train the model, instead of crashing.

## 10.2 Features

- Twelve labelled inputs grouped into Academic record, Study habits, and Background & lifestyle.
- Input validation at two levels: each widget enforces the documented minimum and maximum, and `validate_inputs()` checks again for required fields, valid ranges, whole numbers and yes/no values before predicting.
- A "Predict final grade" button.
- The prediction shown as a grade out of 20, as a percentage and as a progress bar, together with the model's typical error (±0.7 points, the test MAE) and a pass/fail note.
- A note when G1 and G2 differ by 8 points or more, because such unusual inputs make the estimate less reliable.
- A disclaimer that the prediction is a statistical estimate, not a guarantee, that it should not be used on its own to make decisions about a student, and that it cannot predict drop-out.

![Figure 12: The Streamlit application showing a prediction of 12.7/20 for the default inputs.](../reports/screenshots/app_result.png)

## 10.3 Testing

The application was tested automatically with Streamlit's testing framework: the test loads the application, clicks the prediction button and checks that a grade between 0 and 20 is displayed. It was also launched in a real browser, where the default inputs (G1 = 12, G2 = 12) produced a prediction of 12.7 / 20.

# 11. Verification and Testing

| Check | Outcome |
|---|---|
| Training script runs end to end | Passed; repeated runs give identical results |
| All four models trained and compared | Passed |
| 5-fold CV on training set only, inside a pipeline | Passed (code review and scaler statistics check) |
| Train/test overlap | 0 rows |
| Test metrics recomputed independently from the saved model | MAE 0.7239, MSE 0.8309, RMSE 0.9116, R² 0.8986: identical to the reported table |
| Best model by CV equals best model by test | Yes (Linear Regression) |
| Automated tests (pytest) | 6 of 6 passed |
| Notebook executed from top to bottom | Passed, no errors |
| Streamlit application loads the saved model and predicts | Passed (automated and in-browser) |

Table 18: Verification summary.

The six automated tests check: the cleaned data (no missing target, no zero grades); the cleaning of deliberately corrupted values; input validation; that the saved model produces sensible predictions (a stronger student is predicted a higher grade); consistency of the saved metadata; and the application end to end.

# 12. Limitations

- **Missing feature.** The dataset has no assignment scores; G1 and G2 are the closest academic indicators.
- **Dataset scope.** 634 students from two Portuguese schools in 2005–2006. The results may not transfer to other countries, grading systems, subjects or years.
- **Dependence on earlier grades.** Without G1 and G2, accuracy falls to R² ≈ 0.3, so the system cannot give reliable early warnings at the start of the year.
- **Drop-outs excluded.** Students who did not sit the final evaluation were removed, so the model predicts marks only for students who take the exam.
- **Single split.** The test set has 127 students. Small differences between models (about 0.1 RMSE) are within normal variation and should not be over-interpreted.
- **Fairness not assessed.** Error rates across groups (for example, by school or by sex) were not analysed.

# 13. Future Scope

- Add regularised linear models (Ridge, Lasso) and tune the tree ensembles with GridSearchCV inside nested cross-validation.
- Collect richer and more recent data: assignment scores, attendance percentage, internal test marks and online-learning activity, which would allow earlier prediction.
- Build a separate classifier to identify students at risk of dropping out.
- Report prediction intervals so that users see the uncertainty of each estimate.
- Evaluate fairness across student groups before any real-world use.
- Deploy the application to a cloud platform for access by teachers.

# 14. Conclusion

This project developed a complete, reproducible machine-learning system for predicting students' final grades from real data. Four regression algorithms were compared using a leakage-free pipeline, 5-fold cross-validation and a held-out test set, and evaluated with MAE, MSE, RMSE and R². Contrary to the common expectation that ensembles always win, **Linear Regression performed best** (test MAE 0.724, RMSE 0.912, R² 0.899), because the final grade depends almost linearly on earlier period grades. The unrestricted Decision Tree illustrated overfitting clearly, and a depth experiment showed how complexity control fixes it. Removing the period grades illustrated underfitting caused by insufficient information. The selected model was saved and deployed in a Streamlit application with input validation and a clear disclaimer. The project shows that careful evaluation, rather than algorithm complexity, determines a reliable model choice, and that a model's limitations must be communicated as clearly as its accuracy.

# References

1. P. Cortez and A. Silva, "Using Data Mining to Predict Secondary School Student Performance," in Proc. 5th Future Business Technology Conference (FUBUTEC 2008), Porto, Portugal, 2008, pp. 5–12.
2. P. Cortez, "Student Performance," UCI Machine Learning Repository, 2008. DOI: 10.24432/C5TG7T.
3. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.
4. L. Breiman, "Random Forests," Machine Learning, vol. 45, no. 1, pp. 5–32, 2001.
5. J. H. Friedman, "Greedy Function Approximation: A Gradient Boosting Machine," The Annals of Statistics, vol. 29, no. 5, pp. 1189–1232, 2001.
6. T. Hastie, R. Tibshirani and J. Friedman, The Elements of Statistical Learning, 2nd ed. New York: Springer, 2009.
7. Streamlit Documentation. https://docs.streamlit.io

# Appendix A: Commands to Reproduce the Results

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/train_model.py
python -m pytest -q
jupyter notebook notebooks/student_performance_analysis.ipynb
streamlit run app.py
```

# Appendix B: Core Training Loop (simplified from src/train_model.py)

```
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
for name, model in get_models().items():
    pipe = Pipeline([("preprocess", build_preprocessor()), ("model", model)])
    cv = cross_validate(pipe, X_train, y_train, cv=kfold, scoring=scoring)
    pipe.fit(X_train, y_train)
    train_metrics = regression_metrics(y_train, pipe.predict(X_train))
    test_metrics = regression_metrics(y_test, pipe.predict(X_test))
```
