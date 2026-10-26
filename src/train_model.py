"""
Train, cross-validate, evaluate and compare four regression models, then save
the best one for the Streamlit app.

Run from the project root:
    python src/train_model.py

Outputs
    models/best_model.joblib          the fitted best pipeline
    models/model_metadata.json        metrics + settings, read by the app
    reports/model_comparison.csv      the comparison table
    reports/cv_fold_scores.csv        RMSE of every CV fold
    reports/decision_tree_depth.csv   depth sweep (overfitting experiment)
    reports/feature_importance.csv    permutation importance of the best model
    reports/figures/*.png             all charts
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

# Allow "python src/train_model.py" as well as "python -m src.train_model"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")  # draw charts to files without opening windows
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src import visualize as viz
from src.config import (
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    FEATURES,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET,
    TEST_SIZE,
)
from src.data_utils import load_clean_data


# ---------------------------------------------------------------------------
# 1. Building blocks
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """
    Numeric columns : fill gaps with the median, then standardise.
    Yes/no columns  : fill gaps with the most frequent value, then one-hot encode.

    Because this sits INSIDE the pipeline, medians / means / std-devs are learned
    from the training folds only - the test data never influences them.
    (Scaling only matters for Linear Regression; tree models ignore it, so one
    shared preprocessor keeps the comparison fair and simple.)
    """
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def get_models() -> dict:
    """The four algorithms required by the assignment (default-style settings)."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def make_pipeline(model) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("model", model)])


def regression_metrics(y_true, y_pred) -> dict:
    """MAE, MSE, RMSE and R² in one dictionary."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }


def diagnose_fit(train_r2: float, cv_r2: float, train_rmse: float, cv_rmse: float) -> str:
    """
    Simple rule of thumb for the overfitting / underfitting discussion:
      * Underfitting      -> the model is poor even on data it was trained on
                             (training R² < 0.60 AND validation R² < 0.60).
      * Overfitting       -> validation error is much larger than training error.
    We measure the gap as  gap = (CV RMSE - train RMSE) / CV RMSE,  i.e. the
    share of the validation error that "disappears" on the training data:
      gap >= 0.40 -> Overfitting,  0.20-0.40 -> Mild overfitting,  else Good fit.
    These thresholds are a teaching rule of thumb, not a universal standard.
    """
    if train_r2 < 0.60 and cv_r2 < 0.60:
        return "Underfitting"
    gap = (cv_rmse - train_rmse) / cv_rmse
    if gap >= 0.40:
        return "Overfitting"
    if gap >= 0.20:
        return "Mild overfitting"
    return "Good fit"


# ---------------------------------------------------------------------------
# 2. Main workflow
# ---------------------------------------------------------------------------
def run_eda_figures(df: pd.DataFrame) -> None:
    viz.plot_target_distribution(df)
    viz.plot_correlation_heatmap(df)
    viz.plot_previous_grades_vs_final(df)
    viz.plot_feature_boxplots(df)
    viz.plot_absences(df)


def compare_models(X_train, X_test, y_train, y_test):
    """Cross-validate every model on the training set, then fit and test it."""
    kfold = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    rows, fold_rmse, fitted = [], {}, {}
    for name, model in get_models().items():
        start = time.perf_counter()
        pipe = make_pipeline(model)

        # (a) 5-fold CV on the TRAINING data only
        cv = cross_validate(pipe, X_train, y_train, cv=kfold, scoring=scoring)
        fold_rmse[name] = -cv["test_rmse"]

        # (b) fit on the full training set, evaluate on train and on test
        pipe.fit(X_train, y_train)
        train_m = regression_metrics(y_train, pipe.predict(X_train))
        test_m = regression_metrics(y_test, pipe.predict(X_test))
        fitted[name] = pipe

        cv_rmse, cv_r2 = fold_rmse[name].mean(), cv["test_r2"].mean()
        rows.append({
            "Model": name,
            "CV MAE (mean)": -cv["test_mae"].mean(),
            "CV MSE (mean)": -cv["test_mse"].mean(),
            "CV RMSE (mean)": cv_rmse,
            "CV RMSE (std)": fold_rmse[name].std(),
            "CV R2 (mean)": cv_r2,
            "Train MAE": train_m["MAE"], "Train MSE": train_m["MSE"],
            "Train RMSE": train_m["RMSE"], "Train R2": train_m["R2"],
            "Test MAE": test_m["MAE"], "Test MSE": test_m["MSE"],
            "Test RMSE": test_m["RMSE"], "Test R2": test_m["R2"],
            "Fit diagnosis": diagnose_fit(train_m["R2"], cv_r2, train_m["RMSE"], cv_rmse),
            "Time (s)": time.perf_counter() - start,
        })
        print(f"  {name:<18} CV RMSE {cv_rmse:.3f} ± {fold_rmse[name].std():.3f} | "
              f"test RMSE {test_m['RMSE']:.3f} | test R² {test_m['R2']:.3f}")

    return pd.DataFrame(rows), fold_rmse, fitted


def decision_tree_depth_sweep(X_train, y_train, depths=range(1, 16)) -> pd.DataFrame:
    """Overfitting experiment: how does tree depth change train vs CV error?"""
    kfold = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for d in depths:
        pipe = make_pipeline(DecisionTreeRegressor(max_depth=d, random_state=RANDOM_STATE))
        cv = cross_validate(pipe, X_train, y_train, cv=kfold,
                            scoring="neg_root_mean_squared_error", return_train_score=True)
        rows.append({"max_depth": d,
                     "train_rmse": -cv["train_score"].mean(),
                     "cv_rmse": -cv["test_score"].mean()})
    return pd.DataFrame(rows)


def main() -> None:
    np.random.seed(RANDOM_STATE)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load and clean ---------------------------------------------------
    print("1) Loading and cleaning data ...")
    try:
        df, clean_report = load_clean_data()
    except (FileNotFoundError, ValueError) as err:
        print(f"ERROR: {err}")
        sys.exit(1)
    for k, v in clean_report.items():
        print(f"     {k}: {v}")

    print("2) Saving EDA figures ...")
    run_eda_figures(df)

    # --- Split: features / target, train / test ---------------------------
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"3) Train/test split: {len(X_train)} training rows, {len(X_test)} test rows")

    # --- Train + compare --------------------------------------------------
    print(f"4) Training models with {CV_FOLDS}-fold cross-validation ...")
    results, fold_rmse, fitted = compare_models(X_train, X_test, y_train, y_test)
    results.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(fold_rmse).rename_axis("fold").to_csv(REPORTS_DIR / "cv_fold_scores.csv")

    # --- Pick the best model by mean CV RMSE (NOT by test score) ----------
    # The test set is kept as a final, independent check; choosing on it
    # would make the reported test score optimistic.
    best_row = results.loc[results["CV RMSE (mean)"].idxmin()]
    best_name = best_row["Model"]
    best_pipe = fitted[best_name]
    test_rank = results["Test RMSE"].rank().loc[best_row.name]
    print(f"5) Best model by cross-validation: {best_name} "
          f"(ranked #{int(test_rank)} of {len(results)} on the test set)")

    # --- Overfitting experiment ------------------------------------------
    print("6) Decision-tree depth sweep (overfitting experiment) ...")
    depth_df = decision_tree_depth_sweep(X_train, y_train)
    depth_df.to_csv(REPORTS_DIR / "decision_tree_depth.csv", index=False)
    best_depth = depth_df.loc[depth_df["cv_rmse"].idxmin()]
    print(f"     best depth {int(best_depth['max_depth'])}: CV RMSE {best_depth['cv_rmse']:.3f}")

    # --- Feature importance for the chosen model --------------------------
    print("7) Permutation importance of the best model ...")
    perm = permutation_importance(best_pipe, X_test, y_test, n_repeats=20,
                                  random_state=RANDOM_STATE,
                                  scoring="neg_root_mean_squared_error")
    importance_df = pd.DataFrame({
        "feature": FEATURES,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    # --- Charts -----------------------------------------------------------
    print("8) Saving evaluation figures ...")
    viz.plot_model_comparison(results)
    viz.plot_cv_scores(fold_rmse)
    viz.plot_train_vs_test(results)
    viz.plot_actual_vs_predicted(y_test.values, best_pipe.predict(X_test), best_name)
    viz.plot_depth_curve(depth_df)
    viz.plot_feature_importance(importance_df, best_name)

    # --- Save model + metadata -------------------------------------------
    joblib.dump(best_pipe, MODEL_PATH)
    metadata = {
        "model_name": best_name,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "selection_rule": "lowest mean 5-fold CV RMSE on the training set",
        "features": FEATURES,
        "target": TARGET,
        "target_scale": [0, 20],
        "dataset": "UCI Student Performance (Portuguese course, student-por.csv)",
        "cleaning_report": clean_report,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "metrics": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                    for k, v in best_row.to_dict().items()},
        "library_versions": {"scikit-learn": sklearn.__version__,
                             "pandas": pd.__version__, "numpy": np.__version__},
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    print(f"9) Saved model -> {MODEL_PATH.relative_to(MODEL_PATH.parent.parent)}")

    # --- Console summary ---------------------------------------------------
    cols = ["Model", "CV RMSE (mean)", "CV R2 (mean)", "Train RMSE", "Test MAE",
            "Test MSE", "Test RMSE", "Test R2", "Fit diagnosis"]
    print("\nModel comparison:")
    print(results[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
