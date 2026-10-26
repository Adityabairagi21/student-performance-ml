"""
All charts for the project (EDA + model evaluation).

Each function draws one figure, saves it as a PNG in reports/figures/ and
returns the matplotlib Figure so the notebook can display it inline.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, NUMERIC_FEATURES, STUDYTIME_LABELS, TARGET

# ---------------------------------------------------------------------------
# Consistent, colour-blind-checked style
# ---------------------------------------------------------------------------
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
PRIMARY = "#2a78d6"   # used for single-series charts
SECONDARY = "#eb6834"

# Each model always gets the same colour, in every chart.
MODEL_COLORS = {
    "Linear Regression": "#2a78d6",
    "Decision Tree": "#eb6834",
    "Random Forest": "#1baf7a",
    "Gradient Boosting": "#eda100",
}

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.size": 10,
    "legend.frameon": False,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def _save(fig: plt.Figure, name: str, out_dir: Path = FIGURES_DIR) -> plt.Figure:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / name)
    return fig


def _bar_labels(ax, bars, fmt="{:.2f}"):
    """Write each bar's value above it (so colour is never the only cue)."""
    for bar in bars:
        h = bar.get_height()
        ax.annotate(fmt.format(h), (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=INK)


# ---------------------------------------------------------------------------
# EDA charts
# ---------------------------------------------------------------------------
def plot_target_distribution(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = df[TARGET].value_counts().sort_index()
    ax.bar(counts.index, counts.values, width=0.8, color=PRIMARY, edgecolor=SURFACE, linewidth=2)
    ax.axvline(df[TARGET].mean(), color=INK_SECONDARY, linestyle="--", linewidth=1.5)
    ax.annotate(f"mean = {df[TARGET].mean():.1f}", (df[TARGET].mean(), counts.max()),
                xytext=(6, -4), textcoords="offset points", color=INK_SECONDARY)
    ax.set(title="Distribution of final grade (G3)", xlabel="Final grade (0-20)",
           ylabel="Number of students")
    ax.grid(axis="x", visible=False)
    return _save(fig, "01_target_distribution.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    cols = NUMERIC_FEATURES + [TARGET]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                center=0, linewidths=1, linecolor=SURFACE, ax=ax,
                annot_kws={"size": 8}, cbar_kws={"label": "Pearson correlation"})
    ax.set_title("Correlation between numeric features and G3")
    ax.grid(False)
    return _save(fig, "02_correlation_heatmap.png")


def plot_previous_grades_vs_final(df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, col in zip(axes, ["G1", "G2"]):
        # small jitter so overlapping integer grades are visible
        rng = np.random.default_rng(0)
        x = df[col] + rng.uniform(-0.2, 0.2, len(df))
        ax.scatter(x, df[TARGET], s=14, alpha=0.45, color=PRIMARY, edgecolors="none")
        r = df[[col, TARGET]].corr().iloc[0, 1]
        ax.set(title=f"{col} vs final grade  (r = {r:.2f})", xlabel=f"{col} (0-20)")
    axes[0].set_ylabel("Final grade G3")
    return _save(fig, "03_previous_grades_vs_final.png")


def plot_feature_boxplots(df: pd.DataFrame) -> plt.Figure:
    """Final grade broken down by study time, failures and higher-education goal."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    box_kw = dict(color=PRIMARY, linewidth=1.2, fliersize=3)

    sns.boxplot(data=df, x="studytime", y=TARGET, ax=axes[0], **box_kw)
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels([STUDYTIME_LABELS[i].replace(" hours", "h") for i in range(1, 5)],
                            fontsize=8)
    axes[0].set(title="By weekly study time", xlabel="", ylabel="Final grade G3")

    sns.boxplot(data=df, x="failures", y=TARGET, ax=axes[1], **box_kw)
    axes[1].set_xticks(axes[1].get_xticks(),
                       [f"{float(t.get_text()):.0f}" for t in axes[1].get_xticklabels()])
    axes[1].set(title="By past class failures", xlabel="Failures (3 = 3 or more)", ylabel="")

    sns.boxplot(data=df, x="higher", y=TARGET, order=["no", "yes"], ax=axes[2], **box_kw)
    axes[2].set(title="Wants higher education?", xlabel="", ylabel="")
    for ax in axes:
        ax.grid(axis="x", visible=False)
    return _save(fig, "04_grade_by_category.png")


def plot_absences(df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(df["absences"], bins=30, color=PRIMARY, edgecolor=SURFACE, linewidth=1)
    axes[0].set(title="Absences are heavily right-skewed", xlabel="Number of absences",
                ylabel="Number of students")
    axes[1].scatter(df["absences"], df[TARGET], s=14, alpha=0.45, color=PRIMARY, edgecolors="none")
    r = df[["absences", TARGET]].corr().iloc[0, 1]
    axes[1].set(title=f"Absences vs final grade  (r = {r:.2f})", xlabel="Number of absences",
                ylabel="Final grade G3")
    return _save(fig, "05_absences.png")


# ---------------------------------------------------------------------------
# Model evaluation charts
# ---------------------------------------------------------------------------
def plot_model_comparison(results: pd.DataFrame) -> plt.Figure:
    """Test RMSE, test MAE and test R² for every model, side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    names = results["Model"].tolist()
    colors = [MODEL_COLORS[n] for n in names]
    specs = [("Test RMSE", "Test RMSE (lower is better)"),
             ("Test MAE", "Test MAE (lower is better)"),
             ("Test R2", "Test R² (higher is better)")]
    for ax, (col, title) in zip(axes, specs):
        bars = ax.bar(names, results[col], color=colors, width=0.6,
                      edgecolor=SURFACE, linewidth=2)
        _bar_labels(ax, bars, "{:.3f}")
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=15, labelcolor=INK_SECONDARY)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.15)
    return _save(fig, "06_model_comparison_test.png")


def plot_cv_scores(cv_fold_rmse: dict[str, np.ndarray]) -> plt.Figure:
    """Box plot of the 5 cross-validation RMSE values for each model."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    names = list(cv_fold_rmse)
    bp = ax.boxplot([cv_fold_rmse[n] for n in names], patch_artist=True, widths=0.5,
                    medianprops=dict(color=INK, linewidth=1.5))
    ax.set_xticks(range(1, len(names) + 1), names)
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(MODEL_COLORS[n])
        patch.set_alpha(0.75)
    for i, n in enumerate(names, start=1):
        ax.scatter(np.full(len(cv_fold_rmse[n]), i), cv_fold_rmse[n], s=18,
                   color=INK, zorder=3)
        ax.annotate(f"mean {np.mean(cv_fold_rmse[n]):.3f}", (i, np.max(cv_fold_rmse[n])),
                    xytext=(0, 8), textcoords="offset points", ha="center", color=INK, fontsize=9)
    ax.set(title="5-fold cross-validation RMSE on the training set (lower is better)",
           ylabel="RMSE (grade points)")
    ax.tick_params(axis="x", labelcolor=INK_SECONDARY)
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.15)
    return _save(fig, "07_cv_rmse_boxplot.png")


def plot_train_vs_test(results: pd.DataFrame) -> plt.Figure:
    """Grouped bars: training RMSE vs cross-validation RMSE vs test RMSE."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(results))
    w = 0.26
    groups = [("Train RMSE", "Training set", "#2a78d6"),
              ("CV RMSE (mean)", "Cross-validation", "#eb6834"),
              ("Test RMSE", "Test set", "#1baf7a")]
    for i, (col, label, color) in enumerate(groups):
        bars = ax.bar(x + (i - 1) * w, results[col], w, label=label, color=color,
                      edgecolor=SURFACE, linewidth=2)
        _bar_labels(ax, bars)
    ax.set_xticks(x, results["Model"])
    ax.tick_params(axis="x", labelcolor=INK_SECONDARY)
    ax.set(title="Training vs validation vs test error (a big gap = overfitting)",
           ylabel="RMSE (grade points)")
    ax.legend(loc="upper left", ncol=3)
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.18)
    return _save(fig, "08_train_vs_test_rmse.png")


def plot_actual_vs_predicted(y_true, y_pred, model_name: str) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(y_true, y_pred, s=18, alpha=0.6, color=PRIMARY, edgecolors="none")
    lims = [min(np.min(y_true), np.min(y_pred)) - 1, max(np.max(y_true), np.max(y_pred)) + 1]
    axes[0].plot(lims, lims, color=INK_SECONDARY, linestyle="--", linewidth=1.5)
    axes[0].text(0.98, 0.04, "dashed line = perfect prediction", transform=axes[0].transAxes,
                 ha="right", color=INK_SECONDARY)
    fig.suptitle(f"{model_name} on the held-out test set", x=0.01, ha="left",
                 fontsize=14, fontweight="bold", color=INK)
    axes[0].set(title="Actual vs predicted",
                xlabel="Actual G3", ylabel="Predicted G3", xlim=lims, ylim=lims)

    residuals = np.asarray(y_true) - np.asarray(y_pred)
    axes[1].scatter(y_pred, residuals, s=18, alpha=0.6, color=PRIMARY, edgecolors="none")
    axes[1].axhline(0, color=INK_SECONDARY, linestyle="--", linewidth=1.5)
    axes[1].set(title="Residuals (actual - predicted)", xlabel="Predicted G3",
                ylabel="Residual (grade points)")
    return _save(fig, "09_actual_vs_predicted.png")


def plot_depth_curve(depth_df: pd.DataFrame) -> plt.Figure:
    """Decision-tree depth sweep: shows under- and over-fitting in one picture."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(depth_df["max_depth"], depth_df["train_rmse"], marker="o", markersize=6,
            linewidth=2, color=PRIMARY, label="Training RMSE")
    ax.plot(depth_df["max_depth"], depth_df["cv_rmse"], marker="o", markersize=6,
            linewidth=2, color=SECONDARY, label="Cross-validation RMSE")
    best = depth_df.loc[depth_df["cv_rmse"].idxmin()]
    ax.annotate(f"lowest CV error at depth {int(best['max_depth'])}",
                (best["max_depth"], best["cv_rmse"]), xytext=(25, -45),
                textcoords="offset points", color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set(title="Decision Tree: model complexity vs error",
           xlabel="max_depth (tree complexity)", ylabel="RMSE (grade points)")
    ax.text(0.01, 0.45, "← underfitting", transform=ax.transAxes, color=MUTED)
    ax.text(0.99, 0.45, "overfitting →", transform=ax.transAxes, color=MUTED, ha="right")
    ax.legend(loc="lower left")
    return _save(fig, "10_decision_tree_depth_curve.png")


def plot_feature_importance(importance_df: pd.DataFrame, model_name: str) -> plt.Figure:
    df = importance_df.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(df["feature"], df["importance_mean"], xerr=df["importance_std"],
            color=PRIMARY, height=0.6, edgecolor=SURFACE, linewidth=2,
            error_kw=dict(ecolor=MUTED, lw=1))
    for y, (v, sd) in enumerate(zip(df["importance_mean"], df["importance_std"])):
        ax.annotate(f"{v:.3f}", (max(v, 0) + sd, y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set(title=f"{model_name}: permutation importance (test set)",
           xlabel="Increase in RMSE when the feature is shuffled")
    ax.tick_params(axis="y", labelcolor=INK_SECONDARY)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15)
    return _save(fig, "11_feature_importance.png")
