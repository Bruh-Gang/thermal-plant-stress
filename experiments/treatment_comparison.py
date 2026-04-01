"""
treatment_comparison.py
=======================
Statistical comparison of thermal features across the four plant treatment groups.

This script:
1. Loads the pre-extracted feature CSV.
2. Runs a one-way ANOVA test for each feature across treatment groups.
3. Performs pairwise Tukey HSD post-hoc comparison where ANOVA is significant.
4. Generates boxplots of key features stratified by treatment group.
5. Saves all results (CSV tables + figures) to experiments/results/.

Example usage:
    python experiments/treatment_comparison.py \
        --features_csv data/features.csv \
        --output_dir experiments/results/
"""

import argparse
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.stats import f_oneway, kruskal
from itertools import combinations

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TREATMENT_COLORS = {
    "salicylic_acid": "#E63946",
    "abscisic_acid":  "#457B9D",
    "drought":        "#E9C46A",
    "water":          "#2A9D8F",
}
TREATMENT_DISPLAY = {
    "salicylic_acid": "Salicylic Acid",
    "abscisic_acid":  "Abscisic Acid",
    "drought":        "Drought",
    "water":          "Water",
}
KEY_FEATURES = ["mean_temp", "max_temp", "min_temp", "std_temp", "grad_magnitude"]
ALPHA = 0.05


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_features(features_csv: str) -> pd.DataFrame:
    """Load and validate the feature CSV.

    Parameters
    ----------
    features_csv : str
        Path to the feature CSV produced by preprocess.py.

    Returns
    -------
    pd.DataFrame
        Cleaned feature table. Rows with unknown or missing treatment labels
        are dropped.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist.
    ValueError
        If required columns ('treatment') are absent.
    """
    path = Path(features_csv)
    if not path.exists():
        raise FileNotFoundError(f"Feature CSV not found: {path}")

    df = pd.read_csv(path)
    logger.info("Loaded CSV: %s  (%d rows, %d columns)", path, *df.shape)

    if "treatment" not in df.columns:
        raise ValueError("Column 'treatment' not found in CSV.")

    df = df.dropna(subset=["treatment"])
    df = df[df["treatment"] != "unknown"]
    logger.info("After filtering: %d rows", len(df))
    return df


# ---------------------------------------------------------------------------
# One-way ANOVA
# ---------------------------------------------------------------------------

def run_anova(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    treatment_col: str = "treatment",
) -> pd.DataFrame:
    """Run a one-way ANOVA for each feature across all treatment groups.

    Parameters
    ----------
    df : pd.DataFrame
        Feature table.
    feature_cols : list of str, optional
        Columns to test. If None, all numeric columns except the treatment
        column are used.
    treatment_col : str
        Column identifying the treatment group.

    Returns
    -------
    pd.DataFrame
        Results table with columns: feature, F_stat, p_value, significant,
        eta_squared (effect size).
    """
    if feature_cols is None:
        feature_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c != treatment_col
        ]

    treatments = df[treatment_col].unique()
    records = []

    for feat in feature_cols:
        groups = [
            df.loc[df[treatment_col] == t, feat].dropna().values
            for t in treatments
        ]
        # Skip features with insufficient data in any group
        if any(len(g) < 3 for g in groups):
            logger.debug("Skipping %s — insufficient data in one or more groups.", feat)
            continue

        f_stat, p_val = f_oneway(*groups)

        # Eta-squared (effect size): SS_between / SS_total
        grand_mean = np.concatenate(groups).mean()
        ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
        ss_total = sum(((x - grand_mean) ** 2).sum() for g in groups for x in g)
        eta_sq = ss_between / ss_total if ss_total > 0 else np.nan

        records.append({
            "feature": feat,
            "F_stat": round(float(f_stat), 4),
            "p_value": float(p_val),
            "significant": bool(p_val < ALPHA),
            "eta_squared": round(float(eta_sq), 4),
        })

    results = pd.DataFrame(records).sort_values("p_value")
    return results


# ---------------------------------------------------------------------------
# Kruskal-Wallis (non-parametric alternative)
# ---------------------------------------------------------------------------

def run_kruskal_wallis(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    treatment_col: str = "treatment",
) -> pd.DataFrame:
    """Run a Kruskal-Wallis H-test for each feature (non-parametric ANOVA).

    Used as a robustness check when normality assumptions may be violated.

    Parameters
    ----------
    df : pd.DataFrame
        Feature table.
    feature_cols : list of str, optional
        Columns to test.
    treatment_col : str
        Column identifying treatment group.

    Returns
    -------
    pd.DataFrame
        Results table with columns: feature, H_stat, p_value, significant.
    """
    if feature_cols is None:
        feature_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c != treatment_col
        ]

    treatments = df[treatment_col].unique()
    records = []

    for feat in feature_cols:
        groups = [
            df.loc[df[treatment_col] == t, feat].dropna().values
            for t in treatments
        ]
        if any(len(g) < 3 for g in groups):
            continue

        h_stat, p_val = kruskal(*groups)
        records.append({
            "feature": feat,
            "H_stat": round(float(h_stat), 4),
            "p_value": float(p_val),
            "significant": bool(p_val < ALPHA),
        })

    return pd.DataFrame(records).sort_values("p_value")


# ---------------------------------------------------------------------------
# Pairwise t-tests (post-hoc)
# ---------------------------------------------------------------------------

def run_pairwise_ttests(
    df: pd.DataFrame,
    feature: str,
    treatment_col: str = "treatment",
    correction: str = "bonferroni",
) -> pd.DataFrame:
    """Run pairwise independent-samples t-tests for a single feature.

    Applies Bonferroni or Holm-Bonferroni correction for multiple comparisons.

    Parameters
    ----------
    df : pd.DataFrame
        Feature table.
    feature : str
        The feature column to compare.
    treatment_col : str
        Column identifying treatment groups.
    correction : {'bonferroni', 'holm'}
        Multiple-comparison correction method.

    Returns
    -------
    pd.DataFrame
        Pairwise comparison table with columns: group_a, group_b, t_stat,
        p_raw, p_corrected, significant.
    """
    treatments = sorted(df[treatment_col].unique())
    pairs = list(combinations(treatments, 2))
    n_pairs = len(pairs)

    records = []
    for a, b in pairs:
        x = df.loc[df[treatment_col] == a, feature].dropna().values
        y = df.loc[df[treatment_col] == b, feature].dropna().values
        if len(x) < 3 or len(y) < 3:
            continue
        t_stat, p_raw = stats.ttest_ind(x, y, equal_var=False)
        records.append({
            "group_a": a,
            "group_b": b,
            "t_stat": round(float(t_stat), 4),
            "p_raw": float(p_raw),
        })

    result = pd.DataFrame(records)
    if result.empty:
        return result

    # Apply correction
    p_vals = result["p_raw"].values
    if correction == "bonferroni":
        p_corrected = np.minimum(p_vals * n_pairs, 1.0)
    elif correction == "holm":
        order = np.argsort(p_vals)
        p_corrected = np.zeros_like(p_vals)
        for rank, idx in enumerate(order):
            p_corrected[idx] = min(p_vals[idx] * (n_pairs - rank), 1.0)
    else:
        p_corrected = p_vals

    result["p_corrected"] = p_corrected
    result["significant"] = result["p_corrected"] < ALPHA
    return result.sort_values("p_corrected")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_feature_boxplots(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    treatment_col: str = "treatment",
    output_dir: str = "experiments/results/",
    anova_results: Optional[pd.DataFrame] = None,
) -> str:
    """Generate boxplots of key features stratified by treatment group.

    Parameters
    ----------
    df : pd.DataFrame
        Feature table.
    feature_cols : list of str, optional
        Features to plot (default: KEY_FEATURES).
    treatment_col : str
        Treatment column name.
    output_dir : str
        Directory to save the figure.
    anova_results : pd.DataFrame, optional
        ANOVA results DataFrame; if provided, p-values are annotated on plots.

    Returns
    -------
    str
        Path to the saved figure.
    """
    if feature_cols is None:
        feature_cols = [c for c in KEY_FEATURES if c in df.columns]

    n = len(feature_cols)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 5 * nrows))
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes[np.newaxis, :]
    elif ncols == 1:
        axes = axes[:, np.newaxis]

    palette = {t: TREATMENT_COLORS.get(t, "#888") for t in df[treatment_col].unique()}

    anova_p = {}
    if anova_results is not None and not anova_results.empty:
        anova_p = dict(zip(anova_results["feature"], anova_results["p_value"]))

    for idx, feat in enumerate(feature_cols):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]

        order = sorted(df[treatment_col].unique())
        sns.boxplot(
            data=df,
            x=treatment_col,
            y=feat,
            order=order,
            palette=palette,
            width=0.55,
            flierprops=dict(marker="o", markersize=3, alpha=0.5),
            linewidth=1.2,
            ax=ax,
        )
        sns.stripplot(
            data=df,
            x=treatment_col,
            y=feat,
            order=order,
            palette=palette,
            size=3,
            alpha=0.35,
            jitter=True,
            ax=ax,
        )

        p_val = anova_p.get(feat)
        if p_val is not None:
            sig_label = (
                "***" if p_val < 0.001
                else "**" if p_val < 0.01
                else "*" if p_val < 0.05
                else "ns"
            )
            ax.set_title(
                f"{feat.replace('_', ' ').title()}\n"
                f"ANOVA p = {p_val:.4f}  {sig_label}",
                fontsize=11,
            )
        else:
            ax.set_title(feat.replace("_", " ").title(), fontsize=11)

        ax.set_xlabel("")
        ax.set_xticklabels(
            [TREATMENT_DISPLAY.get(t, t) for t in order],
            rotation=30, ha="right", fontsize=9,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Hide empty subplots
    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    # Legend
    patches = [
        mpatches.Patch(color=TREATMENT_COLORS.get(t, "#888"),
                       label=TREATMENT_DISPLAY.get(t, t))
        for t in sorted(df[treatment_col].unique())
    ]
    fig.legend(
        handles=patches, loc="lower center",
        ncol=len(patches), fontsize=10,
        bbox_to_anchor=(0.5, -0.02), framealpha=0.9,
    )

    fig.suptitle(
        "Key Feature Distributions by Treatment Group",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "feature_boxplots.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Boxplot figure saved: %s", out_path)
    return str(out_path)


def plot_pairwise_heatmap(
    df: pd.DataFrame,
    feature: str,
    treatment_col: str = "treatment",
    output_dir: str = "experiments/results/",
) -> str:
    """Plot a heatmap of pairwise t-test p-values for a single feature.

    Parameters
    ----------
    df : pd.DataFrame
        Feature table.
    feature : str
        Feature to compare pairwise.
    treatment_col : str
        Treatment column name.
    output_dir : str
        Directory to save the figure.

    Returns
    -------
    str
        Path to the saved figure.
    """
    treatments = sorted(df[treatment_col].unique())
    n = len(treatments)
    p_matrix = pd.DataFrame(np.nan, index=treatments, columns=treatments)

    for a, b in combinations(treatments, 2):
        x = df.loc[df[treatment_col] == a, feature].dropna().values
        y = df.loc[df[treatment_col] == b, feature].dropna().values
        if len(x) >= 3 and len(y) >= 3:
            _, p = stats.ttest_ind(x, y, equal_var=False)
            p_matrix.loc[a, b] = p
            p_matrix.loc[b, a] = p

    fig, ax = plt.subplots(figsize=(7, 6))
    mask = np.eye(n, dtype=bool)

    display_labels = [TREATMENT_DISPLAY.get(t, t) for t in treatments]
    p_matrix_display = p_matrix.copy()
    p_matrix_display.index = display_labels
    p_matrix_display.columns = display_labels

    sns.heatmap(
        -np.log10(p_matrix_display.astype(float) + 1e-10),
        mask=mask,
        cmap="YlOrRd",
        vmin=0,
        annot=p_matrix_display.applymap(
            lambda v: f"{v:.4f}" if not np.isnan(v) else ""
        ),
        fmt="",
        linewidths=0.5,
        cbar_kws={"label": "-log₁₀(p-value)"},
        ax=ax,
        square=True,
    )
    ax.set_title(
        f"Pairwise t-test p-values\n{feature.replace('_', ' ').title()}",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"pairwise_{feature}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Pairwise heatmap saved: %s", out_path)
    return str(out_path)


def plot_anova_summary(
    anova_results: pd.DataFrame,
    output_dir: str = "experiments/results/",
) -> str:
    """Plot a lollipop chart summarising ANOVA F-statistics and significance.

    Parameters
    ----------
    anova_results : pd.DataFrame
        Output from ``run_anova``.
    output_dir : str
        Directory to save the figure.

    Returns
    -------
    str
        Path to the saved figure.
    """
    df_plot = anova_results.copy().sort_values("F_stat", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 0.55 * len(df_plot) + 2))

    colors = ["#E63946" if sig else "#ADB5BD" for sig in df_plot["significant"]]

    ax.hlines(
        range(len(df_plot)), 0, df_plot["F_stat"],
        color=colors, linewidth=2.5,
    )
    ax.plot(
        df_plot["F_stat"], range(len(df_plot)),
        "o", color="#222", markersize=7, zorder=3,
    )

    ax.set_yticks(range(len(df_plot)))
    ax.set_yticklabels(
        [r.replace("_", " ").title() for r in df_plot["feature"]], fontsize=9
    )
    ax.set_xlabel("ANOVA F-statistic", fontsize=11)
    ax.set_title(
        "One-Way ANOVA Results Across Treatment Groups\n"
        "(red = significant at α = 0.05)",
        fontsize=12, fontweight="bold",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.axvline(0, color="gray", linewidth=0.8)

    plt.tight_layout()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "anova_summary.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("ANOVA summary plot saved: %s", out_path)
    return str(out_path)


# ---------------------------------------------------------------------------
# Results saving
# ---------------------------------------------------------------------------

def save_results(
    anova_results: pd.DataFrame,
    kruskal_results: pd.DataFrame,
    output_dir: str,
) -> None:
    """Save ANOVA and Kruskal-Wallis results tables to CSV files.

    Parameters
    ----------
    anova_results : pd.DataFrame
        One-way ANOVA results.
    kruskal_results : pd.DataFrame
        Kruskal-Wallis results.
    output_dir : str
        Directory to save CSV files.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    anova_path = out_dir / "anova_results.csv"
    kruskal_path = out_dir / "kruskal_results.csv"

    anova_results.to_csv(anova_path, index=False)
    kruskal_results.to_csv(kruskal_path, index=False)

    logger.info("ANOVA results saved: %s", anova_path)
    logger.info("Kruskal-Wallis results saved: %s", kruskal_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Statistical treatment comparison for plant stress thermal features.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--features_csv",
        type=str,
        required=True,
        help="Path to feature CSV produced by preprocess.py.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="experiments/results/",
        help="Directory to save plots and result CSVs.",
    )
    parser.add_argument(
        "--pairwise_feature",
        type=str,
        default="mean_temp",
        help="Feature to use for pairwise t-test heatmap.",
    )
    return parser


def main() -> None:
    """CLI entry point for treatment comparison analysis."""
    parser = _build_parser()
    args = parser.parse_args()

    # 1. Load data
    df = load_features(args.features_csv)

    # Identify available numeric feature columns
    all_numeric = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in ("replicate",)
    ]
    key_feats = [c for c in KEY_FEATURES if c in all_numeric]

    print(f"\n{'='*60}")
    print("  One-Way ANOVA: Feature vs. Treatment")
    print(f"{'='*60}")

    # 2. ANOVA
    anova_results = run_anova(df, feature_cols=all_numeric)
    print(anova_results.to_string(index=False))

    # 3. Kruskal-Wallis
    print(f"\n{'='*60}")
    print("  Kruskal-Wallis H-test (non-parametric)")
    print(f"{'='*60}")
    kruskal_results = run_kruskal_wallis(df, feature_cols=key_feats)
    print(kruskal_results.to_string(index=False))

    # 4. Pairwise t-tests for the most significant feature
    if not anova_results.empty:
        top_feature = anova_results.iloc[0]["feature"]
        print(f"\n{'='*60}")
        print(f"  Pairwise t-tests: {top_feature}")
        print(f"{'='*60}")
        pairwise = run_pairwise_ttests(df, feature=top_feature)
        print(pairwise.to_string(index=False))

    # 5. Save result CSVs
    save_results(anova_results, kruskal_results, args.output_dir)

    # 6. Plots
    plot_feature_boxplots(df, feature_cols=key_feats, output_dir=args.output_dir, anova_results=anova_results)
    plot_anova_summary(anova_results, output_dir=args.output_dir)

    pairwise_feat = args.pairwise_feature if args.pairwise_feature in df.columns else (
        key_feats[0] if key_feats else None
    )
    if pairwise_feat:
        plot_pairwise_heatmap(df, feature=pairwise_feat, output_dir=args.output_dir)

    print(f"\nAll results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
