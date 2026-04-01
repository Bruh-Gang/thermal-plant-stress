"""
visualize.py
============
Visualization utilities for the thermal plant stress pipeline.

Provides:
1. False-colour heatmap overlays on thermal images using COLORMAP_JET.
2. Time-series plots of mean temperature per treatment group.
3. Per-treatment heatmap mosaics for visual inspection.

All plots are saved to a configurable results directory.

Example usage (CLI):
    python src/visualize.py \
        --image_dir data/images \
        --features_csv data/features.csv \
        --output_dir results/

Example usage (Python API):
    from src.visualize import apply_heatmap_colormap, plot_temperature_time_series
    apply_heatmap_colormap("data/images/drought/img.jpg", "results/heatmaps/")
    plot_temperature_time_series("data/features.csv", "results/")
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns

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
TREATMENT_LABELS_DISPLAY = {
    "salicylic_acid": "Salicylic Acid",
    "abscisic_acid":  "Abscisic Acid",
    "drought":        "Drought",
    "water":          "Water (control)",
}
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# Heatmap overlay
# ---------------------------------------------------------------------------

def apply_heatmap_colormap(
    image_path: str,
    output_dir: str,
    colormap: int = cv2.COLORMAP_JET,
    filename_suffix: str = "_heatmap",
) -> Optional[str]:
    """Apply a false-colour heatmap overlay to a thermal image and save it.

    The image is loaded as grayscale, normalised to 8-bit, and a colour map
    is applied via ``cv2.applyColorMap``. The resulting RGB image is saved
    alongside a side-by-side comparison (original | heatmap) as a PNG.

    Parameters
    ----------
    image_path : str
        Path to the source thermal image.
    output_dir : str
        Directory in which to save the heatmap image.
    colormap : int, optional
        OpenCV colormap constant (default: ``cv2.COLORMAP_JET``).
    filename_suffix : str, optional
        Suffix appended to the stem of the saved filename (default: '_heatmap').

    Returns
    -------
    str or None
        Path to the saved heatmap image, or None on failure.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        logger.warning("Image not found: %s", image_path)
        return None

    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        logger.warning("Could not read image: %s", image_path)
        return None

    if img.ndim == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = img.copy()

    # Normalise to 8-bit for colormap application
    img_8u = cv2.normalize(img_gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    img_color = cv2.applyColorMap(img_8u, colormap)

    # Build side-by-side comparison
    img_gray_3ch = cv2.cvtColor(img_8u, cv2.COLOR_GRAY2BGR)
    comparison = np.hstack([img_gray_3ch, img_color])

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_filename = image_path.stem + filename_suffix + ".png"
    out_path = out_dir / out_filename

    cv2.imwrite(str(out_path), comparison)
    logger.info("Heatmap saved: %s", out_path)
    return str(out_path)


def batch_apply_heatmaps(
    image_dir: str,
    output_dir: str,
    colormap: int = cv2.COLORMAP_JET,
    recursive: bool = True,
) -> list:
    """Apply heatmap overlays to all thermal images in a directory.

    Parameters
    ----------
    image_dir : str
        Root directory containing thermal images.
    output_dir : str
        Directory to save heatmap outputs.
    colormap : int, optional
        OpenCV colormap constant (default: COLORMAP_JET).
    recursive : bool, optional
        Whether to recurse into sub-directories (default: True).

    Returns
    -------
    list of str
        Paths to all successfully saved heatmap files.
    """
    image_dir = Path(image_dir)
    glob_fn = image_dir.rglob if recursive else image_dir.glob
    image_paths = [p for p in glob_fn("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS]

    if not image_paths:
        logger.warning("No images found in %s", image_dir)
        return []

    logger.info("Applying heatmaps to %d images…", len(image_paths))
    saved = []
    for path in image_paths:
        # Preserve sub-directory structure under output_dir
        rel = path.relative_to(image_dir)
        sub_output = Path(output_dir) / rel.parent
        result = apply_heatmap_colormap(str(path), str(sub_output), colormap=colormap)
        if result:
            saved.append(result)

    return saved


# ---------------------------------------------------------------------------
# Time-series plot
# ---------------------------------------------------------------------------

def plot_temperature_time_series(
    features_csv: str,
    output_dir: str,
    temp_col: str = "mean_temp",
) -> Optional[str]:
    """Plot mean temperature over time for each treatment group.

    Reads the feature CSV produced by preprocess.py, groups rows by treatment,
    and plots a line chart of mean temperature vs. timestamp. One line is
    drawn per treatment group with shaded ± 1 standard deviation bands.

    Parameters
    ----------
    features_csv : str
        Path to the feature CSV (must contain 'treatment', 'timestamp',
        and a temperature column).
    output_dir : str
        Directory to save the output plot.
    temp_col : str, optional
        Name of the temperature column to plot (default: 'mean_temp').

    Returns
    -------
    str or None
        Path to the saved plot, or None on failure.
    """
    df = pd.read_csv(features_csv)
    if "treatment" not in df.columns or temp_col not in df.columns:
        logger.error("CSV must contain 'treatment' and '%s' columns.", temp_col)
        return None

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    treatments = df["treatment"].unique()

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_facecolor("#f8f9fa")
    fig.patch.set_facecolor("#f8f9fa")

    for treatment in sorted(treatments):
        color = TREATMENT_COLORS.get(treatment, "#888888")
        label = TREATMENT_LABELS_DISPLAY.get(treatment, treatment)
        subset = df[df["treatment"] == treatment].copy()

        if "timestamp" in subset.columns and subset["timestamp"].notna().any():
            subset = subset.sort_values("timestamp")
            x = subset["timestamp"]
        else:
            x = np.arange(len(subset))

        y = subset[temp_col].values
        y_roll_mean = pd.Series(y).rolling(window=3, min_periods=1, center=True).mean().values
        y_roll_std = pd.Series(y).rolling(window=3, min_periods=1, center=True).std().fillna(0).values

        ax.plot(x, y_roll_mean, label=label, color=color, linewidth=2.0, zorder=3)
        ax.fill_between(
            x, y_roll_mean - y_roll_std, y_roll_mean + y_roll_std,
            alpha=0.18, color=color, zorder=2,
        )

    if "timestamp" in df.columns and df["timestamp"].notna().any():
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        fig.autofmt_xdate()
        ax.set_xlabel("Time", fontsize=12)
    else:
        ax.set_xlabel("Image Index", fontsize=12)

    ax.set_ylabel(f"Mean Pixel Intensity (proxy for temperature)", fontsize=12)
    ax.set_title(
        "Time-Series of Canopy Temperature by Treatment Group",
        fontsize=14, fontweight="bold", pad=15,
    )
    ax.legend(fontsize=10, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.7)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "temperature_time_series.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Time-series plot saved: %s", out_path)
    return str(out_path)


# ---------------------------------------------------------------------------
# Treatment mosaic
# ---------------------------------------------------------------------------

def plot_treatment_mosaic(
    image_dir: str,
    output_dir: str,
    n_per_treatment: int = 4,
    colormap: int = cv2.COLORMAP_JET,
) -> Optional[str]:
    """Create a mosaic figure showing sample heatmap images per treatment.

    Selects up to `n_per_treatment` images from each treatment sub-directory,
    applies the JET colormap, and arranges them in a grid. Useful for a quick
    visual sanity check of the data.

    Parameters
    ----------
    image_dir : str
        Root directory containing treatment sub-directories.
    output_dir : str
        Directory to save the mosaic figure.
    n_per_treatment : int, optional
        Number of sample images to show per treatment group (default: 4).
    colormap : int, optional
        OpenCV colormap constant (default: COLORMAP_JET).

    Returns
    -------
    str or None
        Path to the saved mosaic PNG, or None if no images are found.
    """
    image_dir = Path(image_dir)
    treatments = sorted([d.name for d in image_dir.iterdir() if d.is_dir()])

    if not treatments:
        logger.warning("No treatment sub-directories found in %s", image_dir)
        return None

    n_cols = n_per_treatment
    n_rows = len(treatments)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle("Sample Thermal Images per Treatment (JET colormap)", fontsize=14, fontweight="bold")

    for row_idx, treatment in enumerate(treatments):
        treatment_dir = image_dir / treatment
        image_paths = sorted([
            p for p in treatment_dir.rglob("*")
            if p.suffix.lower() in SUPPORTED_EXTENSIONS
        ])[:n_per_treatment]

        for col_idx in range(n_cols):
            ax = axes[row_idx][col_idx]
            ax.axis("off")

            if col_idx == 0:
                label = TREATMENT_LABELS_DISPLAY.get(treatment, treatment)
                ax.set_ylabel(label, fontsize=9, rotation=90, labelpad=5)

            if col_idx < len(image_paths):
                img = cv2.imread(str(image_paths[col_idx]), cv2.IMREAD_UNCHANGED)
                if img is not None:
                    if img.ndim == 3:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    img_8u = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    img_color = cv2.applyColorMap(img_8u, colormap)
                    img_rgb = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
                    ax.imshow(img_rgb)
                    ax.set_title(image_paths[col_idx].name[:20], fontsize=6, pad=2)

    plt.tight_layout()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "treatment_mosaic.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Treatment mosaic saved: %s", out_path)
    return str(out_path)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate thermal image visualizations for plant stress analysis.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        required=True,
        help="Root directory containing thermal images.",
    )
    parser.add_argument(
        "--features_csv",
        type=str,
        required=True,
        help="Path to the feature CSV (for time-series plot).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/",
        help="Directory to save output plots.",
    )
    parser.add_argument(
        "--heatmaps",
        action="store_true",
        help="Generate individual heatmap overlays for all images.",
    )
    parser.add_argument(
        "--mosaic",
        action="store_true",
        help="Generate a treatment mosaic figure.",
    )
    return parser


def main() -> None:
    """CLI entry point for visualization generation."""
    parser = _build_parser()
    args = parser.parse_args()

    # Time-series plot (always generated)
    plot_temperature_time_series(args.features_csv, args.output_dir)

    # Optional: heatmap overlays
    if args.heatmaps:
        heatmap_out = Path(args.output_dir) / "heatmaps"
        batch_apply_heatmaps(args.image_dir, str(heatmap_out))

    # Optional: treatment mosaic
    if args.mosaic:
        plot_treatment_mosaic(args.image_dir, args.output_dir)

    logger.info("Visualization complete. Outputs saved to %s", args.output_dir)


if __name__ == "__main__":
    main()
