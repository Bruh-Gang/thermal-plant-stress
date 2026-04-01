"""
preprocess.py
=============
Thermal image preprocessing and feature extraction for the plant stress
classification pipeline.

Reads thermal images (.jpg, .png, .tif) from a directory, extracts a set of
statistical and spatial features from each image, parses timestamps from
filenames, and returns a pandas DataFrame suitable for downstream ML training.

Filename convention expected:
    {treatment}_{YYYYMMDD}_{HHMMSS}_{replicate}.{ext}

Example usage (CLI):
    python src/preprocess.py --image_dir data/images --output_csv data/features.csv

Example usage (Python API):
    from src.preprocess import extract_features_from_directory, normalize_features
    df = extract_features_from_directory("data/images")
    df_norm = normalize_features(df)
"""

import os
import re
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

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
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
HIST_BINS = 8
FILENAME_PATTERN = re.compile(
    r"^(?P<treatment>[a-z_]+)_(?P<date>\d{8})_(?P<time>\d{6})_(?P<replicate>[a-zA-Z0-9]+)\."
    r"(?:jpg|jpeg|png|tif|tiff)$",
    re.IGNORECASE,
)
TREATMENT_LABELS = ["salicylic_acid", "abscisic_acid", "drought", "water"]


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def load_thermal_image(image_path: str) -> Optional[np.ndarray]:
    """Load a thermal image and convert it to a float32 grayscale array.

    The image is loaded via OpenCV, converted to grayscale if it is in colour,
    and cast to float32. Pixel values are left in the native range of the
    stored image (0–255 for 8-bit, 0–65535 for 16-bit) without further
    normalisation so that raw intensity statistics remain physically
    meaningful.

    Parameters
    ----------
    image_path : str
        Absolute or relative path to the image file.

    Returns
    -------
    np.ndarray or None
        Float32 grayscale array with shape (H, W), or None if the file
        cannot be read.
    """
    path = str(image_path)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if img is None:
        logger.warning("Could not read image: %s", path)
        return None

    # Convert colour images to grayscale
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return img.astype(np.float32)


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def compute_sobel_gradient_magnitude(img: np.ndarray) -> float:
    """Compute the mean Sobel gradient magnitude of a grayscale image.

    Sobel operators are applied in the x and y directions separately, then
    combined as sqrt(Gx² + Gy²). The mean of the resulting map is returned as
    a scalar feature representing the overall spatial heterogeneity of the
    thermal field — high values indicate patchy stomatal closure patterns
    characteristic of ABA and salicylic acid treatments.

    Parameters
    ----------
    img : np.ndarray
        Float32 grayscale image array.

    Returns
    -------
    float
        Mean gradient magnitude across all pixels.
    """
    img_8u = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    grad_x = cv2.Sobel(img_8u, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img_8u, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
    return float(np.mean(magnitude))


def compute_histogram_features(img: np.ndarray, n_bins: int = HIST_BINS) -> List[float]:
    """Compute a normalised intensity histogram of the image.

    The histogram captures the shape of the temperature distribution — e.g.
    drought stress produces a broader, right-shifted distribution relative to
    the well-watered control. Histogram bins are normalised to sum to 1.0.

    Parameters
    ----------
    img : np.ndarray
        Float32 grayscale image array.
    n_bins : int, optional
        Number of histogram bins (default: 8).

    Returns
    -------
    list of float
        Normalised histogram counts, length == n_bins.
    """
    flat = img.flatten()
    hist, _ = np.histogram(flat, bins=n_bins, range=(flat.min(), flat.max()))
    total = hist.sum()
    if total > 0:
        hist = hist / total
    return hist.tolist()


def extract_features_from_image(img: np.ndarray) -> dict:
    """Extract the full feature vector from a single thermal image array.

    Features computed:
    - mean_temp      : mean pixel intensity
    - max_temp       : maximum pixel intensity
    - min_temp       : minimum pixel intensity
    - std_temp       : standard deviation of pixel intensities
    - grad_magnitude : mean Sobel gradient magnitude
    - hist_bin_0 … hist_bin_N : normalised intensity histogram bins

    Parameters
    ----------
    img : np.ndarray
        Float32 grayscale image array with shape (H, W).

    Returns
    -------
    dict
        Dictionary mapping feature names to scalar float values.
    """
    features: dict = {}

    features["mean_temp"] = float(np.mean(img))
    features["max_temp"] = float(np.max(img))
    features["min_temp"] = float(np.min(img))
    features["std_temp"] = float(np.std(img))
    features["grad_magnitude"] = compute_sobel_gradient_magnitude(img)

    hist_features = compute_histogram_features(img)
    for i, val in enumerate(hist_features):
        features[f"hist_bin_{i}"] = val

    return features


# ---------------------------------------------------------------------------
# Filename parsing
# ---------------------------------------------------------------------------

def parse_filename_metadata(filename: str) -> dict:
    """Parse treatment label, timestamp, and replicate from an image filename.

    Expected pattern:
        {treatment}_{YYYYMMDD}_{HHMMSS}_{replicate}.{ext}

    If the filename does not match the pattern, the function returns a dict
    with treatment='unknown', timestamp=NaT, and replicate='unknown' so that
    the row is still included in the feature table (with a warning).

    Parameters
    ----------
    filename : str
        Basename of the image file (e.g. 'drought_20240601_090000_rep1.jpg').

    Returns
    -------
    dict
        Keys: 'treatment' (str), 'timestamp' (pd.Timestamp or NaT),
        'replicate' (str).
    """
    basename = os.path.basename(filename)
    match = FILENAME_PATTERN.match(basename)

    if match is None:
        logger.warning("Filename does not match expected pattern: %s", basename)
        return {"treatment": "unknown", "timestamp": pd.NaT, "replicate": "unknown"}

    treatment = match.group("treatment").lower()
    date_str = match.group("date")
    time_str = match.group("time")
    replicate = match.group("replicate")

    try:
        timestamp = pd.Timestamp(datetime.strptime(date_str + time_str, "%Y%m%d%H%M%S"))
    except ValueError:
        logger.warning("Could not parse timestamp from filename: %s", basename)
        timestamp = pd.NaT

    return {"treatment": treatment, "timestamp": timestamp, "replicate": replicate}


# ---------------------------------------------------------------------------
# Directory-level extraction
# ---------------------------------------------------------------------------

def extract_features_from_directory(
    image_dir: str,
    recursive: bool = True,
) -> pd.DataFrame:
    """Walk an image directory, extract features from every thermal image found.

    The function recurses into sub-directories (e.g. one per treatment) when
    `recursive=True`. Each image produces one row in the returned DataFrame.

    Parameters
    ----------
    image_dir : str
        Path to the root directory containing thermal images.
    recursive : bool, optional
        Whether to recurse into sub-directories (default: True).

    Returns
    -------
    pd.DataFrame
        Feature table with one row per image. Columns: filename, treatment,
        timestamp, replicate, mean_temp, max_temp, min_temp, std_temp,
        grad_magnitude, hist_bin_0 … hist_bin_{N-1}.
    """
    image_dir = Path(image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    # Collect all image paths
    if recursive:
        image_paths = [
            p for p in image_dir.rglob("*")
            if p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
    else:
        image_paths = [
            p for p in image_dir.iterdir()
            if p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

    if not image_paths:
        logger.warning("No images found in directory: %s", image_dir)
        return pd.DataFrame()

    logger.info("Found %d images in %s", len(image_paths), image_dir)

    records = []
    for path in tqdm(image_paths, desc="Extracting features", unit="img"):
        img = load_thermal_image(path)
        if img is None:
            continue

        meta = parse_filename_metadata(path.name)
        feat = extract_features_from_image(img)

        record = {"filename": path.name}
        record.update(meta)
        record.update(feat)
        records.append(record)

    if not records:
        logger.error("No features could be extracted.")
        return pd.DataFrame()

    df = pd.DataFrame(records)

    # Reorder columns for readability
    leading_cols = ["filename", "treatment", "timestamp", "replicate"]
    remaining_cols = [c for c in df.columns if c not in leading_cols]
    df = df[leading_cols + remaining_cols]

    logger.info("Feature extraction complete. Shape: %s", df.shape)
    return df


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def normalize_features(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    method: str = "zscore",
) -> pd.DataFrame:
    """Normalise numerical feature columns in a feature DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Feature table produced by `extract_features_from_directory`.
    feature_cols : list of str, optional
        Column names to normalise. If None, all numeric columns except
        'timestamp' will be normalised.
    method : {'zscore', 'minmax'}
        Normalisation method:
        - 'zscore'  : subtract mean, divide by std (z-score standardisation)
        - 'minmax'  : scale to [0, 1] range

    Returns
    -------
    pd.DataFrame
        Copy of `df` with normalised feature columns. Non-numeric columns
        (filename, treatment, timestamp, replicate) are left unchanged.
    """
    df_out = df.copy()

    if feature_cols is None:
        feature_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
        ]

    if not feature_cols:
        logger.warning("No numeric columns found for normalisation.")
        return df_out

    if method == "zscore":
        means = df_out[feature_cols].mean()
        stds = df_out[feature_cols].std().replace(0, 1)  # avoid division by zero
        df_out[feature_cols] = (df_out[feature_cols] - means) / stds

    elif method == "minmax":
        mins = df_out[feature_cols].min()
        maxs = df_out[feature_cols].max()
        ranges = (maxs - mins).replace(0, 1)
        df_out[feature_cols] = (df_out[feature_cols] - mins) / ranges

    else:
        raise ValueError(f"Unknown normalisation method: {method!r}. Use 'zscore' or 'minmax'.")

    logger.info("Normalised %d feature columns using method='%s'.", len(feature_cols), method)
    return df_out


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract features from thermal images and save to CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        required=True,
        help="Root directory containing thermal images (searched recursively).",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="data/features.csv",
        help="Path to write the output feature CSV.",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="If set, apply z-score normalisation to numeric features before saving.",
    )
    parser.add_argument(
        "--no_recursive",
        action="store_true",
        help="Disable recursive directory search (only look in top-level directory).",
    )
    return parser


def main() -> None:
    """CLI entry point for thermal image feature extraction."""
    parser = _build_parser()
    args = parser.parse_args()

    df = extract_features_from_directory(
        image_dir=args.image_dir,
        recursive=not args.no_recursive,
    )

    if df.empty:
        logger.error("No data extracted. Exiting.")
        return

    if args.normalize:
        df = normalize_features(df)

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Features saved to %s  (%d rows, %d columns)", output_path, *df.shape)


if __name__ == "__main__":
    main()
