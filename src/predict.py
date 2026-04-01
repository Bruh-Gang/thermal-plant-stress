"""
predict.py
==========
Inference script for plant stress classification from a single thermal image.

Loads a serialised model (produced by train.py), preprocesses a new thermal
image through the same feature extraction pipeline used at training time, and
outputs the predicted stress class along with per-class confidence scores.

Example usage (CLI):
    python src/predict.py \
        --model_path models/best_model.pkl \
        --image_path /path/to/new_image.jpg

Example usage (Python API):
    from src.predict import load_model, predict_single_image
    result = predict_single_image("models/best_model.pkl", "test.jpg")
    print(result)
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np

# Import feature extraction utilities from the sibling module
# Allow running the script both as `python src/predict.py` and as a module
_SRC_DIR = Path(__file__).parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from preprocess import (
    load_thermal_image,
    extract_features_from_image,
    FEATURE_COLS,
)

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
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_path: str):
    """Deserialise a joblib-serialised classifier from disk.

    Parameters
    ----------
    model_path : str
        Path to the .pkl file saved by train.py.

    Returns
    -------
    estimator
        The loaded sklearn-compatible classifier.

    Raises
    ------
    FileNotFoundError
        If the model file does not exist at the given path.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    clf = joblib.load(model_path)
    logger.info("Loaded model from %s  (type: %s)", model_path, type(clf).__name__)
    return clf


# ---------------------------------------------------------------------------
# Single-image prediction
# ---------------------------------------------------------------------------

def predict_single_image(
    model_path: str,
    image_path: str,
    class_names: Optional[list] = None,
) -> Dict:
    """Predict the stress class of a single thermal image.

    The function:
    1. Loads the serialised model.
    2. Reads and preprocesses the image (grayscale float32).
    3. Extracts the feature vector using the same pipeline as training.
    4. Runs inference and retrieves class probabilities (if available).
    5. Returns a result dictionary.

    Parameters
    ----------
    model_path : str
        Path to the serialised model (.pkl).
    image_path : str
        Path to the input thermal image (.jpg, .png, .tif, etc.).
    class_names : list of str, optional
        Human-readable class labels ordered to match the classifier's
        ``classes_`` attribute. If None and the classifier exposes
        ``classes_``, those are used directly.

    Returns
    -------
    dict
        Keys:
        - 'image_path'       : str, path to the input image
        - 'predicted_class'  : str, predicted stress class label
        - 'confidence'       : float, probability of the predicted class (0–1)
        - 'class_probabilities' : dict mapping each class to its probability
          (empty dict if the model does not support predict_proba)
    """
    # ------------------------------------------------------------------
    # 1. Load model
    # ------------------------------------------------------------------
    clf = load_model(model_path)

    # ------------------------------------------------------------------
    # 2. Load image
    # ------------------------------------------------------------------
    img = load_thermal_image(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    logger.info("Loaded image: %s  (shape: %s)", image_path, img.shape)

    # ------------------------------------------------------------------
    # 3. Extract features
    # ------------------------------------------------------------------
    feat_dict = extract_features_from_image(img)

    # Build feature vector in the same column order used during training
    feature_vector = np.array(
        [feat_dict.get(col, 0.0) for col in FEATURE_COLS],
        dtype=np.float32,
    ).reshape(1, -1)

    logger.info("Feature vector: %s", {k: f"{v:.4f}" for k, v in feat_dict.items()})

    # ------------------------------------------------------------------
    # 4. Resolve class names
    # ------------------------------------------------------------------
    if class_names is None:
        if hasattr(clf, "classes_"):
            class_names = list(clf.classes_)
        else:
            class_names = [f"class_{i}" for i in range(
                feature_vector.shape[1]  # fallback
            )]

    # ------------------------------------------------------------------
    # 5. Predict
    # ------------------------------------------------------------------
    predicted_label = clf.predict(feature_vector)[0]

    # Map integer label to class name if necessary
    if isinstance(predicted_label, (int, np.integer)):
        try:
            predicted_class = class_names[int(predicted_label)]
        except IndexError:
            predicted_class = str(predicted_label)
    else:
        predicted_class = str(predicted_label)

    # Confidence from predict_proba if available
    class_probabilities: Dict[str, float] = {}
    confidence = 1.0

    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(feature_vector)[0]
        # Map integer classes to names
        clf_classes = getattr(clf, "classes_", list(range(len(proba))))
        for idx, prob in zip(clf_classes, proba):
            label = class_names[int(idx)] if isinstance(idx, (int, np.integer)) else str(idx)
            class_probabilities[label] = float(prob)

        # Confidence is the probability of the predicted class
        confidence = class_probabilities.get(predicted_class, float(np.max(proba)))
    else:
        logger.info("Classifier does not support predict_proba; confidence set to 1.0.")

    # ------------------------------------------------------------------
    # 6. Assemble result
    # ------------------------------------------------------------------
    result = {
        "image_path": str(image_path),
        "predicted_class": predicted_class,
        "confidence": round(confidence, 4),
        "class_probabilities": {k: round(v, 4) for k, v in class_probabilities.items()},
    }

    return result


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict plant stress class from a single thermal image.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the serialised model (.pkl) produced by train.py.",
    )
    parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="Path to the thermal image to classify.",
    )
    parser.add_argument(
        "--class_names",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Space-separated list of class names ordered to match the"
            " classifier's internal class indices (optional)."
        ),
    )
    return parser


def main() -> None:
    """CLI entry point for single-image stress classification."""
    parser = _build_parser()
    args = parser.parse_args()

    result = predict_single_image(
        model_path=args.model_path,
        image_path=args.image_path,
        class_names=args.class_names,
    )

    print("\n" + "=" * 50)
    print("  Plant Stress Classification Result")
    print("=" * 50)
    print(f"  Image            : {result['image_path']}")
    print(f"  Predicted class  : {result['predicted_class']}")
    print(f"  Confidence       : {result['confidence']:.4f}  ({result['confidence']*100:.1f}%)")

    if result["class_probabilities"]:
        print("\n  Class probabilities:")
        for cls, prob in sorted(
            result["class_probabilities"].items(), key=lambda x: -x[1]
        ):
            bar = "█" * int(prob * 30)
            print(f"    {cls:<20} {prob:.4f}  {bar}")

    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
