"""
train.py
========
Training pipeline for plant stress classification from thermal image features.

Loads a pre-extracted feature CSV (produced by preprocess.py), trains three
classifiers — Random Forest, Gradient Boosting, and SVM (RBF kernel) — using
5-fold cross-validation, selects the best model by mean accuracy, serialises
it with joblib, and plots Random Forest feature importances.

Example usage (CLI):
    python src/train.py --data_path data/features.csv --output_dir models/

Example usage (Python API):
    from src.train import load_and_prepare_data, train_all_classifiers
    X_train, X_test, y_train, y_test, feature_names = load_and_prepare_data("data/features.csv")
    results = train_all_classifiers(X_train, y_train)
"""

import argparse
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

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
FEATURE_COLS = [
    "mean_temp",
    "max_temp",
    "min_temp",
    "std_temp",
    "grad_magnitude",
] + [f"hist_bin_{i}" for i in range(8)]

RANDOM_STATE = 42
CV_FOLDS = 5
TEST_SIZE = 0.20


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_and_prepare_data(
    data_path: str,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load the feature CSV, encode labels, and split into train/test sets.

    Parameters
    ----------
    data_path : str
        Path to the feature CSV produced by preprocess.py.
    test_size : float, optional
        Fraction of data to hold out for final evaluation (default: 0.20).
    random_state : int, optional
        Random seed for reproducibility (default: 42).

    Returns
    -------
    X_train, X_test : np.ndarray
        Feature matrices for training and test sets.
    y_train, y_test : np.ndarray
        Integer-encoded class labels for training and test sets.
    feature_names : list of str
        Names of the feature columns used, in order.
    """
    df = pd.read_csv(data_path)
    logger.info("Loaded feature CSV: %s  (%d rows)", data_path, len(df))

    # Drop rows with missing labels
    df = df.dropna(subset=["treatment"])
    df = df[df["treatment"] != "unknown"]

    # Identify which feature columns are actually present
    available_features = [c for c in FEATURE_COLS if c in df.columns]
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        logger.warning("Feature columns not found in CSV (will be skipped): %s", missing)

    if not available_features:
        raise ValueError("No recognised feature columns found in the CSV.")

    X = df[available_features].values.astype(np.float32)
    y_raw = df["treatment"].values

    # Encode string labels to integers
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    logger.info("Classes: %s", list(le.classes_))

    # Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Z-score standardisation (fit on train, apply to test to prevent leakage)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    logger.info(
        "Train size: %d  |  Test size: %d  |  Features: %d",
        len(X_train), len(X_test), len(available_features),
    )

    # Attach label encoder and scaler as attributes for downstream use
    load_and_prepare_data.label_encoder = le
    load_and_prepare_data.scaler = scaler

    return X_train, X_test, y_train, y_test, available_features


# ---------------------------------------------------------------------------
# Classifier definitions
# ---------------------------------------------------------------------------

def _build_classifiers() -> Dict:
    """Instantiate the three classifiers used in the pipeline.

    Returns
    -------
    dict
        Mapping from classifier name (str) to fitted estimator instances.
    """
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=4,
            subsample=0.85,
            random_state=RANDOM_STATE,
        ),
        "SVM_RBF": SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,
            random_state=RANDOM_STATE,
        ),
    }


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def train_all_classifiers(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_splits: int = CV_FOLDS,
) -> Dict:
    """Cross-validate all classifiers and return their CV results.

    Uses stratified k-fold cross-validation to report mean accuracy and
    weighted F1 score for each classifier.

    Parameters
    ----------
    X_train : np.ndarray
        Training feature matrix.
    y_train : np.ndarray
        Training labels (integer-encoded).
    n_splits : int, optional
        Number of CV folds (default: 5).

    Returns
    -------
    dict
        Keys are classifier names. Values are dicts with keys:
        'estimator', 'mean_accuracy', 'std_accuracy', 'mean_f1', 'std_f1'.
    """
    classifiers = _build_classifiers()
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    for name, clf in classifiers.items():
        logger.info("Cross-validating %s (%d folds)…", name, n_splits)
        cv_results = cross_validate(
            clf,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "f1_weighted"],
            n_jobs=-1 if name == "RandomForest" else 1,
            return_estimator=False,
        )

        mean_acc = float(np.mean(cv_results["test_accuracy"]))
        std_acc = float(np.std(cv_results["test_accuracy"]))
        mean_f1 = float(np.mean(cv_results["test_f1_weighted"]))
        std_f1 = float(np.std(cv_results["test_f1_weighted"]))

        logger.info(
            "  %s — Accuracy: %.4f ± %.4f  |  F1 (weighted): %.4f ± %.4f",
            name, mean_acc, std_acc, mean_f1, std_f1,
        )
        print(
            f"[{name}]  Accuracy: {mean_acc:.4f} ± {std_acc:.4f}  |"
            f"  F1 (weighted): {mean_f1:.4f} ± {std_f1:.4f}"
        )

        results[name] = {
            "estimator": clf,
            "mean_accuracy": mean_acc,
            "std_accuracy": std_acc,
            "mean_f1": mean_f1,
            "std_f1": std_f1,
        }

    return results


# ---------------------------------------------------------------------------
# Best-model selection and final training
# ---------------------------------------------------------------------------

def select_and_train_best_model(
    results: Dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Tuple[str, object]:
    """Select the classifier with the highest mean CV accuracy and fit it on the full training set.

    Parameters
    ----------
    results : dict
        Output from `train_all_classifiers`.
    X_train : np.ndarray
        Full training feature matrix.
    y_train : np.ndarray
        Full training labels.

    Returns
    -------
    best_name : str
        Name of the selected classifier.
    best_clf : estimator
        The fitted best classifier.
    """
    best_name = max(results, key=lambda k: results[k]["mean_accuracy"])
    logger.info("Best classifier: %s  (mean accuracy %.4f)", best_name, results[best_name]["mean_accuracy"])

    best_clf = results[best_name]["estimator"]
    best_clf.fit(X_train, y_train)
    logger.info("Best classifier refitted on full training set.")
    return best_name, best_clf


# ---------------------------------------------------------------------------
# Evaluation on held-out test set
# ---------------------------------------------------------------------------

def evaluate_on_test_set(
    clf,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_encoder: LabelEncoder,
    classifier_name: str,
) -> None:
    """Evaluate a fitted classifier on the held-out test set and print a classification report.

    Parameters
    ----------
    clf : estimator
        Fitted sklearn-compatible classifier.
    X_test : np.ndarray
        Test feature matrix.
    y_test : np.ndarray
        True test labels (integer-encoded).
    label_encoder : LabelEncoder
        Label encoder used during data loading.
    classifier_name : str
        Name of the classifier (for display purposes).
    """
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"\n=== Test Set Evaluation: {classifier_name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test, y_pred, target_names=label_encoder.classes_
        )
    )


# ---------------------------------------------------------------------------
# Feature importance plot
# ---------------------------------------------------------------------------

def plot_feature_importance(
    clf: RandomForestClassifier,
    feature_names: List[str],
    output_path: str,
) -> None:
    """Plot and save a horizontal bar chart of Random Forest feature importances.

    Parameters
    ----------
    clf : RandomForestClassifier
        A fitted RandomForestClassifier instance.
    feature_names : list of str
        Feature names corresponding to clf.feature_importances_.
    output_path : str
        File path to save the plot (PNG).
    """
    if not hasattr(clf, "feature_importances_"):
        logger.warning("Classifier does not have feature_importances_. Skipping plot.")
        return

    importances = clf.feature_importances_
    std = np.std([tree.feature_importances_ for tree in clf.estimators_], axis=0)
    indices = np.argsort(importances)[::-1]

    sorted_names = [feature_names[i] for i in indices]
    sorted_imp = importances[indices]
    sorted_std = std[indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette("viridis", len(sorted_names))
    ax.barh(
        range(len(sorted_names)),
        sorted_imp[::-1],
        xerr=sorted_std[::-1],
        align="center",
        color=colors[::-1],
        edgecolor="white",
        capsize=3,
    )
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names[::-1], fontsize=10)
    ax.set_xlabel("Mean Decrease in Impurity", fontsize=12)
    ax.set_title("Random Forest — Feature Importances", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Feature importance plot saved to %s", output_path)


# ---------------------------------------------------------------------------
# Model persistence
# ---------------------------------------------------------------------------

def save_model(clf, output_dir: str, filename: str = "best_model.pkl") -> str:
    """Serialise a fitted classifier to disk using joblib.

    Parameters
    ----------
    clf : estimator
        Fitted sklearn-compatible classifier to save.
    output_dir : str
        Directory in which to save the file.
    filename : str, optional
        Filename for the saved model (default: 'best_model.pkl').

    Returns
    -------
    str
        Absolute path to the saved model file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / filename
    joblib.dump(clf, model_path)
    logger.info("Model saved to %s", model_path)
    return str(model_path)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train plant stress classifiers from thermal image features.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to the feature CSV produced by preprocess.py.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/",
        help="Directory to save the best model and results.",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results/",
        help="Directory to save plots (feature importance, etc.).",
    )
    parser.add_argument(
        "--cv_folds",
        type=int,
        default=CV_FOLDS,
        help="Number of cross-validation folds.",
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=TEST_SIZE,
        help="Fraction of data to hold out for final evaluation.",
    )
    return parser


def main() -> None:
    """CLI entry point for training the plant stress classifiers."""
    parser = _build_parser()
    args = parser.parse_args()

    # 1. Load and split data
    X_train, X_test, y_train, y_test, feature_names = load_and_prepare_data(
        data_path=args.data_path,
        test_size=args.test_size,
    )
    le = load_and_prepare_data.label_encoder

    # 2. Cross-validate all classifiers
    print(f"\n{'='*60}")
    print("  5-Fold Cross-Validation Results")
    print(f"{'='*60}")
    cv_results = train_all_classifiers(X_train, y_train, n_splits=args.cv_folds)

    # 3. Select and refit best classifier
    best_name, best_clf = select_and_train_best_model(cv_results, X_train, y_train)

    # 4. Evaluate on held-out test set
    evaluate_on_test_set(best_clf, X_test, y_test, le, best_name)

    # 5. Save best model
    save_model(best_clf, args.output_dir)

    # 6. Feature importance plot (Random Forest only)
    rf_clf = cv_results["RandomForest"]["estimator"]
    rf_clf.fit(X_train, y_train)  # ensure it's fitted
    plot_feature_importance(
        rf_clf,
        feature_names,
        output_path=os.path.join(args.results_dir, "feature_importance.png"),
    )

    print(f"\nDone. Best model ({best_name}) saved to {args.output_dir}/best_model.pkl")


if __name__ == "__main__":
    main()
