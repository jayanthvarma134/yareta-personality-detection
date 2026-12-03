"""TF-IDF and logistic-regression baseline for the essay trait task."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation import (
    LABEL_COLUMNS,
    encode_labels,
    evaluate_multilabel,
    select_rows_by_ids,
    threshold_probabilities,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABEL_COLUMN_NAMES = list(LABEL_COLUMNS)
ID_COLUMN = "#AUTHID"
TEXT_COLUMN = "TEXT"
CSV_ENCODING = "cp1252"
RANDOM_SEED = 42
C_VALUES = (0.1, 1.0, 4.0)
FEATURE_SETS = ("word", "word_char")
MODEL_FILENAME = "model.joblib"
LOGGER = logging.getLogger("baseline")


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def load_labeled_split(path: Path, *, split_name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{split_name} data file does not exist: {path}")

    frame = pd.read_csv(path, encoding=CSV_ENCODING, dtype=str, keep_default_na=False)
    required_columns = [ID_COLUMN, TEXT_COLUMN, *LABEL_COLUMN_NAMES]
    missing_columns = [column for column in required_columns if column not in frame]
    if missing_columns:
        raise ValueError(
            f"{split_name} data is missing required columns: {missing_columns}"
        )
    if frame.empty:
        raise ValueError(f"{split_name} data contains no essays.")

    for column in required_columns:
        if frame[column].str.strip().eq("").any():
            raise ValueError(
                f"{split_name} data contains missing or empty values in {column!r}."
            )
    if frame[ID_COLUMN].duplicated().any():
        raise ValueError(f"{split_name} data contains duplicate essay IDs.")
    if frame[TEXT_COLUMN].duplicated().any():
        raise ValueError(f"{split_name} data contains duplicate essay text.")

    labels = encode_labels(frame.loc[:, LABEL_COLUMN_NAMES])
    if ((labels.sum(axis=0) == 0) | (labels.sum(axis=0) == len(labels))).any():
        raise ValueError(
            f"{split_name} data must contain both classes for every trait."
        )
    return frame


def ensure_disjoint_splits(train: pd.DataFrame, validation: pd.DataFrame) -> None:
    for column in (ID_COLUMN, TEXT_COLUMN):
        overlap = set(train[column]) & set(validation[column])
        if overlap:
            raise ValueError(
                f"Training and validation data overlap in {column!r} "
                f"({len(overlap)} shared values)."
            )


def make_vectorizer(feature_set: str) -> TfidfVectorizer | FeatureUnion:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set!r}.")

    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=50_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    if feature_set == "word":
        return word_vectorizer

    character_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=100_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    return FeatureUnion(
        [("word", word_vectorizer), ("character", character_vectorizer)]
    )


def mean_binary_log_loss(
    y_true: np.ndarray, probabilities: np.ndarray
) -> float:
    if y_true.shape != probabilities.shape or y_true.ndim != 2:
        raise ValueError(
            "y_true and probabilities must have the same two-dimensional shape."
        )
    if y_true.shape[1] != len(LABEL_COLUMNS):
        raise ValueError(f"Expected {len(LABEL_COLUMNS)} trait columns.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities must be finite.")
    return float(
        np.mean(
            [
                log_loss(y_true[:, index], probabilities[:, index], labels=[0, 1])
                for index in range(len(LABEL_COLUMNS))
            ]
        )
    )


def _mean_trait_accuracy(metrics: dict[str, Any]) -> float:
    return float(
        np.mean(
            [
                metrics["per_trait"][label]["accuracy"]
                for label in LABEL_COLUMNS
            ]
        )
    )


def _make_candidate_record(
    *,
    feature_set: str,
    c_value: float,
    train_metrics: dict[str, Any],
    validation_metrics: dict[str, Any],
    train_loss: float,
    validation_loss: float,
    fit_seconds: float,
) -> dict[str, Any]:
    return {
        "feature_set": feature_set,
        "C": c_value,
        "train_log_loss": train_loss,
        "validation_log_loss": validation_loss,
        "train_mean_trait_accuracy": _mean_trait_accuracy(train_metrics),
        "validation_mean_trait_accuracy": _mean_trait_accuracy(validation_metrics),
        "train_mean_trait_f1": train_metrics["mean_trait_f1"],
        "validation_mean_trait_f1": validation_metrics["mean_trait_f1"],
        "validation_exact_match_accuracy": validation_metrics[
            "exact_match_accuracy"
        ],
        "fit_seconds": fit_seconds,
    }


def save_training_curves(
    candidate_records: list[dict[str, Any]], output_dir: Path
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    loss_path = output_dir / "loss_curve.png"
    metrics_path = output_dir / "validation_metrics_curve.png"

    figure, axes = plt.subplots(1, len(FEATURE_SETS), figsize=(12, 4.5), sharey=True)
    for axis, feature_set in zip(axes, FEATURE_SETS):
        records = sorted(
            (row for row in candidate_records if row["feature_set"] == feature_set),
            key=lambda row: row["C"],
        )
        c_values = [row["C"] for row in records]
        axis.plot(
            c_values,
            [row["train_log_loss"] for row in records],
            marker="o",
            label="Train",
        )
        axis.plot(
            c_values,
            [row["validation_log_loss"] for row in records],
            marker="o",
            label="Validation",
        )
        axis.set_xscale("log")
        axis.set_title(feature_set.replace("_", " + "))
        axis.set_xlabel("Logistic-regression C")
        axis.grid(True, alpha=0.3)
        axis.legend()
    axes[0].set_ylabel("Mean binary log loss")
    figure.suptitle("Log loss across the regularization sweep (not epochs)")
    figure.tight_layout()
    figure.savefig(loss_path, dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    metric_specs = (
        ("validation_mean_trait_f1", "Mean per-trait F1"),
        ("validation_mean_trait_accuracy", "Mean per-trait accuracy"),
    )
    for axis, (metric, title) in zip(axes, metric_specs):
        for feature_set in FEATURE_SETS:
            records = sorted(
                (row for row in candidate_records if row["feature_set"] == feature_set),
                key=lambda row: row["C"],
            )
            axis.plot(
                [row["C"] for row in records],
                [row[metric] for row in records],
                marker="o",
                label=feature_set.replace("_", " + "),
            )
        axis.set_xscale("log")
        axis.set_title(title)
        axis.set_xlabel("Logistic-regression C")
        axis.set_ylim(0.0, 1.0)
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.suptitle("Validation metrics across the regularization sweep")
    figure.tight_layout()
    figure.savefig(metrics_path, dpi=160)
    plt.close(figure)

    return loss_path, metrics_path


def train_baseline(data_dir: Path, artifact_dir: Path) -> Path:
    train_path = data_dir / "train.csv"
    validation_path = data_dir / "validation.csv"
    LOGGER.info("Loading training data from %s", train_path)
    train_frame = load_labeled_split(train_path, split_name="training")
    LOGGER.info("Loading validation data from %s", validation_path)
    validation_frame = load_labeled_split(validation_path, split_name="validation")
    ensure_disjoint_splits(train_frame, validation_frame)

    y_train = encode_labels(train_frame.loc[:, LABEL_COLUMN_NAMES])
    y_validation = encode_labels(validation_frame.loc[:, LABEL_COLUMN_NAMES])
    train_text = train_frame[TEXT_COLUMN].tolist()
    validation_text = validation_frame[TEXT_COLUMN].tolist()
    train_ids = train_frame[ID_COLUMN].tolist()
    validation_ids = validation_frame[ID_COLUMN].tolist()
    candidate_records: list[dict[str, Any]] = []
    fitted_candidates: list[dict[str, Any]] = []
    total_candidates = len(FEATURE_SETS) * len(C_VALUES)
    candidate_number = 0

    LOGGER.info(
        "Starting validation-only search: %d training, %d validation essays; "
        "%d feature/C candidates.",
        len(train_frame),
        len(validation_frame),
        total_candidates,
    )
    for feature_set in FEATURE_SETS:
        LOGGER.info("Fitting %s TF-IDF features on training text only.", feature_set)
        vectorizer = make_vectorizer(feature_set)
        train_features = vectorizer.fit_transform(train_text)
        validation_features = vectorizer.transform(validation_text)
        LOGGER.info(
            "%s feature matrix: %d training by %d features; %d nonzero values.",
            feature_set,
            train_features.shape[0],
            train_features.shape[1],
            train_features.nnz,
        )

        for c_value in C_VALUES:
            candidate_number += 1
            LOGGER.info(
                "Candidate %d/%d: features=%s, C=%g",
                candidate_number,
                total_candidates,
                feature_set,
                c_value,
            )
            classifier = OneVsRestClassifier(
                LogisticRegression(
                    C=c_value,
                    class_weight=None,
                    max_iter=1000,
                    random_state=RANDOM_SEED,
                    solver="liblinear",
                )
            )
            start_time = time.perf_counter()
            classifier.fit(train_features, y_train)
            fit_seconds = time.perf_counter() - start_time

            train_probabilities = classifier.predict_proba(train_features)
            validation_probabilities = classifier.predict_proba(validation_features)
            train_predictions = threshold_probabilities(train_probabilities)
            validation_predictions = threshold_probabilities(validation_probabilities)
            train_metrics = evaluate_multilabel(
                y_train,
                train_predictions,
                true_ids=train_ids,
                pred_ids=train_ids,
            )
            validation_metrics = evaluate_multilabel(
                y_validation,
                validation_predictions,
                true_ids=validation_ids,
                pred_ids=validation_ids,
            )
            train_loss = mean_binary_log_loss(y_train, train_probabilities)
            validation_loss = mean_binary_log_loss(
                y_validation, validation_probabilities
            )
            record = _make_candidate_record(
                feature_set=feature_set,
                c_value=c_value,
                train_metrics=train_metrics,
                validation_metrics=validation_metrics,
                train_loss=train_loss,
                validation_loss=validation_loss,
                fit_seconds=fit_seconds,
            )
            candidate_records.append(record)
            fitted_candidates.append(
                {
                    **record,
                    "vectorizer": vectorizer,
                    "classifier": classifier,
                }
            )
            LOGGER.info(
                "Completed: train loss=%.4f, validation loss=%.4f, "
                "validation mean F1=%.4f, validation mean accuracy=%.4f, "
                "fit=%.2fs",
                train_loss,
                validation_loss,
                validation_metrics["mean_trait_f1"],
                _mean_trait_accuracy(validation_metrics),
                fit_seconds,
            )

    best_candidate = min(
        fitted_candidates,
        key=lambda candidate: (
            -candidate["validation_mean_trait_f1"],
            candidate["feature_set"] != "word",
            candidate["C"],
        ),
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    curves_dir = artifact_dir / "curves"
    loss_curve_path, metrics_curve_path = save_training_curves(
        candidate_records, curves_dir
    )

    artifact = {
        "format_version": 1,
        "label_columns": LABEL_COLUMN_NAMES,
        "random_seed": RANDOM_SEED,
        "primary_thresholds": [0.5] * len(LABEL_COLUMNS),
        "feature_set": best_candidate["feature_set"],
        "C": best_candidate["C"],
        "vectorizer": best_candidate["vectorizer"],
        "classifier": best_candidate["classifier"],
        "training_essays": len(train_frame),
        "validation_essays": len(validation_frame),
        "selected_validation_mean_trait_f1": best_candidate[
            "validation_mean_trait_f1"
        ],
        "selected_validation_mean_trait_accuracy": best_candidate[
            "validation_mean_trait_accuracy"
        ],
        "scikit_learn_version": sklearn.__version__,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    model_path = artifact_dir / MODEL_FILENAME
    joblib.dump(artifact, model_path, compress=3)
    pd.DataFrame(candidate_records).to_csv(
        artifact_dir / "candidate_metrics.csv", index=False
    )
    (artifact_dir / "metadata.json").write_text(
        json.dumps(
            {
                key: value
                for key, value in artifact.items()
                if key not in ("vectorizer", "classifier")
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    LOGGER.info(
        "Selected feature set=%s, C=%g, validation mean F1=%.4f.",
        best_candidate["feature_set"],
        best_candidate["C"],
        best_candidate["validation_mean_trait_f1"],
    )
    LOGGER.info("Saved reusable model artifact: %s", model_path)
    LOGGER.info("Saved candidate metrics: %s", artifact_dir / "candidate_metrics.csv")
    LOGGER.info("Saved loss curve: %s", loss_curve_path)
    LOGGER.info("Saved validation metric curves: %s", metrics_curve_path)
    LOGGER.info("Run the test subcommand for held-out results.")
    return model_path


def load_model_artifact(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Baseline model artifact does not exist: {path}")
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or artifact.get("format_version") != 1:
        raise ValueError(f"Unsupported baseline artifact format: {path}")
    if artifact.get("label_columns") != LABEL_COLUMN_NAMES:
        raise ValueError("Model artifact label order does not match this project.")
    if "vectorizer" not in artifact or "classifier" not in artifact:
        raise ValueError("Model artifact is missing its vectorizer or classifier.")
    return artifact


def predict_probabilities(
    artifact: dict[str, Any], texts: list[str]
) -> np.ndarray:
    features = artifact["vectorizer"].transform(texts)
    probabilities = artifact["classifier"].predict_proba(features)
    if probabilities.shape != (len(texts), len(LABEL_COLUMNS)):
        raise ValueError(
            f"Model returned probabilities with unexpected shape "
            f"{probabilities.shape}."
        )
    return probabilities


def _format_trait_values(values: list[float]) -> str:
    return " / ".join(f"{value:.3f}" for value in values)


def test_baseline(
    test_file: Path,
    artifact_path: Path,
    results_dir: Path,
    *,
    n_bootstrap: int,
    ids_file: Path | None = None,
) -> dict[str, Any]:
    LOGGER.info("Loading saved baseline model from %s", artifact_path)
    artifact = load_model_artifact(artifact_path)
    LOGGER.info("Loading held-out test data from %s", test_file)
    test_frame = load_labeled_split(test_file, split_name="test")
    if ids_file is not None:
        test_frame = select_rows_by_ids(test_frame, ids_file)
        LOGGER.info(
            "Evaluating the %d essay IDs saved in %s.",
            len(test_frame),
            ids_file,
        )
    test_labels = encode_labels(test_frame.loc[:, LABEL_COLUMN_NAMES])
    test_ids = test_frame[ID_COLUMN].tolist()

    start_time = time.perf_counter()
    probabilities = predict_probabilities(artifact, test_frame[TEXT_COLUMN].tolist())
    inference_seconds = time.perf_counter() - start_time
    predictions = threshold_probabilities(
        probabilities, artifact["primary_thresholds"]
    )
    metrics = evaluate_multilabel(
        test_labels,
        predictions,
        true_ids=test_ids,
        pred_ids=test_ids,
        n_bootstrap=n_bootstrap,
        random_state=RANDOM_SEED,
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    predictions_frame = pd.DataFrame({ID_COLUMN: test_ids})
    for index, label in enumerate(LABEL_COLUMNS):
        predictions_frame[label] = np.where(predictions[:, index] == 1, "y", "n")
    for index, label in enumerate(LABEL_COLUMNS):
        predictions_frame[f"{label}_probability"] = probabilities[:, index]
    predictions_path = results_dir / "baseline_test_predictions.csv"
    predictions_frame.to_csv(predictions_path, index=False)

    metrics_path = results_dir / "baseline_test_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    accuracy_values = [
        metrics["per_trait"][label]["accuracy"] for label in LABEL_COLUMNS
    ]
    f1_values = [metrics["per_trait"][label]["f1"] for label in LABEL_COLUMNS]
    seconds_per_1000 = inference_seconds * 1000.0 / len(test_frame)
    table_row = {
        "approach": "Baseline (TF-IDF + logistic regression)",
        "essays_tested": len(test_frame),
        "accuracy_per_trait_EXT_NEU_AGR_CON_OPN": accuracy_values,
        "f1_per_trait_EXT_NEU_AGR_CON_OPN": f1_values,
        "mean_trait_f1": metrics["mean_trait_f1"],
        "mean_trait_macro_f1": metrics["mean_trait_macro_f1"],
        "mean_trait_balanced_accuracy": metrics["mean_trait_balanced_accuracy"],
        "exact_match_accuracy": metrics["exact_match_accuracy"],
        "hamming_loss": metrics["hamming_loss"],
        "cost_per_1000_essays": "Local CPU; no metered cloud charge",
        "inference_seconds_per_1000_essays": seconds_per_1000,
    }
    table_path = results_dir / "baseline_results_table_row.json"
    table_path.write_text(
        json.dumps(table_row, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\nAssignment results table entry (label order: EXT / NEU / AGR / CON / OPN)")
    print(f"Approach: {table_row['approach']}")
    print(f"Essays tested: {table_row['essays_tested']}")
    print(f"Accuracy per trait: {_format_trait_values(accuracy_values)}")
    print(f"F1 per trait: {_format_trait_values(f1_values)}")
    print(
        "Cost per 1,000 essays: "
        f"{table_row['cost_per_1000_essays']} "
        f"({seconds_per_1000:.2f} inference seconds)"
    )
    print(f"Mean trait F1: {metrics['mean_trait_f1']:.3f}")
    print(f"Mean trait macro F1: {metrics['mean_trait_macro_f1']:.3f}")
    print(
        "Mean trait balanced accuracy: "
        f"{metrics['mean_trait_balanced_accuracy']:.3f}"
    )
    print(f"Exact-match accuracy: {metrics['exact_match_accuracy']:.3f}")
    print(f"Hamming loss: {metrics['hamming_loss']:.3f}")
    if "confidence_intervals" in metrics:
        mean_f1_interval = metrics["confidence_intervals"]["mean_trait_f1"]
        print(
            "Mean trait F1 95% bootstrap CI: "
            f"[{mean_f1_interval['lower']:.3f}, {mean_f1_interval['upper']:.3f}]"
        )
    LOGGER.info("Saved test metrics: %s", metrics_path)
    LOGGER.info("Saved test predictions: %s", predictions_path)
    LOGGER.info("Saved comparison-table row: %s", table_path)
    return table_row


def run_inference(
    input_file: Path,
    output_file: Path | None,
    artifact_path: Path,
) -> Path:
    LOGGER.info("Loading saved baseline model from %s", artifact_path)
    artifact = load_model_artifact(artifact_path)
    if not input_file.is_file():
        raise FileNotFoundError(f"Inference input file does not exist: {input_file}")
    frame = pd.read_csv(
        input_file, encoding=CSV_ENCODING, dtype=str, keep_default_na=False
    )
    if TEXT_COLUMN not in frame.columns:
        raise ValueError(f"Inference input must contain a {TEXT_COLUMN!r} column.")
    if frame.empty:
        raise ValueError("Inference input contains no essays.")
    if frame[TEXT_COLUMN].str.strip().eq("").any():
        raise ValueError("Inference input contains missing or empty essay text.")

    LOGGER.info("Scoring %d essays.", len(frame))
    probabilities = predict_probabilities(artifact, frame[TEXT_COLUMN].tolist())
    predictions = threshold_probabilities(
        probabilities, artifact["primary_thresholds"]
    )
    result = pd.DataFrame(
        {
            ID_COLUMN: (
                frame[ID_COLUMN].tolist()
                if ID_COLUMN in frame.columns
                else np.arange(len(frame))
            )
        }
    )
    for index, label in enumerate(LABEL_COLUMNS):
        result[label] = np.where(predictions[:, index] == 1, "y", "n")
    for index, label in enumerate(LABEL_COLUMNS):
        result[f"{label}_probability"] = probabilities[:, index]

    if output_file is None:
        output_file = (
            PROJECT_ROOT
            / "results"
            / "baseline"
            / f"{input_file.stem}_predictions.csv"
        )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_file, index=False)
    LOGGER.info("Saved inference predictions: %s", output_file)
    return output_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train, test, or run inference with the TF-IDF baseline."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser(
        "train", help="Fit on train.csv, select settings on validation.csv, and save."
    )
    train_parser.add_argument(
        "--data-dir", type=Path, default=PROJECT_ROOT / "data"
    )
    train_parser.add_argument(
        "--artifact-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "baseline"
    )

    test_parser = subparsers.add_parser(
        "test", help="Evaluate a saved model on the held-out test split."
    )
    test_parser.add_argument(
        "--test-file", type=Path, default=PROJECT_ROOT / "data" / "test.csv"
    )
    test_parser.add_argument(
        "--artifact-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "baseline" / MODEL_FILENAME,
    )
    test_parser.add_argument(
        "--results-dir", type=Path, default=PROJECT_ROOT / "results" / "baseline"
    )
    test_parser.add_argument("--bootstrap-samples", type=int, default=1000)
    test_parser.add_argument(
        "--ids-file",
        type=Path,
        help="Evaluate only these essay IDs, in the order listed by the CSV.",
    )

    inference_parser = subparsers.add_parser(
        "run_infer", help="Predict traits for a CSV containing a TEXT column."
    )
    inference_parser.add_argument("--input", type=Path, required=True)
    inference_parser.add_argument("--output", type=Path)
    inference_parser.add_argument(
        "--artifact-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "baseline" / MODEL_FILENAME,
    )
    return parser


def main() -> None:
    configure_logging()
    args = build_parser().parse_args()
    if args.command == "train":
        train_baseline(args.data_dir, args.artifact_dir)
    elif args.command == "test":
        if args.bootstrap_samples < 0:
            raise ValueError("--bootstrap-samples must be zero or a positive integer.")
        test_baseline(
            args.test_file,
            args.artifact_path,
            args.results_dir,
            n_bootstrap=args.bootstrap_samples,
            ids_file=args.ids_file,
        )
    elif args.command == "run_infer":
        run_inference(args.input, args.output, args.artifact_path)
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
