"""Validated multilabel metrics shared by the model evaluation pipelines."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, precision_score, recall_score


LABEL_COLUMNS = ("cEXT", "cNEU", "cAGR", "cCON", "cOPN")
_TRAIT_METRICS = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "negative_f1",
    "specificity",
    "balanced_accuracy",
    "macro_f1",
)


def _ordered_array(values: Any, *, name: str) -> NDArray[Any]:
    if isinstance(values, pd.DataFrame):
        columns = list(values.columns)
        if len(columns) != len(set(columns)):
            raise ValueError(f"{name} contains duplicate label columns.")
        missing = [column for column in LABEL_COLUMNS if column not in columns]
        extra = [column for column in columns if column not in LABEL_COLUMNS]
        if missing or extra:
            raise ValueError(
                f"{name} columns must be exactly {LABEL_COLUMNS}; "
                f"missing={missing}, extra={extra}."
            )
        values = values.loc[:, LABEL_COLUMNS].to_numpy()

    array = np.asarray(values)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix; received {array.ndim}D.")
    if array.shape[1] != len(LABEL_COLUMNS):
        raise ValueError(
            f"{name} must contain {len(LABEL_COLUMNS)} labels in the order "
            f"{LABEL_COLUMNS}; received shape {array.shape}."
        )
    if array.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one essay.")
    return array


def _binary_matrix(values: Any, *, name: str) -> NDArray[np.int8]:
    array = _ordered_array(values, name=name)
    encoded = np.empty(array.shape, dtype=np.int8)

    for row_index, column_index in np.ndindex(array.shape):
        value = array[row_index, column_index]
        missing = pd.isna(value)
        if not isinstance(missing, (bool, np.bool_)):
            raise TypeError(f"{name} must contain scalar label values.")
        if missing:
            raise ValueError(f"{name} contains a missing value.")

        if isinstance(value, (bool, np.bool_)):
            encoded[row_index, column_index] = int(value)
        elif isinstance(value, (int, np.integer)) and value in (0, 1):
            encoded[row_index, column_index] = int(value)
        elif isinstance(value, (float, np.floating)) and np.isfinite(value):
            if value not in (0.0, 1.0):
                raise ValueError(f"{name} must contain only binary values.")
            encoded[row_index, column_index] = int(value)
        elif isinstance(value, (str, np.str_)):
            normalized = value.strip().lower()
            if normalized not in ("n", "y"):
                raise ValueError(
                    f"{name} must contain only 'n'/'y' or 0/1; "
                    f"received {value!r}."
                )
            encoded[row_index, column_index] = int(normalized == "y")
        else:
            raise ValueError(
                f"{name} must contain only 'n'/'y' or 0/1; "
                f"received {value!r}."
            )

    return encoded


def encode_labels(values: Any, *, name: str = "labels") -> NDArray[np.int8]:
    """Convert a five-column label frame or matrix to canonical 0/1 values.

    DataFrames are reordered by the canonical trait names. Unnamed matrices
    must already use ``LABEL_COLUMNS`` order.
    """
    return _binary_matrix(values, name=name)


def select_rows_by_ids(
    frame: pd.DataFrame,
    ids_file: Path,
    *,
    id_column: str = "#AUTHID",
) -> pd.DataFrame:
    """Select rows in the exact order of a saved, one-column essay-ID CSV."""
    if id_column not in frame.columns:
        raise ValueError(f"Data frame is missing the essay ID column {id_column!r}.")
    if frame[id_column].duplicated().any():
        raise ValueError(f"Data frame contains duplicate essay IDs in {id_column!r}.")
    if not ids_file.is_file():
        raise FileNotFoundError(f"Essay-ID file does not exist: {ids_file}")

    ids_frame = pd.read_csv(ids_file, dtype=str, keep_default_na=False)
    if list(ids_frame.columns) != [id_column]:
        raise ValueError(
            f"Essay-ID file must contain only the {id_column!r} column."
        )
    requested_ids = ids_frame[id_column].tolist()
    if not requested_ids:
        raise ValueError("Essay-ID file contains no IDs.")
    if any(not essay_id.strip() for essay_id in requested_ids):
        raise ValueError("Essay-ID file contains an empty essay ID.")
    if len(set(requested_ids)) != len(requested_ids):
        raise ValueError("Essay-ID file contains duplicate essay IDs.")

    frame_ids = frame[id_column].astype(str)
    if frame_ids.duplicated().any():
        raise ValueError(
            f"Data frame contains essay IDs that collide as strings in {id_column!r}."
        )
    indexed = frame.copy()
    indexed[id_column] = frame_ids
    available_ids = set(frame_ids)
    missing_ids = [
        essay_id for essay_id in requested_ids if essay_id not in available_ids
    ]
    if missing_ids:
        raise ValueError(
            f"{len(missing_ids)} requested essay ID(s) are missing from the split; "
            f"examples={missing_ids[:5]}."
        )
    return indexed.set_index(id_column, drop=False).loc[requested_ids].reset_index(
        drop=True
    )


def threshold_probabilities(
    probabilities: ArrayLike, thresholds: float | Sequence[float] = 0.5
) -> NDArray[np.int8]:
    """Convert a five-column probability matrix to binary predictions."""
    scores = _ordered_array(probabilities, name="probabilities")
    try:
        scores = scores.astype(np.float64)
    except (TypeError, ValueError) as error:
        raise TypeError("probabilities must contain numeric values.") from error

    if not np.isfinite(scores).all():
        raise ValueError("probabilities must be finite.")
    if ((scores < 0.0) | (scores > 1.0)).any():
        raise ValueError("probabilities must be between 0 and 1 inclusive.")

    try:
        threshold_array = np.asarray(thresholds, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise TypeError("thresholds must be a number or five numeric values.") from error

    if threshold_array.ndim == 0:
        threshold_array = np.full(len(LABEL_COLUMNS), threshold_array.item())
    elif threshold_array.shape != (len(LABEL_COLUMNS),):
        raise ValueError(
            f"thresholds must be a scalar or a vector of length "
            f"{len(LABEL_COLUMNS)}."
        )
    if not np.isfinite(threshold_array).all():
        raise ValueError("thresholds must be finite.")
    if ((threshold_array < 0.0) | (threshold_array > 1.0)).any():
        raise ValueError("thresholds must be between 0 and 1 inclusive.")

    return (scores >= threshold_array).astype(np.int8)


def _validate_ids(
    true_ids: Sequence[Hashable],
    pred_ids: Sequence[Hashable],
    *,
    n_rows: int,
) -> None:
    if true_ids is None or pred_ids is None:
        raise ValueError("Both true_ids and pred_ids are required.")
    if isinstance(true_ids, (str, bytes)) or isinstance(pred_ids, (str, bytes)):
        raise TypeError("true_ids and pred_ids must be sequences of essay IDs.")

    true_id_list = list(true_ids)
    pred_id_list = list(pred_ids)
    if len(true_id_list) != n_rows or len(pred_id_list) != n_rows:
        raise ValueError("ID counts must match the number of label rows.")

    for name, ids in (("true_ids", true_id_list), ("pred_ids", pred_id_list)):
        for value in ids:
            if not isinstance(value, Hashable):
                raise TypeError(f"{name} must contain hashable essay IDs.")
            missing = pd.isna(value)
            if not isinstance(missing, (bool, np.bool_)):
                raise TypeError(f"{name} must contain scalar essay IDs.")
            if missing or (isinstance(value, str) and not value.strip()):
                raise ValueError(f"{name} must not contain missing or empty IDs.")
        try:
            if len(set(ids)) != n_rows:
                raise ValueError(f"{name} must contain unique essay IDs.")
        except TypeError as error:
            raise TypeError(f"{name} must contain hashable essay IDs.") from error

    if true_id_list != pred_id_list:
        if set(true_id_list) == set(pred_id_list):
            raise ValueError(
                "Prediction ID order does not match true ID order; "
                "align predictions by ID before evaluation."
            )
        raise ValueError("true_ids and pred_ids contain different essay IDs.")


def _calculate_metrics(
    y_true: NDArray[np.int8], y_pred: NDArray[np.int8]
) -> dict[str, Any]:
    per_trait: dict[str, dict[str, float]] = {}
    for index, label in enumerate(LABEL_COLUMNS):
        trait_true = y_true[:, index]
        trait_pred = y_pred[:, index]
        true_negative = int(np.count_nonzero((trait_true == 0) & (trait_pred == 0)))
        false_positive = int(np.count_nonzero((trait_true == 0) & (trait_pred == 1)))
        specificity = (
            true_negative / (true_negative + false_positive)
            if true_negative + false_positive
            else 0.0
        )
        positive_f1 = float(f1_score(trait_true, trait_pred, zero_division=0))
        negative_f1 = float(
            f1_score(trait_true, trait_pred, pos_label=0, zero_division=0)
        )
        per_trait[label] = {
            "accuracy": float(accuracy_score(trait_true, trait_pred)),
            "precision": float(
                precision_score(trait_true, trait_pred, zero_division=0)
            ),
            "recall": float(recall_score(trait_true, trait_pred, zero_division=0)),
            "f1": positive_f1,
            "negative_f1": negative_f1,
            "specificity": float(specificity),
            "balanced_accuracy": float(
                (float(recall_score(trait_true, trait_pred, zero_division=0))
                 + specificity)
                / 2
            ),
            "macro_f1": float((positive_f1 + negative_f1) / 2),
        }

    return {
        "n_essays": int(y_true.shape[0]),
        "label_order": list(LABEL_COLUMNS),
        "per_trait": per_trait,
        "mean_trait_f1": float(
            np.mean([metrics["f1"] for metrics in per_trait.values()])
        ),
        "mean_trait_macro_f1": float(
            np.mean([metrics["macro_f1"] for metrics in per_trait.values()])
        ),
        "mean_trait_specificity": float(
            np.mean([metrics["specificity"] for metrics in per_trait.values()])
        ),
        "mean_trait_balanced_accuracy": float(
            np.mean([metrics["balanced_accuracy"] for metrics in per_trait.values()])
        ),
        "exact_match_accuracy": float(np.all(y_true == y_pred, axis=1).mean()),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
    }


def _confidence_interval(
    samples: NDArray[np.float64], *, confidence_level: float
) -> dict[str, float]:
    tail_probability = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(
        samples,
        [tail_probability, 1.0 - tail_probability],
    )
    return {"lower": float(lower), "upper": float(upper)}


def _bootstrap_intervals(
    y_true: NDArray[np.int8],
    y_pred: NDArray[np.int8],
    *,
    n_resamples: int,
    confidence_level: float,
    random_state: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(random_state)
    per_trait_samples = {
        label: {
            metric: np.empty(n_resamples, dtype=np.float64)
            for metric in _TRAIT_METRICS
        }
        for label in LABEL_COLUMNS
    }
    aggregate_samples = {
        metric: np.empty(n_resamples, dtype=np.float64)
        for metric in (
            "mean_trait_f1",
            "mean_trait_macro_f1",
            "mean_trait_specificity",
            "mean_trait_balanced_accuracy",
            "exact_match_accuracy",
            "hamming_loss",
        )
    }

    for resample_index in range(n_resamples):
        indices = rng.integers(0, len(y_true), size=len(y_true))
        metrics = _calculate_metrics(y_true[indices], y_pred[indices])
        for label in LABEL_COLUMNS:
            for metric in _TRAIT_METRICS:
                per_trait_samples[label][metric][resample_index] = metrics[
                    "per_trait"
                ][label][metric]
        for metric in aggregate_samples:
            aggregate_samples[metric][resample_index] = metrics[metric]

    return {
        "confidence_level": confidence_level,
        "n_resamples": n_resamples,
        "per_trait": {
            label: {
                metric: _confidence_interval(
                    samples, confidence_level=confidence_level
                )
                for metric, samples in metrics.items()
            }
            for label, metrics in per_trait_samples.items()
        },
        **{
            metric: _confidence_interval(
                samples, confidence_level=confidence_level
            )
            for metric, samples in aggregate_samples.items()
        },
    }


def evaluate_multilabel(
    y_true: Any,
    y_pred: Any,
    *,
    true_ids: Sequence[Hashable],
    pred_ids: Sequence[Hashable],
    n_bootstrap: int = 0,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> dict[str, Any]:
    """Validate predictions and compute the shared multilabel metrics.

    ``y_pred`` must contain hard binary labels (``n``/``y`` or 0/1), not
    probabilities. Use :func:`threshold_probabilities` to convert scores.
    Pass ``n_bootstrap > 0`` to add essay-level percentile confidence intervals.
    """
    true_matrix = _binary_matrix(y_true, name="y_true")
    pred_matrix = _binary_matrix(y_pred, name="y_pred")
    if true_matrix.shape != pred_matrix.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape; received "
            f"{true_matrix.shape} and {pred_matrix.shape}."
        )
    _validate_ids(true_ids, pred_ids, n_rows=true_matrix.shape[0])

    if isinstance(n_bootstrap, (bool, np.bool_)) or not isinstance(
        n_bootstrap, (int, np.integer)
    ):
        raise TypeError("n_bootstrap must be an integer.")
    if n_bootstrap < 0 or n_bootstrap == 1:
        raise ValueError("n_bootstrap must be 0 or at least 2.")
    if isinstance(confidence_level, (bool, np.bool_)) or not isinstance(
        confidence_level, (int, float, np.integer, np.floating)
    ):
        raise TypeError("confidence_level must be a number.")
    if not np.isfinite(confidence_level) or not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be strictly between 0 and 1.")
    if isinstance(random_state, (bool, np.bool_)) or not isinstance(
        random_state, (int, np.integer)
    ):
        raise TypeError("random_state must be an integer.")

    result = _calculate_metrics(true_matrix, pred_matrix)
    if n_bootstrap:
        result["confidence_intervals"] = _bootstrap_intervals(
            true_matrix,
            pred_matrix,
            n_resamples=int(n_bootstrap),
            confidence_level=float(confidence_level),
            random_state=int(random_state),
        )
    return result
