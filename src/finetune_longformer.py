"""Fine-tune Longformer for five independent essay-level binary labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation import (
    LABEL_COLUMNS,
    encode_labels,
    evaluate_multilabel,
    select_rows_by_ids,
    threshold_probabilities,
)


LOGGER = logging.getLogger("finetune_longformer")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ID_COLUMN = "#AUTHID"
TEXT_COLUMN = "TEXT"
CSV_ENCODING = "cp1252"
MODEL_NAME = "allenai/longformer-base-4096"


@dataclass(frozen=True)
class TrainingConfig:
    model_name: str = MODEL_NAME
    max_length: int = 4096
    chunk_stride: int = 512
    train_batch_size: int = 1
    evaluation_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    pad_to_multiple_of: int = 512
    max_epochs: int = 5
    early_stopping_patience: int = 2
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_gradient_norm: float = 1.0
    seed: int = 42
    gradient_checkpointing: bool = True
    token_length_batch_size: int = 16
    log_every_optimizer_steps: int = 25
    gpu_hourly_rate_usd: float | None = None


class EncodedEssays:
    def __init__(
        self,
        encodings: dict[str, list[list[list[int]]]],
        labels: np.ndarray | None,
    ) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {
            "chunks": [
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                }
                for input_ids, attention_mask in zip(
                    self.encodings["input_ids"][index],
                    self.encodings["attention_mask"][index],
                )
            ],
        }
        if self.labels is not None:
            item["labels"] = self.labels[index].tolist()
        return item


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def _require_training_dependencies() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import torch
        import transformers
        from torch.utils.data import DataLoader
        from tqdm.auto import tqdm
        from transformers import (
            AutoTokenizer,
            LongformerForSequenceClassification,
            get_linear_schedule_with_warmup,
        )
    except ImportError as error:
        raise RuntimeError(
            "Longformer training requires PyTorch, Transformers, and tqdm. "
            "Run the notebook setup cell in Google Colab."
        ) from error
    return (
        torch,
        transformers,
        DataLoader,
        tqdm,
        (AutoTokenizer, LongformerForSequenceClassification, get_linear_schedule_with_warmup),
    )


def load_labeled_split(path: Path, *, split_name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{split_name} data file does not exist: {path}")

    frame = pd.read_csv(path, encoding=CSV_ENCODING, dtype=str, keep_default_na=False)
    required = [ID_COLUMN, TEXT_COLUMN, *LABEL_COLUMNS]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{split_name} data is missing columns: {missing}")
    if frame.empty:
        raise ValueError(f"{split_name} data contains no essays.")
    if frame[ID_COLUMN].str.strip().eq("").any():
        raise ValueError(f"{split_name} data contains an empty essay ID.")
    if frame[TEXT_COLUMN].str.strip().eq("").any():
        raise ValueError(f"{split_name} data contains empty essay text.")
    if frame[ID_COLUMN].duplicated().any():
        raise ValueError(f"{split_name} data contains duplicate essay IDs.")

    labels = encode_labels(frame.loc[:, LABEL_COLUMNS])
    if ((labels.sum(axis=0) == 0) | (labels.sum(axis=0) == len(labels))).any():
        raise ValueError(
            f"{split_name} data must contain both classes for every trait."
        )
    return frame


def ensure_disjoint_splits(*frames: pd.DataFrame) -> None:
    for left_index, left in enumerate(frames):
        for right in frames[left_index + 1 :]:
            shared_ids = set(left[ID_COLUMN]) & set(right[ID_COLUMN])
            if shared_ids:
                raise ValueError(
                    "Data splits overlap in essay IDs "
                    f"({len(shared_ids)} shared IDs)."
                )
            shared_text = set(left[TEXT_COLUMN]) & set(right[TEXT_COLUMN])
            if shared_text:
                raise ValueError(
                    "Data splits overlap in essay text "
                    f"({len(shared_text)} shared essays)."
                )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _token_length_profile(
    texts: list[str],
    tokenizer: Any,
    *,
    max_length: int,
    chunk_stride: int,
    batch_size: int,
) -> dict[str, Any]:
    lengths: list[int] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )
        lengths.extend(len(input_ids) for input_ids in encoded["input_ids"])

    length_array = np.asarray(lengths, dtype=np.int64)
    window_step = max_length - chunk_stride
    excess_tokens = np.maximum(0, length_array - max_length)
    chunks_per_essay = 1 + np.ceil(excess_tokens / window_step).astype(np.int64)
    return {
        "essays": int(len(length_array)),
        "max_length": int(max_length),
        "chunk_stride": int(chunk_stride),
        "truncated_essays": 0,
        "windowed_essays": int(np.count_nonzero(length_array > max_length)),
        "total_chunks": int(chunks_per_essay.sum()),
        "max_chunks_per_essay": int(chunks_per_essay.max()),
        "p50_tokens": float(np.quantile(length_array, 0.50)),
        "p95_tokens": float(np.quantile(length_array, 0.95)),
        "p99_tokens": float(np.quantile(length_array, 0.99)),
        "max_tokens": int(length_array.max()),
    }


def _encode_texts(
    texts: list[str],
    tokenizer: Any,
    *,
    max_length: int,
    chunk_stride: int,
) -> dict[str, list[list[list[int]]]]:
    encoded = tokenizer(
        texts,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        stride=chunk_stride,
        return_overflowing_tokens=True,
        padding=False,
    )
    grouped = {
        "input_ids": [[] for _ in texts],
        "attention_mask": [[] for _ in texts],
    }
    sample_mapping = encoded.get("overflow_to_sample_mapping")
    if sample_mapping is None or len(sample_mapping) != len(encoded["input_ids"]):
        raise ValueError("Tokenizer did not return valid essay-to-window mappings.")
    for window_index, sample_index in enumerate(sample_mapping):
        essay_index = int(sample_index)
        if not 0 <= essay_index < len(texts):
            raise ValueError("Tokenizer returned an invalid essay-to-window mapping.")
        for key in grouped:
            grouped[key][essay_index].append(encoded[key][window_index])
    if any(not windows for windows in grouped["input_ids"]):
        raise ValueError("Tokenizer produced no windows for one or more essays.")
    return grouped


def _make_collator(tokenizer: Any, torch: Any, *, pad_to_multiple_of: int) -> Any:
    def collate(examples: list[dict[str, Any]]) -> dict[str, Any]:
        chunk_counts = [len(example["chunks"]) for example in examples]
        features = [
            chunk
            for example in examples
            for chunk in example["chunks"]
        ]
        batch = tokenizer.pad(
            features,
            padding=True,
            pad_to_multiple_of=pad_to_multiple_of,
            return_tensors="pt",
        )
        global_attention_mask = torch.zeros_like(batch["attention_mask"])
        global_attention_mask[:, 0] = 1
        batch["global_attention_mask"] = global_attention_mask
        batch["chunk_counts"] = chunk_counts
        if "labels" in examples[0]:
            batch["labels"] = torch.tensor(
                [example["labels"] for example in examples],
                dtype=torch.float32,
            )
        return batch

    return collate


def _aggregate_chunk_logits(chunk_logits: Any, chunk_counts: list[int], torch: Any) -> Any:
    if not chunk_counts or any(count < 1 for count in chunk_counts):
        raise ValueError("Every essay must have at least one encoded window.")
    if sum(chunk_counts) != int(chunk_logits.shape[0]):
        raise ValueError(
            "The number of chunk logits does not match the essay window counts."
        )
    return torch.stack(
        [essay_logits.mean(dim=0) for essay_logits in torch.split(chunk_logits, chunk_counts)]
    )


def _forward_window_logits(
    model: Any,
    inputs: dict[str, Any],
    chunk_counts: list[int],
    torch: Any,
) -> Any:
    window_count = int(inputs["input_ids"].shape[0])
    if not chunk_counts or sum(chunk_counts) != window_count:
        raise ValueError("Window inputs do not align with the essay window counts.")
    window_logits = []
    for window_index in range(window_count):
        one_window = {
            key: value[window_index : window_index + 1]
            for key, value in inputs.items()
        }
        window_logits.append(model(**one_window).logits)
    return torch.cat(window_logits, dim=0)


def _select_calibrated_thresholds(
    labels: np.ndarray, probabilities: np.ndarray
) -> tuple[list[float], list[float]]:
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 2 or probabilities.shape != labels.shape:
        raise ValueError("Labels and probabilities must be aligned 2D arrays.")
    if not np.isfinite(probabilities).all() or (
        (probabilities < 0) | (probabilities > 1)
    ).any():
        raise ValueError("Probabilities must be finite values between zero and one.")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Threshold calibration labels must be binary.")

    thresholds: list[float] = []
    macro_f1_scores: list[float] = []
    candidates = np.linspace(0.10, 0.90, 81)
    for label_index in range(labels.shape[1]):
        truth = labels[:, label_index].astype(bool)
        best_threshold = 0.5
        best_score = -1.0
        for threshold in candidates:
            predicted = probabilities[:, label_index] >= threshold
            tp = int(np.count_nonzero(predicted & truth))
            fp = int(np.count_nonzero(predicted & ~truth))
            fn = int(np.count_nonzero(~predicted & truth))
            tn = int(np.count_nonzero(~predicted & ~truth))
            positive_f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
            negative_f1 = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0
            score = (positive_f1 + negative_f1) / 2
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12
                and abs(threshold - 0.5) < abs(best_threshold - 0.5)
            ):
                best_threshold = float(threshold)
                best_score = score
        thresholds.append(best_threshold)
        macro_f1_scores.append(best_score)
    return thresholds, macro_f1_scores


def _validate_config(config: TrainingConfig) -> None:
    if config.pad_to_multiple_of <= 0:
        raise ValueError("pad_to_multiple_of must be positive.")
    if config.max_length < 512 or config.max_length % config.pad_to_multiple_of:
        raise ValueError(
            "max_length must be at least 512 and divisible by pad_to_multiple_of."
        )
    if config.chunk_stride < 0 or config.chunk_stride >= config.max_length - 2:
        raise ValueError("chunk_stride must be nonnegative and smaller than max_length - 2.")
    if config.train_batch_size <= 0 or config.evaluation_batch_size <= 0:
        raise ValueError("Batch sizes must be positive.")
    if config.gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive.")
    if config.token_length_batch_size <= 0:
        raise ValueError("token_length_batch_size must be positive.")
    if config.log_every_optimizer_steps <= 0:
        raise ValueError("log_every_optimizer_steps must be positive.")
    if config.max_epochs <= 0 or config.early_stopping_patience < 0:
        raise ValueError("Epoch and early-stopping settings are invalid.")
    if config.learning_rate <= 0 or config.weight_decay < 0:
        raise ValueError("Learning rate must be positive and weight decay nonnegative.")
    if config.max_gradient_norm <= 0:
        raise ValueError("max_gradient_norm must be positive.")
    if not 0 <= config.warmup_ratio < 1:
        raise ValueError("warmup_ratio must be in [0, 1).")
    if config.gpu_hourly_rate_usd is not None and config.gpu_hourly_rate_usd < 0:
        raise ValueError("gpu_hourly_rate_usd cannot be negative.")


def _set_seed(torch: Any, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _require_cuda(torch: Any) -> Any:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA GPU is required for this Longformer run. In Colab, select "
            "Runtime > Change runtime type > T4 GPU (or another available GPU)."
        )
    device = torch.device("cuda")
    LOGGER.info(
        "Using GPU: %s (%.1f GiB)",
        torch.cuda.get_device_name(0),
        torch.cuda.get_device_properties(0).total_memory / (1024**3),
    )
    return device


def _make_loader(
    frame: pd.DataFrame,
    tokenizer: Any,
    torch: Any,
    DataLoader: Any,
    *,
    config: TrainingConfig,
    batch_size: int,
    shuffle: bool,
    include_labels: bool = True,
) -> tuple[Any, dict[str, Any]]:
    texts = frame[TEXT_COLUMN].tolist()
    profile = _token_length_profile(
        texts,
        tokenizer,
        max_length=config.max_length,
        chunk_stride=config.chunk_stride,
        batch_size=config.token_length_batch_size,
    )
    encodings = _encode_texts(
        texts,
        tokenizer,
        max_length=config.max_length,
        chunk_stride=config.chunk_stride,
    )
    labels = (
        encode_labels(frame.loc[:, LABEL_COLUMNS]).astype(np.float32)
        if include_labels
        else None
    )
    dataset = EncodedEssays(encodings, labels)
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        collate_fn=_make_collator(
            tokenizer, torch, pad_to_multiple_of=config.pad_to_multiple_of
        ),
        pin_memory=True,
        num_workers=0,
    )
    return loader, profile


def _autocast(torch: Any, amp_dtype: Any) -> Any:
    return torch.autocast(device_type="cuda", dtype=amp_dtype)


def _evaluate_loader(
    model: Any,
    loader: Any,
    frame: pd.DataFrame,
    torch: Any,
    *,
    device: Any,
    amp_dtype: Any,
) -> tuple[dict[str, Any], np.ndarray, float]:
    model.eval()
    probability_batches: list[np.ndarray] = []
    total_loss = 0.0
    total_essays = 0
    loss_function = torch.nn.BCEWithLogitsLoss()

    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels").to(device, non_blocking=True)
            chunk_counts = batch.pop("chunk_counts")
            inputs = {
                key: value.to(device, non_blocking=True)
                for key, value in batch.items()
            }
            with _autocast(torch, amp_dtype):
                chunk_logits = _forward_window_logits(
                    model, inputs, chunk_counts, torch
                )
                essay_logits = _aggregate_chunk_logits(
                    chunk_logits.float(), chunk_counts, torch
                )
                loss = loss_function(essay_logits, labels)
            batch_size = int(labels.shape[0])
            total_loss += float(loss.item()) * batch_size
            total_essays += batch_size
            probabilities = torch.sigmoid(essay_logits)
            probability_batches.append(probabilities.cpu().numpy())

    all_probabilities = np.concatenate(probability_batches, axis=0)
    labels = encode_labels(frame.loc[:, LABEL_COLUMNS])
    predictions = threshold_probabilities(all_probabilities, 0.5)
    metrics = evaluate_multilabel(
        labels,
        predictions,
        true_ids=frame[ID_COLUMN].tolist(),
        pred_ids=frame[ID_COLUMN].tolist(),
    )
    return metrics, all_probabilities, total_loss / total_essays


def _save_training_curves(history: list[dict[str, Any]], output_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "training_curves.png"
    epochs = [row["epoch"] for row in history]

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label="Train")
    axes[0].plot(
        epochs, [row["validation_loss"] for row in history], marker="o", label="Validation"
    )
    axes[0].set_title("Binary cross-entropy loss by epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCEWithLogitsLoss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(
        epochs, [row["validation_mean_trait_f1"] for row in history], marker="o", label="Mean trait F1"
    )
    axes[1].plot(
        epochs,
        [row["validation_mean_trait_accuracy"] for row in history],
        marker="o",
        label="Mean trait accuracy",
    )
    axes[1].set_title("Validation metrics at threshold 0.5")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def _smoke_test(
    model: Any,
    loader: Any,
    torch: Any,
    *,
    device: Any,
    amp_dtype: Any,
) -> None:
    LOGGER.info("Running one-batch forward/backward GPU smoke test.")
    model.train()
    batch = next(iter(loader))
    labels = batch.pop("labels").to(device)
    chunk_counts = batch.pop("chunk_counts")
    inputs = {key: value.to(device) for key, value in batch.items()}
    model.zero_grad(set_to_none=True)
    with _autocast(torch, amp_dtype):
        chunk_logits = _forward_window_logits(model, inputs, chunk_counts, torch)
        essay_logits = _aggregate_chunk_logits(
            chunk_logits.float(), chunk_counts, torch
        )
        loss = torch.nn.BCEWithLogitsLoss()(essay_logits, labels)
    if essay_logits.shape != labels.shape:
        raise ValueError(
            f"Expected logits shape {tuple(labels.shape)}, "
            f"received {tuple(essay_logits.shape)}."
        )
    loss.backward()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    LOGGER.info(
        "Smoke test passed: logits=%s, BCE loss=%.4f.",
        tuple(essay_logits.shape),
        float(loss.item()),
    )


def train_longformer(
    data_dir: Path,
    artifact_dir: Path,
    config: TrainingConfig | None = None,
) -> dict[str, Any]:
    configure_logging()
    config = config or TrainingConfig()
    _validate_config(config)
    (
        torch,
        transformers,
        DataLoader,
        tqdm,
        transformer_components,
    ) = _require_training_dependencies()
    AutoTokenizer, LongformerForSequenceClassification, schedule_factory = (
        transformer_components
    )
    device = _require_cuda(torch)
    _set_seed(torch, config.seed)

    train_path = data_dir / "train.csv"
    validation_path = data_dir / "validation.csv"
    train_frame = load_labeled_split(train_path, split_name="training")
    validation_frame = load_labeled_split(
        validation_path, split_name="validation"
    )
    ensure_disjoint_splits(train_frame, validation_frame)

    LOGGER.info(
        "Loading pretrained tokenizer and model: %s",
        config.model_name,
    )
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    model = LongformerForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(LABEL_COLUMNS),
        problem_type="multi_label_classification",
    )
    model.config.problem_type = "multi_label_classification"
    model.config.use_cache = False
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)

    train_loader, train_token_profile = _make_loader(
        train_frame,
        tokenizer,
        torch,
        DataLoader,
        config=config,
        batch_size=config.train_batch_size,
        shuffle=True,
    )
    validation_loader, validation_token_profile = _make_loader(
        validation_frame,
        tokenizer,
        torch,
        DataLoader,
        config=config,
        batch_size=config.evaluation_batch_size,
        shuffle=False,
    )
    LOGGER.info(
        "Token lengths (including special tokens): train p50/p95/p99/max=%s/%s/%s/%s; "
        "windowed=%d/%d into %d chunks; validation windowed=%d/%d into %d chunks "
        "at max_length=%d and overlap=%d.",
        train_token_profile["p50_tokens"],
        train_token_profile["p95_tokens"],
        train_token_profile["p99_tokens"],
        train_token_profile["max_tokens"],
        train_token_profile["windowed_essays"],
        train_token_profile["essays"],
        train_token_profile["total_chunks"],
        validation_token_profile["windowed_essays"],
        validation_token_profile["essays"],
        validation_token_profile["total_chunks"],
        config.max_length,
        config.chunk_stride,
    )

    use_bfloat16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bfloat16 else torch.float16
    use_grad_scaler = not use_bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    LOGGER.info(
        "Mixed precision: %s",
        "bfloat16" if use_bfloat16 else "float16",
    )
    _smoke_test(model, train_loader, torch, device=device, amp_dtype=amp_dtype)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    updates_per_epoch = math.ceil(
        len(train_loader) / config.gradient_accumulation_steps
    )
    total_optimizer_steps = updates_per_epoch * config.max_epochs
    warmup_steps = int(total_optimizer_steps * config.warmup_ratio)
    scheduler = schedule_factory(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optimizer_steps,
    )
    LOGGER.info(
        "Training: %d train / %d validation essays; batch=%d, accumulation=%d "
        "(effective batch about %d); max epochs=%d; optimizer steps=%d; warmup=%d.",
        len(train_frame),
        len(validation_frame),
        config.train_batch_size,
        config.gradient_accumulation_steps,
        config.train_batch_size * config.gradient_accumulation_steps,
        config.max_epochs,
        total_optimizer_steps,
        warmup_steps,
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    best_model_dir = artifact_dir / "best_model"
    history: list[dict[str, Any]] = []
    best_validation_f1 = -1.0
    best_validation_probabilities: np.ndarray | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    global_optimizer_step = 0
    training_started = time.perf_counter()
    loss_function = torch.nn.BCEWithLogitsLoss()

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        total_train_loss = 0.0
        total_train_essays = 0
        progress = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"Epoch {epoch}/{config.max_epochs}",
            leave=True,
        )
        for batch_index, batch in progress:
            labels = batch.pop("labels").to(device, non_blocking=True)
            chunk_counts = batch.pop("chunk_counts")
            inputs = {
                key: value.to(device, non_blocking=True)
                for key, value in batch.items()
            }
            with _autocast(torch, amp_dtype):
                chunk_logits = _forward_window_logits(
                    model, inputs, chunk_counts, torch
                )
                essay_logits = _aggregate_chunk_logits(
                    chunk_logits.float(), chunk_counts, torch
                )
                loss = loss_function(essay_logits, labels)

            batch_size = int(labels.shape[0])
            total_train_loss += float(loss.item()) * batch_size
            total_train_essays += batch_size
            accumulation_group_start = (
                batch_index // config.gradient_accumulation_steps
            ) * config.gradient_accumulation_steps
            accumulation_group_size = min(
                config.gradient_accumulation_steps,
                len(train_loader) - accumulation_group_start,
            )
            scaler.scale(loss / accumulation_group_size).backward()

            is_accumulation_boundary = (
                (batch_index + 1) % config.gradient_accumulation_steps == 0
                or batch_index + 1 == len(train_loader)
            )
            if is_accumulation_boundary:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.max_gradient_norm
                )
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer_ran = not use_grad_scaler or scaler.get_scale() >= previous_scale
                if optimizer_ran:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_optimizer_step += 1
                if (
                    global_optimizer_step % config.log_every_optimizer_steps == 0
                    or batch_index + 1 == len(train_loader)
                ):
                    LOGGER.info(
                        "Epoch %d optimizer step %d/%d, batch loss %.4f, lr %.2e.",
                        epoch,
                        global_optimizer_step,
                        total_optimizer_steps,
                        float(loss.item()),
                        scheduler.get_last_lr()[0],
                    )

            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.1e}",
            )

        train_loss = total_train_loss / total_train_essays
        validation_metrics, validation_probabilities, validation_loss = _evaluate_loader(
            model,
            validation_loader,
            validation_frame,
            torch,
            device=device,
            amp_dtype=amp_dtype,
        )
        epoch_seconds = time.perf_counter() - epoch_started
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_mean_trait_f1": validation_metrics["mean_trait_f1"],
            "validation_mean_trait_accuracy": float(
                np.mean(
                    [
                        validation_metrics["per_trait"][label]["accuracy"]
                        for label in LABEL_COLUMNS
                    ]
                )
            ),
            "validation_exact_match_accuracy": validation_metrics[
                "exact_match_accuracy"
            ],
            "validation_hamming_loss": validation_metrics["hamming_loss"],
            "epoch_seconds": epoch_seconds,
        }
        history.append(row)
        LOGGER.info(
            "Epoch %d complete in %.1f min: train loss=%.4f, validation loss=%.4f, "
            "validation mean F1=%.4f, mean accuracy=%.4f.",
            epoch,
            epoch_seconds / 60,
            train_loss,
            validation_loss,
            validation_metrics["mean_trait_f1"],
            row["validation_mean_trait_accuracy"],
        )

        if validation_metrics["mean_trait_f1"] > best_validation_f1:
            best_validation_f1 = validation_metrics["mean_trait_f1"]
            best_validation_probabilities = validation_probabilities.copy()
            best_epoch = epoch
            epochs_without_improvement = 0
            best_model_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_model_dir, safe_serialization=True)
            tokenizer.save_pretrained(best_model_dir)
            LOGGER.info(
                "Saved new best checkpoint from epoch %d (validation mean F1 %.4f).",
                epoch,
                best_validation_f1,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.early_stopping_patience:
                LOGGER.info(
                    "Early stopping after %d epochs without validation F1 improvement.",
                    epochs_without_improvement,
                )
                break

    if best_validation_probabilities is None:
        raise RuntimeError("Training did not produce validation probabilities.")
    validation_labels = encode_labels(validation_frame.loc[:, LABEL_COLUMNS])
    calibrated_thresholds, validation_macro_f1 = _select_calibrated_thresholds(
        validation_labels,
        best_validation_probabilities,
    )
    LOGGER.info(
        "Validation-calibrated thresholds (EXT/NEU/AGR/CON/OPN): %s; "
        "per-trait macro F1: %s.",
        [round(value, 3) for value in calibrated_thresholds],
        [round(value, 3) for value in validation_macro_f1],
    )

    total_training_seconds = time.perf_counter() - training_started
    history_path = artifact_dir / "training_history.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)
    curve_path = _save_training_curves(history, artifact_dir)

    train_metadata = {
        "model_name": config.model_name,
        "best_epoch": best_epoch,
        "best_validation_mean_trait_f1": best_validation_f1,
        "calibrated_thresholds": calibrated_thresholds,
        "threshold_selection_metric": "per-trait macro F1 on validation",
        "validation_per_trait_macro_f1_at_calibrated_thresholds": validation_macro_f1,
        "training_essays": len(train_frame),
        "validation_essays": len(validation_frame),
        "train_token_lengths": train_token_profile,
        "validation_token_lengths": validation_token_profile,
        "train_csv_sha256": _sha256_file(train_path),
        "validation_csv_sha256": _sha256_file(validation_path),
        "seed": config.seed,
        "training_config": asdict(config),
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "mixed_precision": "bfloat16" if use_bfloat16 else "float16",
        "total_training_seconds": total_training_seconds,
        "training_gpu_hours": total_training_seconds / 3600,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = data_dir / "split_manifest.json"
    if manifest_path.is_file():
        train_metadata["split_manifest_sha256"] = _sha256_file(manifest_path)
    if config.gpu_hourly_rate_usd is not None:
        train_metadata["estimated_training_cost_usd"] = (
            total_training_seconds / 3600 * config.gpu_hourly_rate_usd
        )
    (artifact_dir / "metadata.json").write_text(
        json.dumps(train_metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    LOGGER.info("Best validation epoch: %d (mean F1 %.4f).", best_epoch, best_validation_f1)
    LOGGER.info("Saved model and tokenizer: %s", best_model_dir)
    LOGGER.info("Saved epoch metrics: %s", history_path)
    LOGGER.info("Saved training curves: %s", curve_path)
    return train_metadata


def _load_saved_model(
    artifact_dir: Path,
    torch: Any,
    model_class: Any,
    auto_tokenizer: Any,
    device: Any,
) -> tuple[Any, Any]:
    best_model_dir = artifact_dir / "best_model"
    if not best_model_dir.is_dir():
        raise FileNotFoundError(
            f"Saved best checkpoint does not exist: {best_model_dir}"
        )
    tokenizer = auto_tokenizer.from_pretrained(best_model_dir, use_fast=True)
    model = model_class.from_pretrained(best_model_dir)
    if model.config.num_labels != len(LABEL_COLUMNS):
        raise ValueError(
            f"Expected {len(LABEL_COLUMNS)} model outputs, "
            f"found {model.config.num_labels}."
        )
    model.to(device)
    return model, tokenizer


def evaluate_longformer(
    data_dir: Path,
    artifact_dir: Path,
    results_dir: Path,
    *,
    n_bootstrap: int = 1000,
    gpu_hourly_rate_usd: float | None = None,
    ids_file: Path | None = None,
) -> dict[str, Any]:
    configure_logging()
    if n_bootstrap < 0 or n_bootstrap == 1:
        raise ValueError("n_bootstrap must be zero or at least 2.")
    if gpu_hourly_rate_usd is not None and gpu_hourly_rate_usd < 0:
        raise ValueError("gpu_hourly_rate_usd cannot be negative.")
    (
        torch,
        transformers,
        DataLoader,
        _,
        transformer_components,
    ) = _require_training_dependencies()
    AutoTokenizer, LongformerForSequenceClassification, _ = transformer_components
    device = _require_cuda(torch)

    test_path = data_dir / "test.csv"
    train_frame = load_labeled_split(data_dir / "train.csv", split_name="training")
    validation_frame = load_labeled_split(
        data_dir / "validation.csv", split_name="validation"
    )
    test_frame = load_labeled_split(test_path, split_name="test")
    ensure_disjoint_splits(train_frame, validation_frame, test_frame)
    if ids_file is not None:
        test_frame = select_rows_by_ids(test_frame, ids_file)
        LOGGER.info(
            "Evaluating the %d essay IDs saved in %s.",
            len(test_frame),
            ids_file,
        )

    metadata_path = artifact_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Training metadata does not exist: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    config_values = metadata["training_config"]
    config = TrainingConfig(**config_values)
    calibrated_thresholds = metadata.get(
        "calibrated_thresholds", [0.5] * len(LABEL_COLUMNS)
    )
    if (
        len(calibrated_thresholds) != len(LABEL_COLUMNS)
        or any(not 0 <= float(value) <= 1 for value in calibrated_thresholds)
    ):
        raise ValueError("Saved calibrated thresholds are invalid.")
    model, tokenizer = _load_saved_model(
        artifact_dir,
        torch,
        LongformerForSequenceClassification,
        AutoTokenizer,
        device,
    )
    test_texts = test_frame[TEXT_COLUMN].tolist()
    test_token_profile = _token_length_profile(
        test_texts,
        tokenizer,
        max_length=config.max_length,
        chunk_stride=config.chunk_stride,
        batch_size=config.token_length_batch_size,
    )

    model.eval()
    torch.cuda.synchronize()
    inference_started = time.perf_counter()
    test_encodings = _encode_texts(
        test_texts,
        tokenizer,
        max_length=config.max_length,
        chunk_stride=config.chunk_stride,
    )
    test_dataset = EncodedEssays(test_encodings, labels=None)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.evaluation_batch_size,
        shuffle=False,
        collate_fn=_make_collator(
            tokenizer, torch, pad_to_multiple_of=config.pad_to_multiple_of
        ),
        pin_memory=True,
        num_workers=0,
    )
    probability_batches: list[np.ndarray] = []
    use_bfloat16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bfloat16 else torch.float16
    with torch.inference_mode():
        for batch in test_loader:
            chunk_counts = batch.pop("chunk_counts")
            inputs = {
                key: value.to(device, non_blocking=True)
                for key, value in batch.items()
            }
            with _autocast(torch, amp_dtype):
                chunk_logits = _forward_window_logits(
                    model, inputs, chunk_counts, torch
                )
            probability_batches.append(
                torch.sigmoid(
                    _aggregate_chunk_logits(chunk_logits.float(), chunk_counts, torch)
                ).cpu().numpy()
            )
    torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - inference_started
    probabilities = np.concatenate(probability_batches, axis=0)
    predictions = threshold_probabilities(probabilities, calibrated_thresholds)
    true_labels = encode_labels(test_frame.loc[:, LABEL_COLUMNS])
    essay_ids = test_frame[ID_COLUMN].tolist()
    metrics = evaluate_multilabel(
        true_labels,
        predictions,
        true_ids=essay_ids,
        pred_ids=essay_ids,
        n_bootstrap=n_bootstrap,
        random_state=config.seed,
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    predictions_frame = pd.DataFrame({ID_COLUMN: essay_ids})
    for index, label in enumerate(LABEL_COLUMNS):
        predictions_frame[label] = np.where(predictions[:, index] == 1, "y", "n")
        predictions_frame[f"{label}_probability"] = probabilities[:, index]
    predictions_path = results_dir / "longformer_test_predictions.csv"
    predictions_frame.to_csv(predictions_path, index=False)

    metrics_path = results_dir / "longformer_test_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    seconds_per_1000 = inference_seconds * 1000.0 / len(test_frame)
    if gpu_hourly_rate_usd is None:
        cost_description = "GPU hourly rate not configured"
        estimated_cost = None
    else:
        estimated_cost = seconds_per_1000 / 3600.0 * gpu_hourly_rate_usd
        cost_description = (
            f"${estimated_cost:.6f} per 1,000 essays "
            f"at ${gpu_hourly_rate_usd:.2f}/GPU-hour"
        )
    accuracy_values = [
        metrics["per_trait"][label]["accuracy"] for label in LABEL_COLUMNS
    ]
    f1_values = [metrics["per_trait"][label]["f1"] for label in LABEL_COLUMNS]
    table_row = {
        "approach": "Fine-tuned Longformer",
        "essays_tested": len(test_frame),
        "accuracy_per_trait_EXT_NEU_AGR_CON_OPN": accuracy_values,
        "f1_per_trait_EXT_NEU_AGR_CON_OPN": f1_values,
        "mean_trait_f1": metrics["mean_trait_f1"],
        "mean_trait_macro_f1": metrics["mean_trait_macro_f1"],
        "mean_trait_balanced_accuracy": metrics["mean_trait_balanced_accuracy"],
        "exact_match_accuracy": metrics["exact_match_accuracy"],
        "hamming_loss": metrics["hamming_loss"],
        "classification_thresholds": {
            label: float(calibrated_thresholds[index])
            for index, label in enumerate(LABEL_COLUMNS)
        },
        "cost_per_1000_essays": cost_description,
        "estimated_inference_cost_per_1000_usd": estimated_cost,
        "inference_gpu": torch.cuda.get_device_name(0),
        "inference_seconds_per_1000_essays": seconds_per_1000,
    }
    table_path = results_dir / "longformer_results_table_row.json"
    table_path.write_text(
        json.dumps(table_row, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    test_metadata = {
        "test_csv_sha256": _sha256_file(test_path),
        "test_token_lengths": test_token_profile,
        "classification_thresholds": {
            label: float(calibrated_thresholds[index])
            for index, label in enumerate(LABEL_COLUMNS)
        },
        "n_bootstrap": n_bootstrap,
        "inference_seconds": inference_seconds,
        "inference_seconds_per_1000_essays": seconds_per_1000,
        "inference_gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "estimated_inference_cost_per_1000_usd": estimated_cost,
    }
    (results_dir / "longformer_test_metadata.json").write_text(
        json.dumps(test_metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\nAssignment results table entry (label order: EXT / NEU / AGR / CON / OPN)")
    print(f"Approach: {table_row['approach']}")
    print(f"Essays tested: {table_row['essays_tested']}")
    print("Accuracy per trait: " + " / ".join(f"{x:.3f}" for x in accuracy_values))
    print("F1 per trait: " + " / ".join(f"{x:.3f}" for x in f1_values))
    print(f"Mean trait F1: {metrics['mean_trait_f1']:.3f}")
    print(f"Mean trait macro F1: {metrics['mean_trait_macro_f1']:.3f}")
    print(
        "Mean trait balanced accuracy: "
        f"{metrics['mean_trait_balanced_accuracy']:.3f}"
    )
    print(f"Exact-match accuracy: {metrics['exact_match_accuracy']:.3f}")
    print(f"Hamming loss: {metrics['hamming_loss']:.3f}")
    print(
        f"Cost per 1,000 essays: {cost_description}; "
        f"{seconds_per_1000:.2f} inference seconds"
    )
    if "confidence_intervals" in metrics:
        interval = metrics["confidence_intervals"]["mean_trait_f1"]
        print(
            "Mean trait F1 95% bootstrap CI: "
            f"[{interval['lower']:.3f}, {interval['upper']:.3f}]"
        )
    LOGGER.info("Saved test metrics: %s", metrics_path)
    LOGGER.info("Saved test predictions: %s", predictions_path)
    LOGGER.info("Saved comparison-table row: %s", table_path)
    return table_row


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune and evaluate Longformer on the essay trait splits."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    train_parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "longformer",
    )
    test_parser = subparsers.add_parser("test")
    test_parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    test_parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "longformer",
    )
    test_parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "longformer",
    )
    test_parser.add_argument("--bootstrap-samples", type=int, default=1000)
    test_parser.add_argument("--gpu-hourly-rate-usd", type=float)
    test_parser.add_argument(
        "--ids-file",
        type=Path,
        help="Evaluate only these essay IDs, in the order listed by the CSV.",
    )
    return parser


def main() -> None:
    configure_logging()
    args = build_parser().parse_args()
    if args.command == "train":
        train_longformer(args.data_dir, args.artifact_dir)
    elif args.command == "test":
        evaluate_longformer(
            args.data_dir,
            args.artifact_dir,
            args.results_dir,
            n_bootstrap=args.bootstrap_samples,
            gpu_hourly_rate_usd=args.gpu_hourly_rate_usd,
            ids_file=args.ids_file,
        )
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
