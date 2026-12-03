"""Run a resumable, quota-aware Gemini zero-shot multilabel evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

from src.evaluation import (
    LABEL_COLUMNS,
    encode_labels,
    evaluate_multilabel,
    select_rows_by_ids,
)


LOGGER = logging.getLogger("gemini_classifier")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ID_COLUMN = "#AUTHID"
TEXT_COLUMN = "TEXT"
CSV_ENCODING = "cp1252"
DEFAULT_MODEL = "gemini-3.8-flash"
MODEL_PRICES_USD_PER_MILLION = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.8-flash": (0.75, 3.75),
}
DEFAULT_INPUT_PRICE, DEFAULT_OUTPUT_PRICE = MODEL_PRICES_USD_PER_MILLION[
    DEFAULT_MODEL
]
DEFAULT_PROMPT_FILE = PROJECT_ROOT / "config" / "gemini_personality_prompt_v2.json"
GEMINI_INPUT_CONTEXT_LIMIT = 1_048_576
DEFAULT_INPUT_CONTEXT_BUDGET = 900_000
PACIFIC = ZoneInfo("America/Los_Angeles")

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        label: {
            "type": "string",
            "enum": ["y", "n"],
            "description": f"Binary dataset label for {label}.",
        }
        for label in LABEL_COLUMNS
    },
    "required": list(LABEL_COLUMNS),
}


@dataclass(frozen=True)
class GeminiConfig:
    model: str = DEFAULT_MODEL
    seed: int = 42
    thinking_level: str = "low"
    max_output_tokens: int = 256
    request_timeout_seconds: float = 120.0
    requests_per_minute: int = 12
    input_tokens_per_minute: int = 200_000
    requests_per_pacific_day: int = 450
    max_input_tokens_per_request: int = DEFAULT_INPUT_CONTEXT_BUDGET
    max_attempts_per_pair: int = 3
    bootstrap_samples: int = 1000
    input_price_usd_per_million: float = DEFAULT_INPUT_PRICE
    output_price_usd_per_million: float = DEFAULT_OUTPUT_PRICE

    @property
    def generation_config(self) -> dict[str, Any]:
        return {
            "thinking_level": self.thinking_level,
            "max_output_tokens": self.max_output_tokens,
            "seed": self.seed,
        }


class QuotaBudgetReached(RuntimeError):
    """Raised when the configured local API request budget is exhausted."""


class UnresolvedRequestError(RuntimeError):
    """Raised when a prior API call may have completed but was not journaled."""


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def load_split(path: Path, *, split_name: str) -> pd.DataFrame:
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
    if frame[ID_COLUMN].duplicated().any():
        raise ValueError(f"{split_name} data contains duplicate essay IDs.")
    if frame[TEXT_COLUMN].str.strip().eq("").any():
        raise ValueError(f"{split_name} data contains empty essay text.")
    encode_labels(frame.loc[:, LABEL_COLUMNS], name=f"{split_name} labels")
    return frame


def choose_subset(
    frame: pd.DataFrame,
    *,
    sample_size: int | None,
    seed: int,
    ids_file: Path | None = None,
) -> pd.DataFrame:
    if ids_file is not None:
        selected = select_rows_by_ids(frame, ids_file, id_column=ID_COLUMN)
        if sample_size is not None and len(selected) != sample_size:
            raise ValueError(
                f"Essay-ID file contains {len(selected)} IDs, but "
                f"sample_size={sample_size} was requested."
            )
        return selected
    if sample_size is None or sample_size == len(frame):
        return frame.copy()
    if isinstance(sample_size, bool) or sample_size < 1 or sample_size > len(frame):
        raise ValueError(
            f"sample_size must be between 1 and {len(frame)}, or None for all."
        )
    if sample_size == 1:
        selected = [random.Random(seed).randrange(len(frame))]
    else:
        labels = encode_labels(frame.loc[:, LABEL_COLUMNS], name="subset labels")
        splitter = MultilabelStratifiedShuffleSplit(
            n_splits=1,
            test_size=sample_size,
            random_state=seed,
        )
        _, selected_indices = next(
            splitter.split(np.zeros((len(frame), 1), dtype=np.int8), labels)
        )
        selected = sorted(int(index) for index in selected_indices)
        rng = np.random.default_rng(seed)
        target_counts = labels.sum(axis=0) * sample_size / len(frame)
        while len(selected) > sample_size:
            current_counts = labels[selected].sum(axis=0)
            removal_scores = np.abs(
                current_counts[np.newaxis, :]
                - labels[selected]
                - target_counts[np.newaxis, :]
            ).sum(axis=1)
            best = np.flatnonzero(removal_scores == removal_scores.min())
            selected.pop(int(rng.choice(best)))
        while len(selected) < sample_size:
            remaining = sorted(set(range(len(frame))) - set(selected))
            current_counts = labels[selected].sum(axis=0)
            addition_scores = np.abs(
                current_counts[np.newaxis, :]
                + labels[remaining]
                - target_counts[np.newaxis, :]
            ).sum(axis=1)
            best = np.flatnonzero(addition_scores == addition_scores.min())
            selected.append(remaining[int(rng.choice(best))])
        selected.sort()
    return frame.iloc[selected].copy()


def load_label_semantics(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Label semantics file does not exist: {path}")
    with path.open(encoding="utf-8") as file:
        semantics = json.load(file)
    if semantics.get("verified") is not True:
        raise ValueError(
            "Label directions are not verified. Confirm the dataset documentation, "
            "then complete config/gemini_label_semantics.json before any API call."
        )
    source = semantics.get("source_or_documentation")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Verified label semantics must cite their source.")
    definitions = semantics.get("definitions")
    if not isinstance(definitions, dict) or set(definitions) != set(LABEL_COLUMNS):
        raise ValueError(
            f"Label semantics must define exactly these columns: {LABEL_COLUMNS}."
        )
    for label in LABEL_COLUMNS:
        definition = definitions[label]
        if not isinstance(definition, dict):
            raise ValueError(f"Semantics for {label} must be an object.")
        for key in ("trait_name", "y_means", "n_means"):
            value = definition.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Semantics for {label} needs a non-empty {key}.")
    return semantics


def load_prompt_template(path: Path = DEFAULT_PROMPT_FILE) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Gemini prompt file does not exist: {path}")
    with path.open(encoding="utf-8") as file:
        template = json.load(file)
    if not isinstance(template, dict):
        raise ValueError("Gemini prompt file must contain a JSON object.")
    version_value = template.get("version")
    system_template = template.get("system_instruction_template")
    user_template = template.get("user_input_template")
    if not isinstance(version_value, str) or not version_value.strip():
        raise ValueError("Gemini prompt file needs a non-empty version.")
    if (
        not isinstance(system_template, str)
        or system_template.count("{trait_definitions}") != 1
    ):
        raise ValueError(
            "System prompt template must contain {trait_definitions} exactly once."
        )
    if not isinstance(user_template, str) or user_template.count("{essay_text}") != 1:
        raise ValueError(
            "User prompt template must contain {essay_text} exactly once."
        )
    return {
        "version": version_value,
        "system_instruction_template": system_template,
        "user_input_template": user_template,
    }


def build_system_instruction(
    semantics: dict[str, Any],
    prompt_template: dict[str, str] | None = None,
) -> str:
    prompt_template = prompt_template or load_prompt_template()
    trait_lines = []
    for label in LABEL_COLUMNS:
        definition = semantics["definitions"][label]
        trait_lines.append(
            f"- {label} ({definition['trait_name']}): "
            f"y = {definition['y_means']}; n = {definition['n_means']}."
        )
    return prompt_template["system_instruction_template"].replace(
        "{trait_definitions}", "\n".join(trait_lines)
    )


def build_user_input(
    essay_text: str,
    user_input_template: str | None = None,
) -> str:
    if user_input_template is None:
        user_input_template = load_prompt_template()["user_input_template"]
    if user_input_template.count("{essay_text}") != 1:
        raise ValueError("User prompt template must contain {essay_text} exactly once.")
    return user_input_template.replace("{essay_text}", essay_text)


def make_prompt_hash(
    *,
    model: str,
    system_instruction: str,
    user_input_template: str,
    prompt_version: str,
    config: GeminiConfig,
) -> str:
    payload = {
        "model": model,
        "api_method": "models.generate_content",
        "system_instruction": system_instruction,
        "user_input_template": user_input_template,
        "prompt_version": prompt_version,
        "response_schema": RESPONSE_SCHEMA,
        "generation_config": config.generation_config,
        "input_price_usd_per_million_tokens": config.input_price_usd_per_million,
        "output_price_usd_per_million_tokens": config.output_price_usd_per_million,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def estimate_input_tokens(
    *, system_instruction: str, user_input: str
) -> int:
    # Google documents a rough average of four characters per Gemini token.
    character_count = (
        len(system_instruction)
        + len(user_input)
        + len(json.dumps(RESPONSE_SCHEMA, ensure_ascii=False))
    )
    return max(1, math.ceil(character_count / 4))


def parse_prediction(response_text: str | None) -> dict[str, str]:
    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("Gemini returned no structured text.")
    try:
        prediction = json.loads(response_text)
    except json.JSONDecodeError as error:
        raise ValueError("Gemini response is not valid JSON.") from error
    if not isinstance(prediction, dict) or set(prediction) != set(LABEL_COLUMNS):
        raise ValueError(
            f"Gemini JSON keys must be exactly {LABEL_COLUMNS} in any order."
        )
    invalid = {
        label: value
        for label, value in prediction.items()
        if not isinstance(value, str) or value not in ("y", "n")
    }
    if invalid:
        raise ValueError(f"Gemini label values must be 'y' or 'n': {invalid}.")
    return {label: prediction[label] for label in LABEL_COLUMNS}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Malformed JSONL at {path}:{line_number}; preserving the "
                    "file and stopping rather than skipping request history."
                ) from error
            if not isinstance(record, dict):
                raise ValueError(f"JSONL record at {path}:{line_number} is not an object.")
            records.append(record)
    return records


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temporary_path.replace(path)


def _parse_utc_timestamp(value: str) -> datetime:
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        raise ValueError(f"Timestamp must include a timezone: {value!r}")
    return timestamp.astimezone(timezone.utc)


class QuotaLimiter:
    """Conservative local request, RPM, and estimated-input-TPM limiter."""

    def __init__(
        self,
        *,
        config: GeminiConfig,
        journal_path: Path,
        sleep: Any = time.sleep,
        now: Any = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.config = config
        self.journal_path = journal_path
        self.sleep = sleep
        self.now = now
        self.recent: list[tuple[datetime, int]] = []
        self.requests_today = 0
        today = self.now().astimezone(PACIFIC).date()
        for record in _read_jsonl(journal_path):
            if record.get("event") != "request_started":
                continue
            timestamp = _parse_utc_timestamp(record["timestamp_utc"])
            if timestamp.astimezone(PACIFIC).date() == today:
                self.requests_today += 1
            if (self.now() - timestamp).total_seconds() < 60:
                self.recent.append(
                    (timestamp, int(record.get("estimated_input_tokens", 0)))
                )
        self.current_pacific_day = today

    def reserve(self, estimated_input_tokens: int) -> None:
        if estimated_input_tokens > self.config.input_tokens_per_minute:
            raise QuotaBudgetReached(
                "One essay's estimated input exceeds the configured TPM budget."
            )
        while True:
            now = self.now()
            today = now.astimezone(PACIFIC).date()
            if today != self.current_pacific_day:
                self.current_pacific_day = today
                self.requests_today = 0
            self.recent = [
                (timestamp, tokens)
                for timestamp, tokens in self.recent
                if (now - timestamp).total_seconds() < 60
            ]
            if self.requests_today >= self.config.requests_per_pacific_day:
                raise QuotaBudgetReached(
                    "Configured Pacific-day request budget reached. Resume after "
                    "the daily window resets or adjust limits to verified project quotas."
                )
            token_sum = sum(tokens for _, tokens in self.recent)
            if (
                len(self.recent) < self.config.requests_per_minute
                and token_sum + estimated_input_tokens
                <= self.config.input_tokens_per_minute
                and (
                    not self.recent
                    or (now - self.recent[-1][0]).total_seconds()
                    >= 60.0 / self.config.requests_per_minute
                )
            ):
                self.requests_today += 1
                self.recent.append((now, estimated_input_tokens))
                return

            wait_candidates = []
            if (
                len(self.recent) >= self.config.requests_per_minute
                or token_sum + estimated_input_tokens
                > self.config.input_tokens_per_minute
            ):
                wait_candidates.append(
                    60.0 - (now - self.recent[0][0]).total_seconds() + 0.05
                )
            if self.recent:
                wait_candidates.append(
                    60.0 / self.config.requests_per_minute
                    - (now - self.recent[-1][0]).total_seconds()
                    + 0.05
                )
            wait_seconds = max(0.1, max(wait_candidates, default=0.1))
            LOGGER.info(
                "Quota pacing: sleeping %.1f seconds (RPM=%d/%d, "
                "estimated input TPM=%d/%d, Pacific-day requests=%d/%d).",
                wait_seconds,
                len(self.recent),
                self.config.requests_per_minute,
                token_sum,
                self.config.input_tokens_per_minute,
                self.requests_today,
                self.config.requests_per_pacific_day,
            )
            self.sleep(wait_seconds)


def _provider_status_code(error: Exception) -> int | None:
    candidates = [
        getattr(error, "code", None),
        getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ]
    for candidate in candidates:
        try:
            parsed = int(candidate)
        except (TypeError, ValueError):
            continue
        if 100 <= parsed <= 599:
            return parsed
    return None


def _extract_usage(response: Any) -> dict[str, int | None]:
    usage = getattr(response, "usage_metadata", None)
    input_tokens = getattr(usage, "prompt_token_count", None)
    output_tokens = getattr(usage, "candidates_token_count", None)
    thought_tokens = getattr(usage, "thoughts_token_count", None)
    return {
        "input_tokens": int(input_tokens) if input_tokens is not None else None,
        "output_tokens": int(output_tokens) if output_tokens is not None else None,
        "thought_tokens": int(thought_tokens) if thought_tokens is not None else 0,
    }


def _build_experiment_fingerprint(
    *,
    prompt_hash: str,
    split_name: str,
    selected_ids: list[str],
    runs: int,
    config: GeminiConfig,
    data_hash: str,
) -> str:
    payload = {
        "prompt_hash": prompt_hash,
        "split": split_name,
        "selected_ids": selected_ids,
        "runs": runs,
        "inference_config": {
            "model": config.model,
            "seed": config.seed,
            "thinking_level": config.thinking_level,
            "max_output_tokens": config.max_output_tokens,
            "max_input_tokens_per_request": config.max_input_tokens_per_request,
        },
        "data_hash": data_hash,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_data_use_environment() -> str:
    tier = os.environ.get("GEMINI_API_TIER", "").strip().lower()
    if tier not in ("free", "paid"):
        raise RuntimeError(
            "Set GEMINI_API_TIER to the verified tier for the API project "
            "('free' or 'paid'). Check current Google API terms and project settings."
        )
    if os.environ.get("GEMINI_DATA_USE_AUTHORIZED", "").strip().lower() != "yes":
        raise RuntimeError(
            "The original WCPR dataset guidelines prohibit sending the database "
            "to another party. Do not send these essays to Gemini unless you have "
            "explicit written authorization covering this use; only then set "
            "GEMINI_DATA_USE_AUTHORIZED=yes."
        )
    if (
        tier == "free"
        and os.environ.get("GEMINI_FREE_TIER_DATA_USE_ACCEPTED", "").strip().lower()
        != "yes"
    ):
        raise RuntimeError(
            "Google's free-tier terms say submitted content may be used to improve "
            "products. Review those terms and, if acceptable for this authorized "
            "dataset use, set GEMINI_FREE_TIER_DATA_USE_ACCEPTED=yes."
        )
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Store the key in an environment variable, "
            "not in source, notebooks, or logs."
        )
    return tier


def _make_client(config: GeminiConfig) -> Any:
    _check_data_use_environment()
    try:
        from google import genai
        from google.genai import types
    except ImportError as error:
        raise RuntimeError(
            "Gemini calls require google-genai>=2.34.0,<3. Install "
            "requirements-gemini.txt first."
        ) from error
    return genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=types.HttpOptions(
            timeout=round(config.request_timeout_seconds * 1000)
        ),
    )


def _load_experiment_records(
    journal_path: Path, *, fingerprint: str
) -> tuple[set[tuple[str, int]], list[dict[str, Any]]]:
    records = _read_jsonl(journal_path)
    finished_ids = {
        record["attempt_id"]
        for record in records
        if record.get("event") in ("request_succeeded", "request_failed")
    }
    unknown = [
        record
        for record in records
        if record.get("event") == "request_started"
        and record.get("fingerprint") == fingerprint
        and record["attempt_id"] not in finished_ids
    ]
    successful_pairs = {
        (record["essay_id"], int(record["run_number"]))
        for record in records
        if record.get("event") == "request_succeeded"
        and record.get("fingerprint") == fingerprint
    }
    return successful_pairs, unknown


def _request_one(
    *,
    client: Any,
    essay_id: str,
    essay_text: str,
    run_number: int,
    config: GeminiConfig,
    system_instruction: str,
    user_input_template: str | None = None,
    prompt_hash: str,
    fingerprint: str,
    journal_path: Path,
    quota_journal_path: Path,
    limiter: QuotaLimiter,
    show_prediction: bool = False,
) -> dict[str, Any] | None:
    user_input = build_user_input(essay_text, user_input_template)
    estimated_tokens = estimate_input_tokens(
        system_instruction=system_instruction,
        user_input=user_input,
    )
    if estimated_tokens > config.max_input_tokens_per_request:
        raise ValueError(
            f"Estimated request input is {estimated_tokens:,} tokens, above the "
            f"configured safety budget of {config.max_input_tokens_per_request:,}. "
            "No truncation was attempted and no API request was sent."
        )
    if config.max_input_tokens_per_request > GEMINI_INPUT_CONTEXT_LIMIT:
        raise ValueError(
            "The configured input safety budget exceeds Gemini's documented "
            f"context limit of {GEMINI_INPUT_CONTEXT_LIMIT:,} tokens."
        )

    for attempt_number in range(1, config.max_attempts_per_pair + 1):
        limiter.reserve(estimated_tokens)
        attempt_id = uuid.uuid4().hex
        started = datetime.now(timezone.utc)
        _append_jsonl(
            quota_journal_path,
            {
                "event": "request_started",
                "attempt_id": attempt_id,
                "timestamp_utc": started.isoformat(),
                "estimated_input_tokens": estimated_tokens,
                "model": config.model,
                "experiment_fingerprint": fingerprint,
            },
        )
        _append_jsonl(
            journal_path,
            {
                "event": "request_started",
                "attempt_id": attempt_id,
                "timestamp_utc": started.isoformat(),
                "essay_id": essay_id,
                "run_number": run_number,
                "attempt_number": attempt_number,
                "estimated_input_tokens": estimated_tokens,
                "fingerprint": fingerprint,
                "prompt_hash": prompt_hash,
                "model": config.model,
            },
        )
        LOGGER.info(
            "Request: essay %s, run %d, attempt %d/%d (estimated input %d tokens).",
            essay_id,
            run_number,
            attempt_number,
            config.max_attempts_per_pair,
            estimated_tokens,
        )
        call_started = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=config.model,
                contents=user_input,
                config={
                    "system_instruction": system_instruction,
                    "response_mime_type": "application/json",
                    "response_json_schema": RESPONSE_SCHEMA,
                    "thinking_config": {
                        "thinking_level": config.thinking_level.upper()
                    },
                    "max_output_tokens": config.max_output_tokens,
                    "seed": config.seed,
                },
            )
        except Exception as error:
            status_code = _provider_status_code(error)
            retryable = status_code in (429, 500, 502, 503, 504) or isinstance(
                error, (TimeoutError, ConnectionError, httpx.TransportError)
            )
            _append_jsonl(
                journal_path,
                {
                    "event": "request_failed",
                    "attempt_id": attempt_id,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "essay_id": essay_id,
                    "run_number": run_number,
                    "attempt_number": attempt_number,
                    "fingerprint": fingerprint,
                    "prompt_hash": prompt_hash,
                    "model": config.model,
                    "failure_kind": type(error).__name__,
                    "status_code": status_code,
                    "retryable": retryable,
                    "latency_seconds": max(
                        0.0, time.perf_counter() - call_started
                    ),
                },
            )
            if not retryable:
                raise RuntimeError(
                    f"Gemini request failed for essay {essay_id}, run {run_number} "
                    f"({type(error).__name__}, status={status_code}); details were "
                    "intentionally not persisted because provider messages can "
                    "contain sensitive content."
                ) from error
            LOGGER.warning(
                "Transient Gemini request failure for essay %s, run %d "
                "(status=%s).",
                essay_id,
                run_number,
                status_code,
            )
            if status_code == 429 and attempt_number == config.max_attempts_per_pair:
                raise QuotaBudgetReached(
                    "Gemini returned repeated 429 responses. Stopping to avoid "
                    "burning requests against an exhausted project quota."
                ) from error
        else:
            raw_output = getattr(response, "text", None)
            try:
                prediction = parse_prediction(raw_output)
            except ValueError as error:
                _append_jsonl(
                    journal_path,
                    {
                        "event": "request_failed",
                        "attempt_id": attempt_id,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "essay_id": essay_id,
                        "run_number": run_number,
                        "attempt_number": attempt_number,
                        "fingerprint": fingerprint,
                        "prompt_hash": prompt_hash,
                        "model": config.model,
                        "failure_kind": "invalid_structured_output",
                        "usage": _extract_usage(response),
                        "latency_seconds": max(
                            0.0, time.perf_counter() - call_started
                        ),
                    },
                )
                LOGGER.warning(
                    "Invalid structured output for essay %s, run %d: %s",
                    essay_id,
                    run_number,
                    error,
                )
            else:
                usage = _extract_usage(response)
                completed = {
                    "event": "request_succeeded",
                    "attempt_id": attempt_id,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "essay_id": essay_id,
                    "run_number": run_number,
                    "attempt_number": attempt_number,
                    "fingerprint": fingerprint,
                    "prompt_hash": prompt_hash,
                    "model": config.model,
                    "response_id": getattr(response, "response_id", None),
                    "prediction": prediction,
                    "raw_output": raw_output,
                    "usage": usage,
                    "latency_seconds": max(
                        0.0, time.perf_counter() - call_started
                    ),
                }
                _append_jsonl(journal_path, completed)
                LOGGER.info(
                    "Validated prediction saved for essay %s, run %d.",
                    essay_id,
                    run_number,
                )
                if show_prediction:
                    LOGGER.info(
                        "Validated model labels for essay %s/run %d: %s",
                        essay_id,
                        run_number,
                        json.dumps(prediction, sort_keys=True),
                    )
                return completed

        if attempt_number < config.max_attempts_per_pair:
            backoff = min(2 ** (attempt_number - 1), 30)
            LOGGER.info("Retrying after %d seconds.", backoff)
            time.sleep(backoff)
    return None


def _complete_evaluation(
    *,
    frame: pd.DataFrame,
    runs: int,
    fingerprint: str,
    journal_path: Path,
    output_dir: Path,
    config: GeminiConfig,
    split_name: str,
) -> bool:
    records = _read_jsonl(journal_path)
    successes = {
        (record["essay_id"], int(record["run_number"])): record
        for record in records
        if record.get("event") == "request_succeeded"
        and record.get("fingerprint") == fingerprint
    }
    ids = frame[ID_COLUMN].astype(str).tolist()
    expected = {(essay_id, run) for essay_id in ids for run in range(1, runs + 1)}
    missing = expected - set(successes)
    if missing:
        LOGGER.warning(
            "Evaluation pending: %d of %d essay/run pairs are not successful yet. "
            "The next run will resume missing pairs.",
            len(missing),
            len(expected),
        )
        return False

    true_labels = encode_labels(frame.loc[:, LABEL_COLUMNS], name=f"{split_name} labels")
    run_predictions: dict[int, np.ndarray] = {}
    run_metrics: dict[int, dict[str, Any]] = {}
    for run_number in range(1, runs + 1):
        predictions = np.asarray(
            [
                [successes[(essay_id, run_number)]["prediction"][label] for label in LABEL_COLUMNS]
                for essay_id in ids
            ],
            dtype=object,
        )
        run_predictions[run_number] = predictions
        metrics = evaluate_multilabel(
            true_labels,
            predictions,
            true_ids=ids,
            pred_ids=ids,
            n_bootstrap=config.bootstrap_samples,
            random_state=42,
        )
        run_metrics[run_number] = metrics
        _write_json(
            output_dir / f"gemini_{split_name}_run_{run_number}_metrics.json",
            metrics,
        )

    prediction_frame: dict[str, Any] = {ID_COLUMN: ids}
    for run_number, predictions in run_predictions.items():
        for label_index, label in enumerate(LABEL_COLUMNS):
            prediction_frame[f"{label}_run_{run_number}"] = predictions[:, label_index]
    pd.DataFrame(prediction_frame).to_csv(
        output_dir / f"gemini_{split_name}_predictions.csv",
        index=False,
        encoding="utf-8",
    )

    if runs >= 2:
        first = run_predictions[1]
        repeat = run_predictions[2]
        agreement_by_trait = {
            label: float((first[:, index] == repeat[:, index]).mean())
            for index, label in enumerate(LABEL_COLUMNS)
        }
        repeatability = {
            "essays_compared": len(ids),
            "exact_five_label_agreement": float((first == repeat).all(axis=1).mean()),
            "per_trait_agreement": agreement_by_trait,
            "run_1_mean_trait_f1": run_metrics[1]["mean_trait_f1"],
            "run_2_mean_trait_f1": run_metrics[2]["mean_trait_f1"],
        }
        _write_json(output_dir / "gemini_repeatability.json", repeatability)

    run_costs: dict[str, Any] = {}
    for run_number in range(1, runs + 1):
        run_events = [
            record
            for record in records
            if record.get("fingerprint") == fingerprint
            and int(record.get("run_number", 0)) == run_number
        ]
        starts = [
            record for record in run_events if record.get("event") == "request_started"
        ]
        response_events = [
            record
            for record in run_events
            if record.get("event") in ("request_succeeded", "request_failed")
        ]
        usage_records = [
            record
            for record in response_events
            if isinstance(record.get("usage"), dict)
            and record["usage"].get("input_tokens") is not None
            and record["usage"].get("output_tokens") is not None
        ]
        if not usage_records:
            run_costs[str(run_number)] = {
                "cost_available": False,
                "reason": "The API response did not include complete token usage.",
            }
            continue
        input_tokens = sum(record["usage"]["input_tokens"] or 0 for record in usage_records)
        output_tokens = sum(record["usage"]["output_tokens"] or 0 for record in usage_records)
        thought_tokens = sum(record["usage"]["thought_tokens"] or 0 for record in usage_records)
        billable_output = output_tokens + thought_tokens
        total_cost = (
            input_tokens * config.input_price_usd_per_million
            + billable_output * config.output_price_usd_per_million
        ) / 1_000_000
        latency_total = sum(
            record.get("latency_seconds", 0.0) for record in response_events
        )
        if len(usage_records) > len(starts):
            raise ValueError(
                f"Run {run_number} has response usage without a matching request start."
            )
        attempts_without_usage = len(starts) - len(usage_records)
        run_costs[str(run_number)] = {
            "essays": len(ids),
            "attempts": len(starts),
            "attempts_without_usage": attempts_without_usage,
            "cost_complete": attempts_without_usage == 0,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "thought_tokens": thought_tokens,
            "billable_output_tokens": billable_output,
            "estimated_list_price_usd": total_cost,
            "estimated_list_price_usd_per_1000_essays": total_cost * 1000 / len(ids),
            "model_call_seconds": latency_total,
            "model_call_seconds_per_1000_essays": latency_total * 1000 / len(ids),
        }

    all_runs_have_estimates = all(
        "estimated_list_price_usd" in value for value in run_costs.values()
    )
    all_runs_cost_complete = all(
        value.get("cost_complete", False) for value in run_costs.values()
    )
    _write_json(
        output_dir / "gemini_token_cost_summary.json",
        {
            "pricing_basis": (
                "Standard paid-tier list-price equivalent configured for this "
                "experiment; free-tier requests are not billed for tokens. Check "
                "current model pricing before execution. The estimate "
                "assumes uncached standard-rate input and includes reported "
                "thought tokens. Failed calls without usage are excluded, so "
                "cost may be understated."
            ),
            "input_usd_per_million_tokens": config.input_price_usd_per_million,
            "output_usd_per_million_tokens": config.output_price_usd_per_million,
            "runs": run_costs,
            "cost_complete": all_runs_have_estimates and all_runs_cost_complete,
            "total_experiment_cost_estimate_usd": (
                sum(value["estimated_list_price_usd"] for value in run_costs.values())
                if all_runs_have_estimates
                else None
            ),
        },
    )

    if split_name == "test":
        primary = run_metrics[1]
        cost = run_costs.get("1", {})
        result_row = {
            "approach": f"Prompted Gemini ({config.model}; run 1)",
            "essays_tested": len(ids),
            "accuracy_per_trait_EXT_NEU_AGR_CON_OPN": [
                primary["per_trait"][label]["accuracy"] for label in LABEL_COLUMNS
            ],
            "f1_per_trait_EXT_NEU_AGR_CON_OPN": [
                primary["per_trait"][label]["f1"] for label in LABEL_COLUMNS
            ],
            "mean_trait_f1": primary["mean_trait_f1"],
            "mean_trait_macro_f1": primary["mean_trait_macro_f1"],
            "mean_trait_balanced_accuracy": primary[
                "mean_trait_balanced_accuracy"
            ],
            "exact_match_accuracy": primary["exact_match_accuracy"],
            "hamming_loss": primary["hamming_loss"],
            "cost_per_1000_essays": (
                f"${cost['estimated_list_price_usd_per_1000_essays']:.6f} "
                + (
                    "observed paid-list-price equivalent"
                    if cost.get("cost_complete", False)
                    else (
                        "partial observed paid-list-price equivalent; "
                        f"{cost.get('attempts_without_usage', 0)} attempt(s) "
                        "lacked token usage"
                    )
                )
                if cost.get("cost_available") is not False and "estimated_list_price_usd_per_1000_essays" in cost
                else "Unavailable: token usage missing"
            ),
            "inference_seconds_per_1000_essays": cost.get(
                "model_call_seconds_per_1000_essays"
            ),
            "model": config.model,
            "prompt_hash": next(
                record["prompt_hash"]
                for record in records
                if record.get("event") == "request_succeeded"
                and record.get("fingerprint") == fingerprint
            ),
        }
        _write_json(output_dir / "gemini_results_table_row.json", result_row)

    LOGGER.info(
        "Evaluation complete for %d essays across %d run(s). Outputs: %s",
        len(ids),
        runs,
        output_dir,
    )
    return True


def run_evaluation(
    *,
    split_name: str,
    sample_size: int | None,
    runs: int,
    seed: int,
    experiment_name: str | None,
    data_dir: Path,
    semantics_path: Path,
    prompt_file: Path = DEFAULT_PROMPT_FILE,
    output_root: Path,
    config: GeminiConfig,
    retry_unknown: bool,
    ids_file: Path | None = None,
    show_predictions: bool = False,
) -> None:
    if runs < 1:
        raise ValueError("runs must be at least one.")
    frame = load_split(data_dir / f"{split_name}.csv", split_name=split_name)
    selected = choose_subset(
        frame,
        sample_size=sample_size,
        seed=seed,
        ids_file=ids_file,
    )
    semantics = load_label_semantics(semantics_path)
    prompt_template = load_prompt_template(prompt_file)
    system_instruction = build_system_instruction(semantics, prompt_template)
    prompt_hash = make_prompt_hash(
        model=config.model,
        system_instruction=system_instruction,
        user_input_template=prompt_template["user_input_template"],
        prompt_version=prompt_template["version"],
        config=config,
    )
    selected_ids = selected[ID_COLUMN].astype(str).tolist()
    data_hash = _sha256_file(data_dir / f"{split_name}.csv")
    fingerprint = _build_experiment_fingerprint(
        prompt_hash=prompt_hash,
        split_name=split_name,
        selected_ids=selected_ids,
        runs=runs,
        config=config,
        data_hash=data_hash,
    )
    default_name = (
        f"{config.model.replace('.', '-')}-{split_name}"
        f"{len(selected)}-seed{seed}-runs{runs}"
    )
    output_dir = output_root / (experiment_name or default_name)
    journal_path = output_dir / "requests.jsonl"
    manifest_path = output_dir / "manifest.json"
    manifest = {
        "experiment_fingerprint": fingerprint,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "split": split_name,
        "essays_selected": len(selected),
        "selected_ids_sha256": hashlib.sha256(
            "\n".join(selected_ids).encode("utf-8")
        ).hexdigest(),
        "seed": seed,
        "runs": runs,
        "model": config.model,
        "prompt_version": prompt_template["version"],
        "prompt_file_sha256": _sha256_file(prompt_file),
        "prompt_hash": prompt_hash,
        "generation_config": config.generation_config,
        "input_context_limit_tokens": GEMINI_INPUT_CONTEXT_LIMIT,
        "input_context_safety_budget_tokens": config.max_input_tokens_per_request,
        "quota_budgets": {
            "requests_per_minute": config.requests_per_minute,
            "estimated_input_tokens_per_minute": config.input_tokens_per_minute,
            "requests_per_pacific_day": config.requests_per_pacific_day,
        },
        "bootstrap_samples": config.bootstrap_samples,
        "request_timeout_seconds": config.request_timeout_seconds,
        "max_attempts_per_pair": config.max_attempts_per_pair,
        "quota_note": (
            "These are local safety budgets, not a readout of the active Google "
            "project quotas. Verify active limits in AI Studio."
        ),
        "label_semantics_source": semantics["source_or_documentation"],
        "essay_text_sent_to_api": True,
        "api_method": "models.generate_content",
        "provider_data_processing": (
            "Subject to Google's current Gemini API terms and selected tier; "
            "GenerateContent does not use the Interactions API store flag."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as file:
            existing_manifest = json.load(file)
        if existing_manifest.get("experiment_fingerprint") != fingerprint:
            raise ValueError(
                f"Experiment directory {output_dir} has a different prompt, data "
                "split, model, or configuration. Use a new --experiment-name."
            )
        manifest["created_utc"] = existing_manifest.get(
            "created_utc", manifest["created_utc"]
        )
    else:
        _write_json(manifest_path, manifest)
    _write_json(
        output_dir / "prompt_contract.json",
        {
            "model": config.model,
            "prompt_version": prompt_template["version"],
            "prompt_file_sha256": _sha256_file(prompt_file),
            "system_instruction": system_instruction,
            "user_input_template": prompt_template["user_input_template"],
            "api_method": "models.generate_content",
            "response_mime_type": "application/json",
            "response_json_schema": RESPONSE_SCHEMA,
            "generation_config": config.generation_config,
            "prompt_hash": prompt_hash,
            "input_context_limit_tokens": GEMINI_INPUT_CONTEXT_LIMIT,
            "input_context_safety_budget_tokens": config.max_input_tokens_per_request,
        },
    )
    ids_path = output_dir / "selected_ids.csv"
    if ids_path.exists():
        existing_ids = pd.read_csv(ids_path, dtype=str)[ID_COLUMN].tolist()
        if existing_ids != selected_ids:
            raise ValueError("Saved selected IDs differ from the requested subset.")
    else:
        pd.DataFrame({ID_COLUMN: selected_ids}).to_csv(
            ids_path, index=False, encoding="utf-8"
        )

    successful_pairs, unknown = _load_experiment_records(
        journal_path, fingerprint=fingerprint
    )
    if unknown and not retry_unknown:
        unresolved = [
            (record["essay_id"], record["run_number"]) for record in unknown
        ]
        raise UnresolvedRequestError(
            "The prior process stopped after starting these requests, so they may "
            f"have reached Google: {unresolved[:5]}. Inspect requests.jsonl; rerun "
            "with --retry-unknown only if you accept possible duplicate quota/cost."
        )
    for record in unknown:
        LOGGER.warning(
            "Retrying unresolved request %s/run %s; it may already have reached "
            "the provider.",
            record["essay_id"],
            record["run_number"],
        )
        _append_jsonl(
            journal_path,
            {
                "event": "request_failed",
                "attempt_id": record["attempt_id"],
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "essay_id": record["essay_id"],
                "run_number": record["run_number"],
                "fingerprint": fingerprint,
                "failure_kind": "abandoned_unknown_after_explicit_retry",
            },
        )

    client = _make_client(config)
    try:
        sdk_version = version("google-genai")
    except PackageNotFoundError:
        sdk_version = "unknown"
    _write_json(
        manifest_path,
        {**manifest, "google_genai_version": sdk_version},
    )
    quota_journal_path = output_root / ".project_quota.jsonl"
    limiter = QuotaLimiter(config=config, journal_path=quota_journal_path)
    pairs_to_run = [
        (essay_id, run_number)
        for run_number in range(1, runs + 1)
        for essay_id in selected_ids
        if (essay_id, run_number) not in successful_pairs
    ]
    LOGGER.info(
        "Starting %s evaluation: %d essays, %d run(s), %d unfinished requests. "
        "Model=%s; prompt_hash=%s; output=%s",
        split_name,
        len(selected),
        runs,
        len(pairs_to_run),
        config.model,
        prompt_hash[:12],
        output_dir,
    )
    if pairs_to_run:
        frame_by_id = selected.set_index(ID_COLUMN, drop=False)
        for essay_id, run_number in pairs_to_run:
            try:
                _request_one(
                    client=client,
                    essay_id=essay_id,
                    essay_text=str(frame_by_id.loc[essay_id, TEXT_COLUMN]),
                    run_number=run_number,
                    config=config,
                    system_instruction=system_instruction,
                    user_input_template=prompt_template["user_input_template"],
                    prompt_hash=prompt_hash,
                    fingerprint=fingerprint,
                    journal_path=journal_path,
                    quota_journal_path=quota_journal_path,
                    limiter=limiter,
                    show_prediction=show_predictions,
                )
            except QuotaBudgetReached:
                LOGGER.exception("Stopping at configured/provider quota boundary.")
                break

    _complete_evaluation(
        frame=selected,
        runs=runs,
        fingerprint=fingerprint,
        journal_path=journal_path,
        output_dir=output_dir,
        config=config,
        split_name=split_name,
    )


def _parse_sample_size(value: str) -> int | None:
    if value.strip().lower() in ("all", "full"):
        return None
    try:
        size = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use a positive integer or 'all'.") from error
    if size < 1:
        raise argparse.ArgumentTypeError("sample size must be at least one.")
    return size


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run resumable, quota-aware Gemini essay classification."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_parser = subparsers.add_parser(
        "plan", help="Show request counts and configured budgets without API calls."
    )
    run_parser = subparsers.add_parser(
        "run", help="Classify essays, resume missing pairs, and evaluate when complete."
    )
    for command_parser in (plan_parser, run_parser):
        command_parser.add_argument("--split", choices=("test", "validation"), default="test")
        command_parser.add_argument(
            "--sample-size",
            type=_parse_sample_size,
            default=100,
            help="Deterministic subset size (default 100), or 'all'.",
        )
        command_parser.add_argument("--runs", type=int, default=2)
        command_parser.add_argument("--seed", type=int, default=42)
        command_parser.add_argument("--model", default=DEFAULT_MODEL)
        command_parser.add_argument(
            "--ids-file",
            type=Path,
            help="Use this saved essay-ID CSV instead of selecting a new subset.",
        )
        command_parser.add_argument(
            "--semantics-config",
            type=Path,
            default=PROJECT_ROOT / "config" / "gemini_label_semantics.json",
        )
        command_parser.add_argument(
            "--prompt-file",
            type=Path,
            default=DEFAULT_PROMPT_FILE,
            help="Versioned JSON prompt template to use for this experiment.",
        )
        command_parser.add_argument(
            "--data-dir", type=Path, default=PROJECT_ROOT / "data"
        )
        command_parser.add_argument(
            "--output-root", type=Path, default=PROJECT_ROOT / "results" / "gemini"
        )
        command_parser.add_argument("--experiment-name")
        command_parser.add_argument("--requests-per-minute", type=int, default=12)
        command_parser.add_argument("--input-tokens-per-minute", type=int, default=200_000)
        command_parser.add_argument(
            "--max-input-tokens-per-request",
            type=int,
            default=DEFAULT_INPUT_CONTEXT_BUDGET,
            help=(
                "Local estimated-token ceiling per essay; defaults below the model "
                "context limit. Oversized essays are rejected, never truncated."
            ),
        )
        command_parser.add_argument("--requests-per-pacific-day", type=int, default=450)
        command_parser.add_argument("--max-attempts-per-pair", type=int, default=3)
        command_parser.add_argument("--bootstrap-samples", type=int, default=1000)
        command_parser.add_argument("--request-timeout-seconds", type=float, default=120.0)
        command_parser.add_argument("--max-output-tokens", type=int, default=256)
        command_parser.add_argument(
            "--input-price-usd-per-million",
            type=float,
        )
        command_parser.add_argument(
            "--output-price-usd-per-million",
            type=float,
        )
    run_parser.add_argument(
        "--retry-unknown",
        action="store_true",
        help="Retry requests left unresolved by a prior interruption; may duplicate calls.",
    )
    run_parser.add_argument(
        "--show-predictions",
        action="store_true",
        help="Print validated label predictions without essay text.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least one.")
    if min(
        args.requests_per_minute,
        args.input_tokens_per_minute,
        args.requests_per_pacific_day,
        args.max_input_tokens_per_request,
        args.max_attempts_per_pair,
    ) < 1:
        parser.error("Quota limits and max attempts must be positive.")
    if args.max_input_tokens_per_request > GEMINI_INPUT_CONTEXT_LIMIT:
        parser.error(
            f"--max-input-tokens-per-request cannot exceed "
            f"{GEMINI_INPUT_CONTEXT_LIMIT:,}."
        )
    if args.request_timeout_seconds <= 0:
        parser.error("--request-timeout-seconds must be positive.")
    if args.max_output_tokens < 1:
        parser.error("--max-output-tokens must be positive.")
    if any(
        value is not None and value < 0
        for value in (
            args.input_price_usd_per_million,
            args.output_price_usd_per_million,
        )
    ):
        parser.error("Token prices cannot be negative.")
    if not args.model.strip():
        parser.error("--model cannot be empty.")
    model_prices = MODEL_PRICES_USD_PER_MILLION.get(args.model)
    if model_prices is None and (
        args.input_price_usd_per_million is None
        or args.output_price_usd_per_million is None
    ):
        parser.error(
            "This model has no built-in price entry; provide both token-price "
            "arguments explicitly."
        )
    input_price = (
        args.input_price_usd_per_million
        if args.input_price_usd_per_million is not None
        else model_prices[0]
    )
    output_price = (
        args.output_price_usd_per_million
        if args.output_price_usd_per_million is not None
        else model_prices[1]
    )
    if args.bootstrap_samples < 0 or args.bootstrap_samples == 1:
        parser.error("--bootstrap-samples must be 0 or at least 2.")
    config = GeminiConfig(
        model=args.model,
        seed=args.seed,
        requests_per_minute=args.requests_per_minute,
        input_tokens_per_minute=args.input_tokens_per_minute,
        requests_per_pacific_day=args.requests_per_pacific_day,
        max_input_tokens_per_request=args.max_input_tokens_per_request,
        max_attempts_per_pair=args.max_attempts_per_pair,
        request_timeout_seconds=args.request_timeout_seconds,
        max_output_tokens=args.max_output_tokens,
        bootstrap_samples=args.bootstrap_samples,
        input_price_usd_per_million=input_price,
        output_price_usd_per_million=output_price,
    )
    load_prompt_template(args.prompt_file)
    frame = load_split(
        args.data_dir / f"{args.split}.csv",
        split_name=args.split,
    )
    selected = choose_subset(
        frame,
        sample_size=args.sample_size,
        seed=args.seed,
        ids_file=args.ids_file,
    )
    request_count = len(selected) * args.runs
    LOGGER.info(
        "Plan: %d essays x %d run(s) = %d generation requests; "
        "approximate request-only duration at configured RPM: %.1f minutes.",
        len(selected),
        args.runs,
        request_count,
        request_count / config.requests_per_minute,
    )
    LOGGER.info(
        "Local budgets: %d RPM, %d estimated input TPM, %d requests per Pacific "
        "day. Verify active quotas in AI Studio; these are not auto-detected.",
        config.requests_per_minute,
        config.input_tokens_per_minute,
        config.requests_per_pacific_day,
    )
    if args.command == "plan":
        default_name = (
            f"{config.model.replace('.', '-')}-{args.split}"
            f"{len(selected)}-seed{args.seed}-runs{args.runs}"
        )
        output_dir = args.output_root / (args.experiment_name or default_name)
        output_dir.mkdir(parents=True, exist_ok=True)
        ids_path = output_dir / "selected_ids.csv"
        selected_ids = selected[ID_COLUMN].astype(str).tolist()
        if ids_path.exists():
            saved_ids = pd.read_csv(ids_path, dtype=str)[ID_COLUMN].tolist()
            if saved_ids != selected_ids:
                raise ValueError(
                    f"Saved essay IDs differ from this plan: {ids_path}"
                )
        else:
            pd.DataFrame({ID_COLUMN: selected_ids}).to_csv(
                ids_path, index=False, encoding="utf-8"
            )
        LOGGER.info("Saved reusable essay IDs: %s", ids_path)
        try:
            load_label_semantics(args.semantics_config)
        except (FileNotFoundError, ValueError) as error:
            LOGGER.warning("API run is blocked until label semantics are verified: %s", error)
        return 0
    run_evaluation(
        split_name=args.split,
        sample_size=args.sample_size,
        runs=args.runs,
        seed=args.seed,
        experiment_name=args.experiment_name,
        data_dir=args.data_dir,
        semantics_path=args.semantics_config,
        prompt_file=args.prompt_file,
        output_root=args.output_root,
        config=config,
        retry_unknown=args.retry_unknown,
        ids_file=args.ids_file,
        show_predictions=args.show_predictions,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
