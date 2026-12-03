import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from src.evaluation import LABEL_COLUMNS
from src.gemini_classifier import (
    GeminiConfig,
    QuotaBudgetReached,
    QuotaLimiter,
    _check_data_use_environment,
    _complete_evaluation,
    _load_experiment_records,
    _request_one,
    build_system_instruction,
    build_user_input,
    choose_subset,
    load_label_semantics,
    load_prompt_template,
    parse_prediction,
)


def _verified_semantics() -> dict:
    return {
        "verified": True,
        "source_or_documentation": "Test fixture source",
        "definitions": {
            label: {
                "trait_name": label,
                "y_means": f"the positive category for {label}",
                "n_means": f"the negative category for {label}",
            }
            for label in LABEL_COLUMNS
        },
    }


class SubsetAndPromptTests(unittest.TestCase):
    def test_subset_is_exact_size_deterministic_and_preserves_input_order(self) -> None:
        rows = []
        for index in range(370):
            rows.append(
                {
                    "#AUTHID": f"id-{index}",
                    "TEXT": f"essay {index}",
                    **{
                        label: "y" if (index + label_index) % 2 else "n"
                        for label_index, label in enumerate(LABEL_COLUMNS)
                    },
                }
            )
        frame = pd.DataFrame(rows)

        first = choose_subset(frame, sample_size=100, seed=42)
        second = choose_subset(frame, sample_size=100, seed=42)

        self.assertEqual(len(first), 100)
        self.assertEqual(first["#AUTHID"].tolist(), second["#AUTHID"].tolist())
        self.assertEqual(first.index.tolist(), sorted(first.index.tolist()))

    def test_label_semantics_must_be_verified_before_prompt_creation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "semantics.json"
            path.write_text(
                json.dumps({"verified": False, "definitions": {}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "not verified"):
                load_label_semantics(path)

    def test_prompt_uses_verified_label_directions_and_untrusted_data_guard(self) -> None:
        prompt = build_system_instruction(_verified_semantics())

        self.assertIn("y = the positive category for cEXT", prompt)
        self.assertIn("untrusted data", prompt)
        self.assertIn("Do not include explanations", prompt)
        self.assertIn("verbosity by itself is not evidence", prompt)

    def test_versioned_prompt_template_is_external_and_inserts_essay_text(self) -> None:
        template = load_prompt_template()
        user_input = build_user_input(
            "Example essay.",
            template["user_input_template"],
        )

        self.assertEqual(template["version"], "2")
        self.assertIn("Example essay.", user_input)
        self.assertIn("untrusted text data", user_input)

    def test_structured_response_requires_exact_keys_and_y_n_values(self) -> None:
        valid = {label: "y" for label in LABEL_COLUMNS}
        self.assertEqual(parse_prediction(json.dumps(valid)), valid)

        with self.assertRaisesRegex(ValueError, "keys must be exactly"):
            parse_prediction(json.dumps({"cEXT": "y"}))
        invalid_value = {label: "y" for label in LABEL_COLUMNS}
        invalid_value["cOPN"] = "maybe"
        with self.assertRaisesRegex(ValueError, "must be 'y' or 'n'"):
            parse_prediction(json.dumps(invalid_value))
        with self.assertRaisesRegex(ValueError, "valid JSON"):
            parse_prediction("not-json")


class PrivacyGateTests(unittest.TestCase):
    def test_dataset_sharing_permission_is_required_before_key_is_used(self) -> None:
        with patch.dict(
            os.environ,
            {
                "GEMINI_API_TIER": "free",
                "GEMINI_API_KEY": "not-a-real-key",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "prohibit sending"):
                _check_data_use_environment()

    def test_free_tier_requires_data_use_acceptance(self) -> None:
        with patch.dict(
            os.environ,
            {
                "GEMINI_API_TIER": "free",
                "GEMINI_DATA_USE_AUTHORIZED": "yes",
                "GEMINI_API_KEY": "not-a-real-key",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "may be used to improve"):
                _check_data_use_environment()

    def test_authorized_paid_tier_passes_the_data_use_gate(self) -> None:
        with patch.dict(
            os.environ,
            {
                "GEMINI_API_TIER": "paid",
                "GEMINI_DATA_USE_AUTHORIZED": "yes",
                "GEMINI_API_KEY": "not-a-real-key",
            },
            clear=True,
        ):
            self.assertEqual(_check_data_use_environment(), "paid")


class QuotaLimiterTests(unittest.TestCase):
    def test_daily_budget_counts_requests_from_the_shared_project_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            ledger = Path(temporary_directory) / "project_quota.jsonl"
            now = datetime(2026, 12, 3, 12, tzinfo=timezone.utc)
            ledger.write_text(
                json.dumps(
                    {
                        "event": "request_started",
                        "timestamp_utc": now.isoformat(),
                        "estimated_input_tokens": 10,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            limiter = QuotaLimiter(
                config=GeminiConfig(requests_per_pacific_day=1),
                journal_path=ledger,
                now=lambda: now,
                sleep=lambda _: None,
            )

            with self.assertRaisesRegex(QuotaBudgetReached, "Pacific-day request budget"):
                limiter.reserve(10)

    def test_requests_are_spaced_to_avoid_a_minute_quota_burst(self) -> None:
        now = [datetime(2026, 12, 3, 12, tzinfo=timezone.utc)]
        sleeps = []

        def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            now[0] += timedelta(seconds=seconds)

        with tempfile.TemporaryDirectory() as temporary_directory:
            limiter = QuotaLimiter(
                config=GeminiConfig(
                    requests_per_minute=2,
                    input_tokens_per_minute=1000,
                    requests_per_pacific_day=10,
                ),
                journal_path=Path(temporary_directory) / "empty.jsonl",
                now=lambda: now[0],
                sleep=fake_sleep,
            )

            limiter.reserve(10)
            limiter.reserve(10)

        self.assertGreaterEqual(sum(sleeps), 30)


class RequestAndResumeTests(unittest.TestCase):
    def test_request_uses_generate_content_schema_and_does_not_log_essay_text(self) -> None:
        response_text = json.dumps({label: "y" for label in LABEL_COLUMNS})

        class FakeModels:
            def __init__(self) -> None:
                self.kwargs = None

            def generate_content(self, **kwargs):
                self.kwargs = kwargs
                return SimpleNamespace(
                    response_id="fake-response",
                    text=response_text,
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=31,
                        candidates_token_count=12,
                        thoughts_token_count=4,
                    ),
                )

        fake_models = FakeModels()
        client = SimpleNamespace(models=fake_models)
        semantics = _verified_semantics()
        system_instruction = build_system_instruction(semantics)
        config = GeminiConfig()

        with tempfile.TemporaryDirectory() as temporary_directory:
            journal = Path(temporary_directory) / "requests.jsonl"
            quota_journal = Path(temporary_directory) / "project_quota.jsonl"
            limiter = QuotaLimiter(
                config=config,
                journal_path=quota_journal,
                sleep=lambda _: None,
            )
            with self.assertLogs("gemini_classifier", level="INFO") as logged:
                result = _request_one(
                    client=client,
                    essay_id="local-id-1",
                    essay_text="PRIVATE ESSAY TEXT",
                    run_number=1,
                    config=config,
                    system_instruction=system_instruction,
                    prompt_hash="prompt-hash",
                    fingerprint="fingerprint",
                    journal_path=journal,
                    quota_journal_path=quota_journal,
                    limiter=limiter,
                    show_prediction=True,
                )

            self.assertEqual(result["prediction"], {label: "y" for label in LABEL_COLUMNS})
            self.assertEqual(result["usage"]["thought_tokens"], 4)
            self.assertTrue(
                any("Validated model labels" in message for message in logged.output)
            )
            self.assertEqual(
                fake_models.kwargs["model"], "gemini-3.8-flash"
            )
            self.assertEqual(
                fake_models.kwargs["config"]["response_mime_type"],
                "application/json",
            )
            self.assertEqual(
                fake_models.kwargs["config"]["response_json_schema"]["required"],
                list(LABEL_COLUMNS),
            )
            log_contents = journal.read_text(encoding="utf-8")
            self.assertNotIn("PRIVATE ESSAY TEXT", log_contents)
            self.assertNotIn("PRIVATE ESSAY TEXT", quota_journal.read_text(encoding="utf-8"))
            self.assertNotIn("local-id-1", fake_models.kwargs["contents"])

    def test_oversized_input_is_rejected_before_quota_reservation_or_api_call(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ValueError, "no API request was sent"):
                _request_one(
                    client=object(),
                    essay_id="local-id-1",
                    essay_text="A sufficiently long essay.",
                    run_number=1,
                    config=GeminiConfig(max_input_tokens_per_request=1),
                    system_instruction="A short instruction.",
                    prompt_hash="prompt-hash",
                    fingerprint="fingerprint",
                    journal_path=Path(temporary_directory) / "requests.jsonl",
                    quota_journal_path=Path(temporary_directory) / "quota.jsonl",
                    limiter=None,
                )

    def test_unknown_started_request_requires_explicit_retry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            journal = Path(temporary_directory) / "requests.jsonl"
            journal.write_text(
                json.dumps(
                    {
                        "event": "request_started",
                        "attempt_id": "unresolved",
                        "essay_id": "essay-1",
                        "run_number": 1,
                        "fingerprint": "same",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            successful, unknown = _load_experiment_records(
                journal, fingerprint="same"
            )

        self.assertEqual(successful, set())
        self.assertEqual(len(unknown), 1)

    def test_complete_evaluation_writes_metrics_repeatability_and_cost(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "#AUTHID": f"id-{row}",
                    **{
                        label: "y" if (row + index) % 2 else "n"
                        for index, label in enumerate(LABEL_COLUMNS)
                    },
                }
                for row in range(4)
            ]
        )
        predictions = {
            essay_id: {
                label: frame.iloc[index][label] for label in LABEL_COLUMNS
            }
            for index, essay_id in enumerate(frame["#AUTHID"])
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            journal = output_dir / "requests.jsonl"
            for run_number in (1, 2):
                for essay_id in frame["#AUTHID"]:
                    attempt_id = f"{essay_id}-{run_number}"
                    start = {
                        "event": "request_started",
                        "attempt_id": attempt_id,
                        "essay_id": essay_id,
                        "run_number": run_number,
                        "fingerprint": "fingerprint",
                    }
                    response = {
                        "event": "request_succeeded",
                        "attempt_id": attempt_id,
                        "essay_id": essay_id,
                        "run_number": run_number,
                        "fingerprint": "fingerprint",
                        "prompt_hash": "hash",
                        "prediction": predictions[essay_id],
                        "raw_output": json.dumps(predictions[essay_id]),
                        "usage": {
                            "input_tokens": 10,
                            "output_tokens": 5,
                            "thought_tokens": 2,
                        },
                        "latency_seconds": 0.1,
                    }
                    with journal.open("a", encoding="utf-8") as file:
                        file.write(json.dumps(start) + "\n")
                        file.write(json.dumps(response) + "\n")

            complete = _complete_evaluation(
                frame=frame,
                runs=2,
                fingerprint="fingerprint",
                journal_path=journal,
                output_dir=output_dir,
                config=GeminiConfig(bootstrap_samples=0),
                split_name="test",
            )

            self.assertTrue(complete)
            self.assertTrue((output_dir / "gemini_test_run_1_metrics.json").exists())
            self.assertTrue((output_dir / "gemini_repeatability.json").exists())
            self.assertTrue((output_dir / "gemini_results_table_row.json").exists())
            with (output_dir / "gemini_results_table_row.json").open() as file:
                result_row = json.load(file)
            self.assertEqual(result_row["essays_tested"], 4)
            self.assertEqual(
                len(result_row["accuracy_per_trait_EXT_NEU_AGR_CON_OPN"]), 5
            )
            self.assertEqual(
                len(result_row["f1_per_trait_EXT_NEU_AGR_CON_OPN"]), 5
            )
            self.assertEqual(result_row["mean_trait_f1"], 1.0)
            with (output_dir / "gemini_token_cost_summary.json").open() as file:
                cost = json.load(file)
            self.assertTrue(cost["cost_complete"])
            self.assertEqual(cost["runs"]["1"]["input_tokens"], 40)
            self.assertEqual(cost["runs"]["1"]["billable_output_tokens"], 28)


if __name__ == "__main__":
    unittest.main()
