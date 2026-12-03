import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.finetune_longformer import (
    TrainingConfig,
    _encode_texts,
    _select_calibrated_thresholds,
    _token_length_profile,
    _validate_config,
    ensure_disjoint_splits,
    load_labeled_split,
)


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "#AUTHID": ["essay-1", "essay-2"],
            "TEXT": ["First essay text.", "Second essay text."],
            "cEXT": ["y", "n"],
            "cNEU": ["n", "y"],
            "cAGR": ["y", "n"],
            "cCON": ["n", "y"],
            "cOPN": ["y", "n"],
        }
    )


class LongformerInputTests(unittest.TestCase):
    def test_loads_valid_labeled_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            _sample_frame().to_csv(path, index=False, encoding="cp1252")

            frame = load_labeled_split(path, split_name="training")

        self.assertEqual(len(frame), 2)
        self.assertEqual(frame["#AUTHID"].tolist(), ["essay-1", "essay-2"])

    def test_rejects_empty_essay_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            frame = _sample_frame()
            frame.loc[0, "TEXT"] = "  "
            frame.to_csv(path, index=False, encoding="cp1252")

            with self.assertRaisesRegex(ValueError, "empty essay text"):
                load_labeled_split(path, split_name="training")

    def test_rejects_split_id_overlap(self) -> None:
        first = _sample_frame()
        second = _sample_frame().copy()
        second["#AUTHID"] = ["essay-3", "essay-4"]

        with self.assertRaisesRegex(ValueError, "overlap in essay text"):
            ensure_disjoint_splits(first, second)

    def test_validates_longformer_padding_configuration(self) -> None:
        _validate_config(TrainingConfig(max_length=2048))

        with self.assertRaisesRegex(ValueError, "pad_to_multiple_of must be positive"):
            _validate_config(TrainingConfig(pad_to_multiple_of=0))
        with self.assertRaisesRegex(ValueError, "divisible by pad_to_multiple_of"):
            _validate_config(TrainingConfig(max_length=3000))
        with self.assertRaisesRegex(ValueError, "chunk_stride"):
            _validate_config(TrainingConfig(chunk_stride=4094))

    def test_long_essay_windows_are_kept_under_their_source_essay(self) -> None:
        class FakeTokenizer:
            def __call__(self, texts, **kwargs):
                self.kwargs = kwargs
                return {
                    "input_ids": [[1, 2], [3, 4], [5]],
                    "attention_mask": [[1, 1], [1, 1], [1]],
                    "overflow_to_sample_mapping": [0, 0, 1],
                }

        tokenizer = FakeTokenizer()
        encodings = _encode_texts(
            ["essay with two windows", "short essay"],
            tokenizer,
            max_length=512,
            chunk_stride=64,
        )

        self.assertEqual(len(encodings["input_ids"]), 2)
        self.assertEqual(len(encodings["input_ids"][0]), 2)
        self.assertEqual(len(encodings["input_ids"][1]), 1)
        self.assertTrue(tokenizer.kwargs["return_overflowing_tokens"])
        self.assertEqual(tokenizer.kwargs["stride"], 64)

    def test_token_profile_reports_windows_instead_of_truncation(self) -> None:
        class FakeTokenizer:
            def __call__(self, texts, **kwargs):
                return {"input_ids": [[0] * 100, [0] * 600]}

        profile = _token_length_profile(
            ["short", "long"],
            FakeTokenizer(),
            max_length=512,
            chunk_stride=64,
            batch_size=2,
        )

        self.assertEqual(profile["windowed_essays"], 1)
        self.assertEqual(profile["truncated_essays"], 0)
        self.assertEqual(profile["total_chunks"], 3)
        self.assertEqual(profile["max_chunks_per_essay"], 2)

    def test_thresholds_are_selected_on_two_class_macro_f1(self) -> None:
        labels = [[0], [0], [1], [1]]
        probabilities = [[0.1], [0.2], [0.8], [0.9]]

        thresholds, macro_f1 = _select_calibrated_thresholds(
            labels,
            probabilities,
        )

        self.assertEqual(thresholds, [0.5])
        self.assertEqual(macro_f1, [1.0])

    def test_threshold_calibration_rejects_misaligned_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "aligned 2D arrays"):
            _select_calibrated_thresholds(
                [[0], [1]],
                [[0.2, 0.7], [0.8, 0.1]],
            )


if __name__ == "__main__":
    unittest.main()
