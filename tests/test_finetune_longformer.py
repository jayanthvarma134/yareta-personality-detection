import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.finetune_longformer import (
    TrainingConfig,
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


if __name__ == "__main__":
    unittest.main()
