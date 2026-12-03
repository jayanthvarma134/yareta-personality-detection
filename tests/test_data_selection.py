import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.evaluation import select_rows_by_ids


class SelectRowsByIdsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = pd.DataFrame(
            {
                "#AUTHID": ["essay-a", "essay-b", "essay-c"],
                "TEXT": ["A", "B", "C"],
            }
        )

    def test_selects_exact_ids_in_saved_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ids_file = Path(directory) / "selected_ids.csv"
            pd.DataFrame({"#AUTHID": ["essay-c", "essay-a"]}).to_csv(
                ids_file, index=False
            )

            selected = select_rows_by_ids(self.frame, ids_file)

        self.assertEqual(selected["#AUTHID"].tolist(), ["essay-c", "essay-a"])
        self.assertEqual(selected["TEXT"].tolist(), ["C", "A"])

    def test_rejects_missing_or_duplicate_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ids_file = Path(directory) / "selected_ids.csv"
            pd.DataFrame({"#AUTHID": ["essay-missing"]}).to_csv(
                ids_file, index=False
            )
            with self.assertRaisesRegex(ValueError, "missing from the split"):
                select_rows_by_ids(self.frame, ids_file)

            pd.DataFrame({"#AUTHID": ["essay-a", "essay-a"]}).to_csv(
                ids_file, index=False
            )
            with self.assertRaisesRegex(ValueError, "duplicate essay IDs"):
                select_rows_by_ids(self.frame, ids_file)


if __name__ == "__main__":
    unittest.main()
