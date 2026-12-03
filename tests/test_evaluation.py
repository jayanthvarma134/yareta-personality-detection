import unittest

import numpy as np
import pandas as pd

from src.evaluation import (
    LABEL_COLUMNS,
    encode_labels,
    evaluate_multilabel,
    threshold_probabilities,
)


class EncodeLabelsTests(unittest.TestCase):
    def test_encodes_y_n_and_reorders_named_columns(self) -> None:
        frame = pd.DataFrame(
            {
                "cOPN": ["n", "y"],
                "cCON": ["y", "n"],
                "cAGR": ["n", "y"],
                "cNEU": ["y", "n"],
                "cEXT": ["n", "y"],
            }
        )

        encoded = encode_labels(frame)

        expected = np.array(
            [
                [0, 1, 0, 1, 0],
                [1, 0, 1, 0, 1],
            ],
            dtype=np.int8,
        )
        np.testing.assert_array_equal(encoded, expected)

    def test_rejects_missing_or_invalid_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing"):
            encode_labels([[0, 1, 0, 1, np.nan]])
        with self.assertRaisesRegex(ValueError, "binary"):
            encode_labels([[0, 1, 0, 1, 0.5]])

    def test_rejects_wrong_label_columns(self) -> None:
        frame = pd.DataFrame([[0, 1, 0, 1, 0]], columns=LABEL_COLUMNS[:-1] + ("other",))

        with self.assertRaisesRegex(ValueError, "columns must be exactly"):
            encode_labels(frame)


class ThresholdTests(unittest.TestCase):
    def test_applies_scalar_and_per_trait_thresholds(self) -> None:
        probabilities = np.array([[0.5, 0.49, 0.8, 0.2, 0.6]])

        scalar_result = threshold_probabilities(probabilities)
        trait_result = threshold_probabilities(
            probabilities, thresholds=[0.6, 0.4, 0.9, 0.2, 0.5]
        )

        np.testing.assert_array_equal(scalar_result, [[1, 0, 1, 0, 1]])
        np.testing.assert_array_equal(trait_result, [[0, 1, 0, 1, 1]])

    def test_rejects_invalid_probabilities_and_thresholds(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            threshold_probabilities([[0.5, 0.5, 0.5, 0.5, 1.1]])
        with self.assertRaisesRegex(ValueError, "length"):
            threshold_probabilities(np.full((1, 5), 0.5), thresholds=[0.5, 0.5])


class EvaluateMultilabelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.y_true = np.array(
            [
                [1, 0, 1, 0, 1],
                [0, 1, 1, 0, 0],
                [1, 1, 0, 1, 0],
                [0, 0, 0, 1, 1],
            ]
        )
        self.y_pred = np.array(
            [
                [1, 0, 0, 0, 1],
                [0, 1, 1, 1, 0],
                [1, 0, 0, 1, 0],
                [0, 0, 0, 0, 1],
            ]
        )

    def test_returns_hand_computable_metrics(self) -> None:
        result = evaluate_multilabel(
            self.y_true,
            self.y_pred,
            true_ids=["a", "b", "c", "d"],
            pred_ids=["a", "b", "c", "d"],
        )

        self.assertEqual(result["label_order"], list(LABEL_COLUMNS))
        self.assertEqual(result["n_essays"], 4)
        self.assertEqual(
            [result["per_trait"][label]["accuracy"] for label in LABEL_COLUMNS],
            [1.0, 0.75, 0.75, 0.5, 1.0],
        )
        self.assertAlmostEqual(result["per_trait"]["cNEU"]["precision"], 1.0)
        self.assertAlmostEqual(result["per_trait"]["cNEU"]["recall"], 0.5)
        self.assertAlmostEqual(result["per_trait"]["cNEU"]["f1"], 2 / 3)
        self.assertAlmostEqual(result["per_trait"]["cNEU"]["negative_f1"], 0.8)
        self.assertAlmostEqual(result["per_trait"]["cNEU"]["specificity"], 1.0)
        self.assertAlmostEqual(result["per_trait"]["cNEU"]["balanced_accuracy"], 0.75)
        self.assertAlmostEqual(result["per_trait"]["cNEU"]["macro_f1"], 11 / 15)
        self.assertAlmostEqual(result["mean_trait_f1"], 23 / 30)
        self.assertGreaterEqual(result["mean_trait_macro_f1"], 0)
        self.assertGreaterEqual(result["mean_trait_balanced_accuracy"], 0)
        self.assertEqual(result["exact_match_accuracy"], 0.0)
        self.assertAlmostEqual(result["hamming_loss"], 0.2)

    def test_rejects_shape_mismatch_and_unaligned_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "same shape"):
            evaluate_multilabel(
                self.y_true,
                self.y_pred[:3],
                true_ids=["a", "b", "c", "d"],
                pred_ids=["a", "b", "c", "d"],
            )
        with self.assertRaisesRegex(ValueError, "ID order"):
            evaluate_multilabel(
                self.y_true,
                self.y_pred,
                true_ids=["a", "b", "c", "d"],
                pred_ids=["b", "a", "c", "d"],
            )
        with self.assertRaisesRegex(ValueError, "unique"):
            evaluate_multilabel(
                self.y_true,
                self.y_pred,
                true_ids=["a", "a", "c", "d"],
                pred_ids=["a", "a", "c", "d"],
            )

    def test_requires_id_sequences(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_multilabel(self.y_true, self.y_pred)

    def test_rejects_missing_and_mismatched_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing or empty"):
            evaluate_multilabel(
                self.y_true,
                self.y_pred,
                true_ids=["a", "", "c", "d"],
                pred_ids=["a", "", "c", "d"],
            )
        with self.assertRaisesRegex(ValueError, "ID counts"):
            evaluate_multilabel(
                self.y_true,
                self.y_pred,
                true_ids=["a", "b", "c"],
                pred_ids=["a", "b", "c", "d"],
            )

    def test_bootstrap_intervals_are_reproducible(self) -> None:
        first = evaluate_multilabel(
            self.y_true,
            self.y_pred,
            true_ids=["a", "b", "c", "d"],
            pred_ids=["a", "b", "c", "d"],
            n_bootstrap=100,
            random_state=7,
        )
        second = evaluate_multilabel(
            self.y_true,
            self.y_pred,
            true_ids=["a", "b", "c", "d"],
            pred_ids=["a", "b", "c", "d"],
            n_bootstrap=100,
            random_state=7,
        )

        self.assertEqual(first["confidence_intervals"], second["confidence_intervals"])
        self.assertEqual(first["confidence_intervals"]["n_resamples"], 100)

    def test_rejects_invalid_bootstrap_settings(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 2"):
            evaluate_multilabel(
                self.y_true,
                self.y_pred,
                true_ids=["a", "b", "c", "d"],
                pred_ids=["a", "b", "c", "d"],
                n_bootstrap=1,
            )
        with self.assertRaisesRegex(ValueError, "strictly between"):
            evaluate_multilabel(
                self.y_true,
                self.y_pred,
                true_ids=["a", "b", "c", "d"],
                pred_ids=["a", "b", "c", "d"],
                n_bootstrap=10,
                confidence_level=1.0,
            )


if __name__ == "__main__":
    unittest.main()
