import json
import tempfile
import unittest
from pathlib import Path

from task1b.pipeline import run_task1b


class PipelineTests(unittest.TestCase):
    def test_fractional_labels_and_change_score(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            usages = root / "usages.jsonl"
            predictions = root / "predictions.jsonl"
            output = root / "output"

            usage_rows = [
                {"word": "mouse", "sentence_id": "a", "period_label": "1900-1909"},
                {"word": "mouse", "sentence_id": "b", "period_label": "1900-1909"},
                {"word": "mouse", "sentence_id": "c", "period_label": "2000-2009"},
                {"word": "mouse", "sentence_id": "d", "period_label": "2000-2009"},
            ]
            prediction_rows = [
                {"word": "mouse", "sentence_id": "a", "label": [0]},
                {"word": "mouse", "sentence_id": "b", "label": [0, 1]},
                {"word": "mouse", "sentence_id": "c", "label": [1]},
                {"word": "mouse", "sentence_id": "d", "label": [1]},
            ]
            usages.write_text(
                "".join(json.dumps(row) + "\n" for row in usage_rows),
                encoding="utf-8",
            )
            predictions.write_text(
                "".join(json.dumps(row) + "\n" for row in prediction_rows),
                encoding="utf-8",
            )

            summary = run_task1b(
                usages,
                predictions,
                output,
                gold_path=predictions,
                minimum_usages=1,
            )

            self.assertEqual(summary["period_pairs_total"], 1)
            self.assertEqual(summary["period_pairs_included"], 1)
            self.assertIsNone(
                summary["spearman_correlation"],
                "A single period pair cannot produce a correlation.",
            )
            self.assertEqual(summary["diagnostic_spearman_score"], 0.0)
            self.assertEqual(summary["predicted_clusters"], 2)
            self.assertTrue((output / "development_pair_audit.csv").is_file())
            distribution_text = (output / "sense_distributions.csv").read_text()
            self.assertIn("0,1.5,0.75", distribution_text)
            self.assertIn("1,0.5,0.25", distribution_text)

    def test_missing_prediction_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            usages = root / "usages.jsonl"
            predictions = root / "predictions.jsonl"
            usages.write_text(
                json.dumps(
                    {"word": "x", "sentence_id": "1", "period_label": "1900"}
                )
                + "\n",
                encoding="utf-8",
            )
            predictions.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No labels found"):
                run_task1b(usages, predictions, root / "output")


if __name__ == "__main__":
    unittest.main()

