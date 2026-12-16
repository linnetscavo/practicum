"""Независимая арифметическая самопроверка по восьми учебным строкам слайда."""
import tempfile
import unittest
from pathlib import Path

from quality13 import exercise
from quality13 import evaluate


class QualityArithmetic(unittest.TestCase):
    def test_evaluation_cache_and_input_fingerprints(self):
        from create_synthetic_csv import generate
        from split_handoff import export_parts
        from train_validation import train_validation

        manifest = Path(__file__).parent / "data/synthetic/split_manifest.json"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.csv"
            generate().to_csv(source, index=False)
            export_parts(source, manifest, root / "parts")
            train_validation(root / "parts/train.csv", root / "parts/validation.csv", manifest, root / "models")
            first = evaluate(root / "parts", root / "models", manifest, root / "qa")
            saved = (root / "qa/predictions_test.csv").read_bytes()
            self.assertIsNone(first["acceptance"])
            self.assertEqual(evaluate(root / "parts", root / "models", manifest, root / "qa"), first)
            self.assertEqual((root / "qa/predictions_test.csv").read_bytes(), saved)
            with (root / "qa/predictions_test.csv").open("a") as file:
                file.write("tampered")
            with self.assertRaisesRegex(ValueError, "Изменён сохранённый результат"):
                evaluate(root / "parts", root / "models", manifest, root / "qa")

    def test_slide_expected_metrics_and_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = exercise(Path(tmp) / "exercise")
            priority = next(row for row in result["metrics"] if row["target"] == "priority")
            self.assertAlmostEqual(priority["macro"], 0.8125)
            self.assertAlmostEqual(priority["weighted"], 0.75)
            self.assertEqual((result["tp"], result["fn"], result["fp"]), (3, 1, 1))
            self.assertEqual(result["recall"], 0.75)
            self.assertEqual(result["groups"], dict(missed=1, alarms=1, wrong_team=1))
