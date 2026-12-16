"""Регрессия текущего этапа на синтетике, без чтения финального test."""
import json
from pathlib import Path
import tempfile
import unittest

import joblib
from create_synthetic_csv import generate
from split_handoff import export_parts
from train_validation import train_validation
from triage import experiment, read_csv, texts


class ValidationStage(unittest.TestCase):
    def test_validation_training_runs_without_test_file(self):
        manifest = Path(__file__).parent / "data/synthetic/split_manifest.json"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.csv"
            generate().to_csv(source, index=False)
            export_parts(source, manifest, root / "parts")
            # Изолированный временный test удалён: обучение получает только два CSV.
            (root / "parts/test.csv").unlink()
            train_path = root / "parts/train.csv"
            val_path = root / "parts/validation.csv"
            train = read_csv(train_path)
            train["operator_decision"] = "operatoronlytoken"
            train.to_csv(train_path, index=False)
            val = read_csv(val_path)
            val["text"] += " validationonlytoken"
            val = val.sample(frac=1, random_state=19)
            val.to_csv(val_path, index=False)
            metrics = train_validation(train_path, val_path, manifest, root / "model")
            self.assertEqual(set(metrics.partition), {"validation"})
            self.assertFalse((root / "model/test_metrics.csv").exists())
            bundle = joblib.load(root / "model/model.joblib")
            table = read_csv(root / "model/validation_predictions.csv")
            self.assertEqual(table.id.tolist(), val.id.tolist())
            self.assertEqual(table.priority.tolist(), val.priority.tolist())
            self.assertEqual(len(table.columns), 7)
            for task in ["department", "priority"]:
                self.assertEqual(table[f"{task}_text"].tolist(),
                                 bundle["models"][task].predict(texts(val)).tolist())
            self.assertFalse(bundle["info"]["test_evaluated"])
            self.assertIsNone(bundle["info"]["acceptance"])
            for model in bundle["models"].values():
                vocabulary = model[0].vocabulary_
                self.assertFalse({"syn", "validationonlytoken", "operatoronlytoken"} & set(vocabulary))
            val = val.iloc[1:]
            val.to_csv(val_path, index=False)
            with self.assertRaises(ValueError):
                train_validation(train_path, val_path, manifest, root / "invalid")
            self.assertFalse((root / "invalid").exists())

    def test_final_test_requires_explicit_stage_confirmation(self):
        with self.assertRaisesRegex(ValueError, "№13"):
            experiment(generate(), "unused-output")


if __name__ == "__main__":
    unittest.main()
