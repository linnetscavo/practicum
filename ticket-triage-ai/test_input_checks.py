"""Проверки шага 2 на искусственных заявках."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from operator_cli import connect, recommend
from triage import synthetic, texts, validate, validate_pair


class InputChecks(unittest.TestCase):
    def test_ids_and_cross_split_defects(self):
        frame = synthetic()
        frame.id = range(len(frame))
        train, val = frame.iloc[:192].copy(), frame.iloc[192:].copy()
        val.id = val.id.astype(str)
        clean_train, clean_val = validate_pair(train, val)
        self.assertTrue(all(isinstance(key, str) for key in clean_train.index))
        self.assertFalse(set(clean_train.index) & set(clean_val.index))
        self.assertEqual(train.iloc[0].id, 0)
        invalid = []
        invalid.append(train.iloc[:0])
        invalid.append(train.drop(columns="subject"))
        broken = train.copy()
        broken.loc[0, "id"] = None
        invalid.append(broken)
        broken = train.copy()
        broken["id"] = broken.id.astype(object)
        broken.loc[0, "id"] = "1"
        invalid.append(broken)
        broken = train.copy()
        broken.loc[0, ["subject", "text"]] = [None, " \t"]
        invalid.append(broken)
        for broken in invalid:
            with self.subTest(), self.assertRaises(ValueError):
                validate_pair(broken, val)
        overlap = val.copy()
        overlap.loc[192, "id"] = "0"
        with self.assertRaisesRegex(ValueError, "ID"):
            validate_pair(train, overlap)
        same_text = val.copy()
        same_text.loc[192, "subject"] = train.iloc[0].subject.upper()
        same_text.loc[192, "text"] = "  " + train.iloc[0].text.upper().replace(" ", "   ") + " "
        with self.assertRaisesRegex(ValueError, "Совпавшие тексты"):
            validate_pair(train, same_text)

    def test_training_and_operator_use_same_text_join(self):
        class Recorder:
            classes_ = np.array(["A", "B"])

            def predict_proba(self, values):
                self.seen = values
                return np.array([[0.6, 0.4]])

        frame = synthetic()
        frame.loc[0, "subject"] = None
        frame.loc[0, "text"] = "  Учебный вход  "
        frame.loc[1, "subject"] = " Учебная тема "
        frame.loc[1, "text"] = None
        normalized = validate(frame)
        with tempfile.TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "decisions.sqlite")
            try:
                for i in [0, 1]:
                    models = {name: Recorder() for name in ["department", "priority"]}
                    bundle = {"models": models, "info": {"mode": "SYNTHETIC"}}
                    recommend(db, bundle, "synthetic", frame.loc[i, "subject"], frame.loc[i, "text"])
                    expected = normalized.loc[frame.loc[i, "id"], "x"]
                    self.assertEqual(texts(frame.iloc[[i]]).iloc[0], expected)
                    for model in models.values():
                        self.assertEqual(model.seen, [expected])
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
