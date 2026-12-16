"""Частотный baseline проверяется на искусственных данных."""
import unittest

import pandas as pd
from triage import fit_frequency_model, texts


class FrequencyBaseline(unittest.TestCase):
    def test_mode_uses_train_and_sorted_tie_break(self):
        train = pd.DataFrame({"subject": ["a", "b", "c", "d"], "text": ["", "", "", ""],
                              "department": ["Я", "А", "Я", "А"],
                              "priority": ["низкий", "стандартный", "стандартный", "низкий"]})
        val = pd.DataFrame({"subject": ["e", "f", "g"], "text": ["", "", ""],
                            "department": ["Я"] * 3, "priority": ["критический"] * 3})
        for task, expected in [("department", "А"), ("priority", "низкий")]:
            for frame in [train, train.iloc[::-1]]:
                with self.subTest(task=task):
                    model = fit_frequency_model(texts(frame), frame[task])
                    pred = model.predict(texts(val).to_frame())
                    self.assertEqual(model.constant, expected)
                    self.assertEqual(pred.tolist(), [expected] * len(val))


if __name__ == "__main__":
    unittest.main()
