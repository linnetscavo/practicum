"""Привязка прогнозов к искусственным ID без выравнивания по индексам Series."""
import unittest

import pandas as pd
from triage import prediction_table, synthetic, validate_pair


class PredictionTable(unittest.TestCase):
    def test_order_and_prediction_lengths(self):
        frame = synthetic()
        train, val = validate_pair(frame.iloc[:192], frame.iloc[192:].iloc[::-1])
        self.assertEqual(val.index.tolist(), frame.iloc[192:].id.tolist()[::-1])
        predictions = {(task, method): pd.Series([f"row-{i}" for i in range(len(val))],
                                                 index=range(1000, 1000 + len(val)))
                       for task in ["department", "priority"] for method in ["freq", "text"]}
        table = prediction_table(val, predictions)
        pd.testing.assert_frame_equal(table, prediction_table(val, dict(reversed(list(predictions.items())))))
        self.assertEqual(table.id.tolist(), val.index.tolist())
        self.assertEqual(table.department_text.iloc[0], "row-0")
        self.assertFalse(table.isna().any().any())
        short = dict(predictions)
        short["priority", "text"] = ["row-0"]
        with self.assertRaisesRegex(ValueError, "Число прогнозов"):
            prediction_table(val, short)
        missing = dict(predictions)
        missing.pop(("priority", "freq"))
        with self.assertRaisesRegex(ValueError, "четыре массива"):
            prediction_table(val, missing)


if __name__ == "__main__":
    unittest.main()
