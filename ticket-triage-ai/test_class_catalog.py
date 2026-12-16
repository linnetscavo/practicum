"""Проверка согласованных классов на искусственных данных."""
import unittest

from triage import PRIORITIES, check_classes, fit_baselines, score, synthetic, validate_pair


class ClassCatalog(unittest.TestCase):
    def setUp(self):
        frame = synthetic()
        self.train, self.val = validate_pair(frame.iloc[:192], frame.iloc[192:])
        self.classes = {"priority": list(PRIORITIES), "department": sorted(frame.department.unique())}

    def test_unknown_labels_and_one_class_block_training(self):
        for task in ["department", "priority"]:
            with self.subTest(task=task):
                val = self.val.copy()
                val.loc[val.index[0], task] = "чужая метка"
                with self.assertRaisesRegex(ValueError, "вне справочника"):
                    check_classes(self.train, val, self.classes)
                train = self.train.copy()
                train[task] = train[task].iloc[0]
                with self.assertRaisesRegex(ValueError, "минимум два"):
                    check_classes(train, self.val, self.classes)

    def test_full_dictionary_retained_for_missing_classes(self):
        classes = {"priority": self.classes["priority"],
                   "department": self.classes["department"] + ["Учебное новое"]}
        val = self.val.loc[self.val.priority.isin(["стандартный", "высокий"])].copy()
        val.loc[val.index[0], "department"] = "Учебное новое"
        counts = check_classes(self.train, val, classes)
        self.assertEqual(counts["department"].loc["Учебное новое", "train"], 0)
        models, labels, _, _ = fit_baselines(self.train, val, classes=classes)
        self.assertEqual(labels, classes)
        metrics, matrix, _ = score(models["priority"], val, "priority", labels["priority"])
        self.assertIsNone(metrics["critical_recall"])
        self.assertEqual(matrix.shape, (4, 4))
        _, departments, _ = score(models["department"], val, "department", labels["department"])
        self.assertEqual(departments.loc["Учебное новое"].sum(), 1)


if __name__ == "__main__":
    unittest.main()
