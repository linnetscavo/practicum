"""Параметры базового Pipeline и fit только на искусственном train."""
import unittest

from triage import make_model


class TextPipeline(unittest.TestCase):
    def test_slide_model_parameters_and_train_vocabulary(self):
        model = make_model()
        self.assertEqual(model[-1].max_iter, 500)
        self.assertEqual(model[-1].C, 1.0)
        self.assertEqual(model[-1].random_state, 42)
        self.assertIsNone(model[-1].class_weight)
        self.assertEqual(model[0].ngram_range, (1, 1))
        self.assertEqual(make_model("balanced")[-1].class_weight, "balanced")
        model.fit(["пароль смена", "пароль доступ", "оплата счёт", "оплата заказ"],
                  ["ИТ", "ИТ", "Финансы", "Финансы"])
        pred = model.predict(["validationonlytoken"])
        self.assertEqual(len(pred), 1)
        self.assertNotIn("validationonlytoken", model[0].vocabulary_)


if __name__ == "__main__":
    unittest.main()
