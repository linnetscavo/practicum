"""Пять контрактных сценариев из №11 на собственной временной базе."""
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
from app import create_app
from prepare_demo import prepare_demo


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        prepare_demo(cls.root / "models")
        cls.app = create_app(cls.root)
        cls.api = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls):
        cls.api.close()
        cls.temp.cleanup()

    def check_ticket(self, subject, text, expected, field=None):
        before = self.app.state.sql("SELECT COUNT(*) AS n FROM tickets", read=True)["n"]
        result = self.api.post("/tickets", json=dict(subject=subject, text=text))
        self.assertEqual(result.status_code, expected, result.text)
        after = self.app.state.sql("SELECT COUNT(*) AS n FROM tickets", read=True)["n"]
        self.assertEqual(after - before, int(expected == 201))
        if expected == 201:
            card = self.api.get(f"/tickets/{result.json()['ticket_id']}").json()
            self.assertEqual((card["subject"], card["text"]), (subject.strip(), text.strip()))
        else:
            self.assertIn(field, result.json()["detail"])

    def test_create(self):
        self.check_ticket("Вход", "Нет доступа", 201)

    def test_outer_spaces(self):
        self.check_ticket(" Вход ", " Нет доступа ", 201)

    def test_blank_subject(self):
        self.check_ticket("   ", "Нет доступа", 422, "subject")

    def test_blank_text(self):
        self.check_ticket("Вход", "   ", 422, "text")

    def test_operator_edit(self):
        tid = self.api.post("/tickets", json=dict(subject="Счёт", text="Сбой оплаты")).json()["ticket_id"]
        url = f"/tickets/{tid}"
        pred = self.api.post(url + "/predict").json()
        levels = self.api.get("/options").json()["priority"]
        new = next(value for value in levels if value != pred["priority"])
        result = self.api.put(url + "/decision", json=dict(department=pred["department"], priority=new, author="QA"))
        self.assertEqual(result.status_code, 200)
        card = self.api.get(url).json()
        self.assertEqual(card["prediction"], pred)
        self.assertEqual(card["decision"]["priority"], new)
