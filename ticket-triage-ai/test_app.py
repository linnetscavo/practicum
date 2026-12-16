"""Негативные, повторные и восстановительные сценарии приложения."""
from pathlib import Path
import tempfile
import unittest

from fastapi import HTTPException
from fastapi.testclient import TestClient
from app import create_app, required_text
from prepare_demo import prepare_demo


class Application(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        prepare_demo(self.root / "models")
        self.api = TestClient(create_app(self.root))

    def tearDown(self):
        self.api.close()
        self.temp.cleanup()

    def ticket(self):
        tid = self.api.post("/tickets", json=dict(subject="Пароль", text="Сменить пароль")).json()["ticket_id"]
        return f"/tickets/{tid}"

    def test_required_text(self):
        self.assertEqual(required_text("  Вход  ", "text"), "Вход")
        with self.assertRaises(HTTPException) as result:
            required_text(" \n ", "text")
        self.assertEqual(result.exception.status_code, 422)

    def test_invalid_requests_preserve_database(self):
        for body in [{}, dict(subject=None, text="x"), dict(subject=12, text="x"), dict(subject="x", text=[]),
                     dict(subject="x", text=" ")]:
            self.assertEqual(self.api.post("/tickets", json=body).status_code, 422)
        self.assertEqual(self.api.get("/tickets/1").status_code, 404)

    def test_manual_decision_survives_model_recovery_and_restart(self):
        url = self.ticket()
        (self.root / "offline.flag").touch()
        self.assertEqual(self.api.post(url + "/predict").status_code, 503)
        self.assertIsNone(self.api.get(url).json()["prediction"])
        values = dict(department="ИТ", priority="критический", author="QA")
        saved = self.api.put(url + "/decision", json=values).json()
        self.assertEqual(self.api.put(url + "/decision", json=values).json(), saved)
        (self.root / "offline.flag").unlink()
        self.assertEqual(self.api.post(url + "/predict").status_code, 200)
        before = self.api.get(url).json()
        with TestClient(create_app(self.root)) as restarted:
            self.assertEqual(restarted.get(url).json(), before)
        self.assertEqual(before["decision"], saved)
        invalid = dict(values, priority="очень срочно")
        self.assertEqual(self.api.put(url + "/decision", json=invalid).status_code, 422)
        self.assertEqual(self.api.get(url).json()["decision"], saved)

    def test_first_prediction_immutable(self):
        url = self.ticket()
        pred = self.api.post(url + "/predict").json()
        (self.root / "offline.flag").touch()
        self.assertEqual(self.api.post(url + "/predict").json(), pred)

    def test_missing_model_allows_manual_route(self):
        (self.root / "models/priority.joblib").unlink()
        with TestClient(create_app(self.root)) as api:
            tid = api.post("/tickets", json=dict(subject="Вход", text="Нет доступа")).json()["ticket_id"]
            self.assertEqual(api.post(f"/tickets/{tid}/predict").status_code, 503)
            self.assertEqual(api.put(f"/tickets/{tid}/decision", json=dict(department="ИТ", priority="высокий", author="QA")).status_code, 200)
