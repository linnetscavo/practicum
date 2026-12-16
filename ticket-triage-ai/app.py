"""Локальное приложение диспетчера. Запуск python -m uvicorn app:app."""
from contextlib import closing
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, StrictStr
import pandas as pd

from model_io import load_models, predict_frame
from triage import TASKS, texts

ROOT = Path(__file__).resolve().parent


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subject: StrictStr
    text: StrictStr


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    department: StrictStr
    priority: StrictStr
    author: StrictStr


def required_text(value: str, field: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise HTTPException(422, f"Заполните поле {field}")
    return cleaned


def create_app(root=ROOT):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    db_path = root / "tickets.db"
    folder = root / "models"
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    models = None
    try:
        models, meta = load_models(folder)
    except Exception:
        logging.exception("Модели недоступны; ручное назначение остаётся доступным")

    def sql(query, args=(), read=False):
        with closing(sqlite3.connect(db_path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            with db:
                cur = db.execute(query, args)
                return cur.fetchone() if read else cur.lastrowid

    sql("""CREATE TABLE IF NOT EXISTS tickets (
        id INTEGER PRIMARY KEY, subject TEXT NOT NULL, text TEXT NOT NULL,
        prediction TEXT, decision TEXT)""")
    api = FastAPI(title="Диспетчер заявок", version="1.0")
    api.state.sql = sql

    @api.exception_handler(sqlite3.Error)
    async def database_error(request, error):
        from fastapi.responses import JSONResponse
        logging.error("Ошибка SQLite: %s", type(error).__name__)
        return JSONResponse(status_code=503, content={"detail": "Хранилище недоступно. Повторите сохранение"})

    @api.get("/")
    def home():
        return FileResponse(ROOT / "index.html")

    @api.get("/ui.js")
    def script():
        return FileResponse(ROOT / "ui.js", media_type="text/javascript")

    @api.get("/options")
    def options():
        return meta["classes"]

    @api.get("/health")
    def health():
        return dict(model_version=meta["run"], mode=meta.get("mode", "unknown"),
                    model_ready=models is not None, offline=(root / "offline.flag").exists())

    @api.post("/tickets", status_code=201)
    def create(body: Ticket):
        subject = required_text(body.subject, "subject")
        text = required_text(body.text, "text")
        tid = sql("INSERT INTO tickets(subject,text) VALUES (?,?)", (subject, text))
        return {"ticket_id": tid}

    @api.get("/tickets/{tid}")
    def card(tid: int):
        row = sql("SELECT * FROM tickets WHERE id=?", (tid,), read=True)
        if row is None:
            raise HTTPException(404, "Заявка не найдена")
        result = dict(row)
        for field in ["prediction", "decision"]:
            result[field] = json.loads(result[field]) if result[field] is not None else None
        return result

    @api.post("/tickets/{tid}/predict")
    def predict(tid: int):
        item = card(tid)
        if item["prediction"] is not None:
            return item["prediction"]
        try:
            if models is None or (root / "offline.flag").exists():
                raise RuntimeError("Модель отключена")
            frame = pd.DataFrame([item])
            values = predict_frame(models, meta, frame)
            pred = dict(model_version=meta["run"], mode=meta.get("mode", "unknown"), scores={})
            for task in TASKS:
                pred[task] = str(values[task][0])
                if meta["chosen"][task] != "freq" and hasattr(models[task], "predict_proba"):
                    pred["scores"][task] = float(models[task].predict_proba(texts(frame)).max())
        except Exception:
            logging.exception("Прогноз недоступен для заявки %s", tid)
            raise HTTPException(503, "Прогноз недоступен. Назначьте подразделение и приоритет вручную")
        sql("UPDATE tickets SET prediction=COALESCE(prediction,?) WHERE id=?",
            (json.dumps(pred, ensure_ascii=False), tid))
        return card(tid)["prediction"]

    @api.put("/tickets/{tid}/decision")
    def decide(tid: int, body: Decision):
        values = {key: required_text(getattr(body, key), key) for key in [*TASKS, "author"]}
        for task in TASKS:
            if values[task] not in meta["classes"][task]:
                raise HTTPException(422, f"Выберите значение из списка {task}")
        with closing(sqlite3.connect(db_path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            with db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT decision FROM tickets WHERE id=?", (tid,)).fetchone()
                if row is None:
                    raise HTTPException(404, "Заявка не найдена")
                old = json.loads(row["decision"]) if row["decision"] else None
                if old and all(old[key] == value for key, value in values.items()):
                    return old
                values["saved_at"] = datetime.now(timezone.utc).isoformat()
                db.execute("UPDATE tickets SET decision=? WHERE id=?",
                           (json.dumps(values, ensure_ascii=False), tid))
        return values

    return api


# Factory позволяет запускать тесты без рабочей базы и моделей.
def default_app():
    return create_app(Path(os.environ.get("TRIAGE_ROOT", str(ROOT))))


# uvicorn app:app --factory использует этот callable.
app = default_app
