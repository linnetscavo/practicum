"""Единый формат двух моделей, метаданных и контрольного ответа."""
import hashlib
import json
from pathlib import Path
import platform
import shutil

import joblib
import pandas as pd
import sklearn

from triage import TASKS, texts


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predict_frame(models, metadata, frame):
    x = texts(frame)
    result = {}
    for task in TASKS:
        data = x.to_frame() if metadata["chosen"][task] == "freq" else x
        values = models[task].predict(data)
        if not set(values).issubset(metadata["classes"][task]):
            raise ValueError(f"Модель вернула метку вне справочника {task}")
        result[task] = values
    return result


def save_models(folder, models, metadata):
    folder = Path(folder)
    metadata = dict(metadata, python=platform.python_version(), sklearn=sklearn.__version__,
                    pandas=pd.__version__, joblib=joblib.__version__,
                    text_preparation="triage.texts v1")
    for task in TASKS:
        joblib.dump(models[task], folder / f"{task}.joblib")
    metadata["files"] = {f"{task}.joblib": sha256(folder / f"{task}.joblib") for task in TASKS}
    (folder / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def load_models(folder):
    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if metadata["sklearn"] != sklearn.__version__:
        raise ValueError("Версия scikit-learn отличается от версии обучения")
    for task in TASKS:
        if metadata["chosen"][task] not in ["freq", "text"]:
            raise ValueError("Неизвестный выбранный метод")
        name = f"{task}.joblib"
        if sha256(folder / name) != metadata["files"][name]:
            raise ValueError(f"Изменён файл модели {name}")
    models = {task: joblib.load(folder / f"{task}.joblib") for task in TASKS}
    return models, metadata


def create_control(folder):
    folder = Path(folder)
    models, meta = load_models(folder)
    sample = {"subject": "Пароль", "text": "Сменить пароль"}
    pred = predict_frame(models, meta, pd.DataFrame([sample]))
    control = dict(run=meta["run"], sample=sample,
                   expected={task: str(pred[task][0]) for task in TASKS},
                   files={name: sha256(folder / name) for name in
                          ["department.joblib", "priority.joblib", "metadata.json"]})
    (folder / "control.json").write_text(json.dumps(control, ensure_ascii=False, indent=2), encoding="utf-8")
    return control


def copy_release(source, target):
    source, target = Path(source), Path(target)
    names = ["department.joblib", "priority.joblib", "metadata.json", "control.json"]
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        if all((target / name).exists() and sha256(target / name) == sha256(source / name) for name in names):
            return
        raise ValueError("Каталог моделей содержит другую версию; выберите отдельный каталог")
    for name in names:
        shutil.copy2(source / name, target / name)
