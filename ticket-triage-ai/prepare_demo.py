"""Миниатюрные СИНТЕТИЧЕСКИЕ модели для изолированных проверок приложения."""
import argparse
from pathlib import Path

from model_io import create_control, save_models
from triage import PRIORITIES, make_model


def prepare_demo(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError("Для демонстрации нужен пустой каталог моделей")
    samples = ["Пароль Сменить пароль", "Доступ Добавить доступ", "Счет Срочно исправить счет",
               "Оплата Все платежи остановлены"]
    targets = {"department": ["ИТ", "ИТ", "Финансы", "Финансы"], "priority": list(PRIORITIES)}
    models = {task: make_model().fit(samples, values) for task, values in targets.items()}
    save_models(folder, models, dict(run="demo-10", mode="SYNTHETIC", acceptance=None,
                                    classes={task: sorted(set(values)) for task, values in targets.items()},
                                    chosen={task: "text" for task in targets}))
    return create_control(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("models"))
    args = parser.parse_args()
    print(prepare_demo(args.out))
