"""Сверка контрольного комплекта и сохранение карточки перед перезапуском."""
import argparse
import json
from pathlib import Path
from http_tools import call
from model_io import sha256


def verify(base, folder, before):
    folder, before = Path(folder), Path(before)
    control = json.loads((folder / "control.json").read_text(encoding="utf-8"))
    for name, expected in control["files"].items():
        if sha256(folder / name) != expected:
            raise ValueError(f"Изменён контрольный файл {name}")
    _, ticket = call(base, "POST", "/tickets", control["sample"])
    url = f"/tickets/{ticket['ticket_id']}"
    _, pred = call(base, "POST", url + "/predict")
    assert pred["model_version"] == control["run"]
    for key, value in control["expected"].items():
        assert pred[key] == value, key
    _, options = call(base, "GET", "/options")
    priority = next(value for value in options["priority"] if value != pred["priority"])
    _, decision = call(base, "PUT", url + "/decision", dict(department=pred["department"], priority=priority, author="QA"))
    _, card = call(base, "GET", url)
    assert card["prediction"] == pred and card["decision"] == decision
    before.parent.mkdir(parents=True, exist_ok=True)
    with before.open("x", encoding="utf-8") as file:
        json.dump(card, file, ensure_ascii=False, indent=2)
    return card


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8013")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--before", type=Path, default=Path("before.json"))
    args = parser.parse_args()
    print(verify(args.base, args.models, args.before))
