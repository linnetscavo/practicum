"""Сверка всей сохранённой карточки после перезапуска сервера."""
import argparse
import json
from pathlib import Path
from http_tools import call


def reload_card(base, before):
    saved = json.loads(Path(before).read_text(encoding="utf-8"))
    _, current = call(base, "GET", f"/tickets/{saved['id']}")
    if saved != current:
        raise ValueError("Карточка изменилась после перезапуска")
    return current


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8013")
    parser.add_argument("--before", type=Path, default=Path("before.json"))
    args = parser.parse_args()
    card = reload_card(args.base, args.before)
    print("Совпало", card["id"], card["prediction"]["priority"], card["decision"]["priority"])
