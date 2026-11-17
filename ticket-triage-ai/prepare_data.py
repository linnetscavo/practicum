"""Отдельная воспроизводимая подготовка без удаления заявок."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from data_checks import inspect_data, load_departments
from triage import ALIASES, COLUMNS, normalize_priorities, read_csv, validate


def prepare(source, out, departments_json):
    source, out = Path(source), Path(out)
    if out.exists() or source.resolve().is_relative_to(out.resolve()):
        raise ValueError("Укажите новый каталог результата вне исходного файла")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    original = read_csv(source).rename(columns=ALIASES)
    before = inspect_data(original, load_departments(departments_json))
    blockers = ["empty_id", "duplicate_id", "duplicate_row", "duplicate_text", "empty_input",
                "unknown_priority", "empty_department", "unknown_department"]
    if any(before["counts"][key] for key in blockers):
        raise ValueError("Есть блокирующие дефекты; выполните data_checks.py и согласуйте решения")
    prepared = original.copy()
    for col in COLUMNS:
        prepared[col] = prepared[col].fillna("").astype(str).str.strip()
    prepared.priority = normalize_priorities(prepared.priority)
    validate(prepared)
    changed = {col: int(original[col].ne(prepared[col]).sum()) for col in COLUMNS}
    log = dict(source_sha256=digest, rows_before=len(original), rows_after=len(prepared),
               rows_removed=0, critical_before=int(normalize_priorities(original.priority.str.strip()).eq("критический").sum()),
               critical_after=int(prepared.priority.eq("критический").sum()), changed_cells=changed,
               rules=["strip крайних пробелов", "пустой фрагмент остаётся пустым",
                      "явная таблица преобразования старых приоритетов из triage.py"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "prepared"
        staged.mkdir()
        prepared.to_csv(staged / "tickets.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
        log["prepared_sha256"] = hashlib.sha256((staged / "tickets.csv").read_bytes()).hexdigest()
        (staged / "preparation.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
        if digest != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError("Источник изменился во время подготовки")
        staged.rename(out)
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--departments-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        log = prepare(args.csv, args.out, args.departments_json)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Подготовка остановлена: {error}\n")
    print("Подготовлено строк:", log["rows_after"], "· удалено:", log["rows_removed"])
    print("Результат:", args.out)


if __name__ == "__main__":
    main()
