"""Проверка CSV до обучения без автоматического удаления строк."""
import pandas as pd
from triage import ALIASES, COLUMNS, PRIORITIES, normalize_priorities


def inspect_data(frame, departments=None, min_chars=20):
    data = frame.rename(columns=ALIASES).copy()
    if data.columns.has_duplicates or set(COLUMNS) - set(data.columns):
        raise ValueError(f"Проверьте однозначные столбцы {COLUMNS}")
    clean = data[COLUMNS].fillna("").astype(str).apply(lambda col: col.str.strip())
    clean.priority = normalize_priorities(clean.priority)
    combined = (clean.subject + " " + clean.text).str.strip()
    keys = combined.str.casefold().str.split().str.join(" ")
    flags = pd.DataFrame(index=data.index)
    flags["empty_id"] = clean.id.eq("")
    flags["duplicate_id"] = clean.id.duplicated(keep=False)
    flags["duplicate_row"] = clean.duplicated(keep=False)
    flags["duplicate_text"] = keys.duplicated(keep=False)
    flags["empty_subject"] = clean.subject.eq("")
    flags["empty_text"] = clean.text.eq("")
    flags["empty_input"] = combined.eq("")
    flags["short_input"] = combined.str.len().between(1, min_chars - 1)
    flags["unknown_priority"] = ~clean.priority.isin(PRIORITIES)
    flags["empty_department"] = clean.department.eq("")
    if departments is not None:
        flags["unknown_department"] = ~clean.department.isin(departments)
    issues = flags.copy()
    issues.insert(0, "id", clean.id)
    issues = issues.loc[flags.any(axis=1)]
    fields = pd.DataFrame({"dtype": data[COLUMNS].dtypes.astype(str),
                           "null_count": data[COLUMNS].isna().sum(),
                           "blank_count": clean[COLUMNS].eq("").sum()})
    fields["blank_share"] = fields.blank_count / len(data) if len(data) else 0.0
    return dict(shape=data.shape, fields=fields, counts=flags.sum(), issues=issues,
                priority_counts=clean.priority.value_counts(dropna=False),
                department_counts=clean.department.value_counts(dropna=False),
                text_lengths=combined.str.len().describe(),
                department_dictionary_checked=departments is not None)


def load_departments(path):
    """Явно переданный согласованный справочник из JSON."""
    import json
    from pathlib import Path

    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(value, dict):
        value = value.get("departments")
    if not isinstance(value, list) or not value or any(not isinstance(v, str) or not v.strip() for v in value):
        raise ValueError("JSON должен содержать непустой список строк departments либо сам список")
    return value


def main():
    import argparse
    import hashlib
    import json
    from pathlib import Path
    import tempfile
    from triage import read_csv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--departments-json", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-chars", type=int, default=20)
    args = parser.parse_args()
    if args.min_chars < 2:
        parser.error("Порог короткого текста должен быть не менее 2")
    if args.out.exists():
        parser.error("Каталог результата уже существует; укажите новый --out")
    try:
        source_hash = hashlib.sha256(args.csv.read_bytes()).hexdigest()
        frame = read_csv(args.csv)
        departments = load_departments(args.departments_json) if args.departments_json else None
        report = inspect_data(frame, departments, args.min_chars)
        marked = "data_origin" in frame and frame.data_origin.eq("SYNTHETIC").all() and len(frame) > 0
        summary = dict(mode="SYNTHETIC" if marked else "UNCONFIRMED", rows=len(frame),
                       columns=list(frame.columns), sha256=source_hash,
                       checks={key: int(value) for key, value in report["counts"].items()},
                       department_dictionary_checked=departments is not None,
                       min_chars=args.min_chars, rows_modified=0)
        summary["review_required"] = bool(report["counts"].sum() or departments is None or len(frame) == 0)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            staged = Path(tmp) / "report"
            staged.mkdir()
            for key in ["fields", "counts", "priority_counts", "department_counts", "text_lengths"]:
                report[key].to_csv(staged / f"{key}.csv", encoding="utf-8-sig")
            report["issues"].to_csv(staged / "issues.csv", index=False, encoding="utf-8-sig")
            (staged / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            if source_hash != hashlib.sha256(args.csv.read_bytes()).hexdigest():
                raise ValueError("Источник изменился во время проверки; повторите на фиксированной копии")
            staged.rename(args.out)
        print(summary["mode"], "· строк", len(frame), "· отчёт", args.out)
        print("Требуется разбор" if summary["review_required"] else "Первичные проверки пройдены")
        return 2 if summary["review_required"] else 0
    except (OSError, ValueError) as error:
        parser.exit(1, f"Проверка не выполнена: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
