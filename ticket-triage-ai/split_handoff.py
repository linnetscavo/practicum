"""Передача очищенных данных по уже зафиксированным ID без нового разбиения."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from triage import COLUMNS, read_csv, validate


def load_manifest(path):
    info = json.loads(Path(path).read_text(encoding="utf-8"))
    parts = info["ids"]
    if set(parts) != {"train", "validation", "test"}:
        raise ValueError("Нужны три списка ID")
    ids = [key for values in parts.values() for key in values]
    if len(ids) != len(set(ids)) or any(not isinstance(key, str) or not key for key in ids):
        raise ValueError("ID разбиения пусты или пересекаются")
    if [len(parts[name]) for name in ["train", "validation", "test"]] != [8000, 2000, 2000]:
        raise ValueError("Ожидается прежнее разбиение 8 000 / 2 000 / 2 000")
    return info


def export_parts(source, manifest, out):
    source, manifest, out = Path(source), Path(manifest), Path(out)
    info = load_manifest(manifest)
    frame = read_csv(source)
    data = validate(frame)
    digest = hashlib.sha256(data.to_csv().encode()).hexdigest()
    if digest != info["normalized_source_sha256"]:
        raise ValueError("Данные отличаются от источника зафиксированного разбиения")
    if out.exists():
        raise ValueError("Каталог разбиения уже существует, выберите новый")
    if set(data.index) != {key for values in info["ids"].values() for key in values}:
        raise ValueError("ID источника не соответствуют разбиению")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "parts"
        staged.mkdir()
        for part, ids in info["ids"].items():
            result = data.loc[ids, ["subject", "text", "department", "priority"]].reset_index()
            if info["mode"] == "SYNTHETIC":
                result["data_origin"] = "SYNTHETIC"
            result.to_csv(staged / f"{part}.csv", index=False, encoding="utf-8-sig")
        staged.rename(out)
    return {name: len(ids) for name, ids in info["ids"].items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(export_parts(args.csv, args.manifest, args.out))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Передача данных остановлена: {error}\n")
