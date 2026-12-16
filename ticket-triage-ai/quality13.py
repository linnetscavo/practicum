"""Оценка зафиксированных моделей на тесте без обучения и подбора параметров."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from model_io import create_control, copy_release, load_models, predict_frame, sha256
from split_handoff import load_manifest
from triage import PRIORITIES, TASKS, read_csv, text_keys, texts, validate


def summarize(result, labels, out):
    out = Path(out)
    metrics = []
    for task in TASKS:
        metrics.append(dict(target=task, n=len(result),
                            macro=f1_score(result[task], result[task + "_pred"], labels=labels[task], average="macro", zero_division=0),
                            weighted=f1_score(result[task], result[task + "_pred"], labels=labels[task], average="weighted", zero_division=0)))
    pd.DataFrame(metrics).set_index("target").to_csv(out / "metrics.csv")
    matrix = pd.DataFrame(confusion_matrix(result.priority, result.priority_pred, labels=labels["priority"]),
                          index=labels["priority"], columns=labels["priority"])
    matrix.rename_axis("истина").to_csv(out / "priority_matrix.csv")
    tp = int(matrix.loc["критический", "критический"])
    fn = int(matrix.loc["критический"].sum()) - tp
    fp = int(matrix["критический"].sum()) - tp
    recall = tp / (tp + fn) if tp + fn else None
    actual, flagged = result.priority.eq("критический"), result.priority_pred.eq("критический")
    groups = {"missed": result[actual & ~flagged], "alarms": result[~actual & flagged],
              "wrong_team": result[result.department != result.department_pred]}
    for name, group in groups.items():
        group.to_csv(out / f"{name}.csv", index=False)
    assert len(groups["missed"]) == fn and len(groups["alarms"]) == fp
    return dict(metrics=metrics, tp=tp, fn=fn, fp=fp, recall=recall,
                groups={name: len(group) for name, group in groups.items()})


def evaluate(parts, models_folder, manifest, out):
    parts, models_folder, manifest, out = map(Path, [parts, models_folder, manifest, out])
    info = load_manifest(manifest)
    models, meta = load_models(models_folder)
    sources = [parts / f"{part}.csv" for part in ["train", "validation", "test"]]
    sources += [manifest, *[models_folder / name for name in ["department.joblib", "priority.joblib", "metadata.json"]]]
    fingerprints = {str(path.resolve()): sha256(path) for path in sources}
    if out.exists():
        cached = json.loads((out / "evaluation_manifest.json").read_text(encoding="utf-8"))
        if cached["inputs"] != fingerprints:
            raise ValueError("Изменены входы сохранённой оценки; укажите отдельный каталог")
        for name, digest in cached["outputs"].items():
            if sha256(out / name) != digest:
                raise ValueError(f"Изменён сохранённый результат {name}")
        return json.loads((out / "summary.json").read_text(encoding="utf-8"))
    frames = {name: validate(read_csv(parts / f"{name}.csv"), require_all_classes=False)
              for name in ["train", "validation", "test"]}
    for name, frame in frames.items():
        if set(frame.index) != set(info["ids"][name]):
            raise ValueError(f"Изменились ID {name}")
        for task in TASKS:
            if set(frame[task]) - set(meta["classes"][task]):
                raise ValueError(f"Неизвестный класс {task} в {name}")
    normalized = validate(pd.concat(frames.values()).reset_index())
    if hashlib.sha256(normalized.to_csv().encode()).hexdigest() != info["normalized_source_sha256"]:
        raise ValueError("Содержимое выборок отличается от зафиксированного источника")
    test, valid = frames["test"], frames["validation"]
    overlap = set(text_keys(test)) & (set(text_keys(frames["train"])) | set(text_keys(valid)))
    if overlap:
        raise ValueError(f"Совпавшие тексты теста: {len(overlap)}. Требуется разбор возможной утечки")
    mode = meta.get("mode", "unknown")
    if info["mode"] == "SYNTHETIC" and mode != "SYNTHETIC":
        raise ValueError("Синтетический набор ошибочно помечен как реальный")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "evaluation"
        staged.mkdir()
        result = test[TASKS].reset_index()
        pred = predict_frame(models, meta, test)
        for task in TASKS:
            result[task + "_pred"] = pred[task]
        result["version"] = meta["run"]
        result.to_csv(staged / "predictions_test.csv", index=False)
        summary = summarize(result, meta["classes"], staged)
        numeric_pass = all(row["macro"] >= 0.72 for row in summary["metrics"]) and summary["recall"] is not None and summary["recall"] >= 0.80
        independent = not info.get("test_previously_evaluated", False)
        summary.update(mode=mode, run=meta["run"], independent_test=independent,
                       acceptance=bool(numeric_pass) if mode == "historical" and independent else None,
                       status="Качество проекта не оценено: учебная синтетика или ранее использованный тест"
                              if mode != "historical" or not independent else ("Пороги достигнуты" if numeric_pass else "Пороги не достигнуты"))
        sample = valid[valid.text.str.strip().str.contains(" ")].head(3).copy()
        if len(sample) != 3:
            raise ValueError("Для проверки пробелов нужны три непустых validation-примера")
        changed = sample.copy()
        changed["text"] = changed.text.str.replace(" ", "   ", regex=False)
        stability = pd.DataFrame({"id": sample.index, "input_changed": (texts(sample) != texts(changed)).to_numpy()})
        before, after = predict_frame(models, meta, sample), predict_frame(models, meta, changed)
        summary["stability_changes"] = {}
        for task in TASKS:
            stability[task], stability[task + "_new"] = before[task], after[task]
            stability[task + "_changed"] = stability[task] != stability[task + "_new"]
            summary["stability_changes"][task] = int(stability[task + "_changed"].sum())
        stability.to_csv(staged / "stability.csv", index=False)
        errors = ["# Анализ ошибок", "", "Режим " + mode + ". Версия " + meta["run"] + "."]
        for name, filename in [("Пропуски критических", "missed"), ("Ложные тревоги", "alarms"), ("Ошибки подразделения", "wrong_team")]:
            group = read_csv(staged / f"{filename}.csv")
            errors.extend(["", "## " + name, f"Обнаружено {len(group)} случаев."])
            for row in group.head(5 if filename == "missed" else 2).itertuples():
                errors.append(f"ID {row.id}, истинный приоритет {row.priority}, прогноз {row.priority_pred}. Требуется ручной разбор контекста и разметки.")
        errors += ["", "Шаблоны искусственно упрощают задачу. Нулевые группы ошибок в синтетике не подтверждают надёжность реальной поддержки.",
                   "При реальном пропуске критической заявки возможна задержка эскалации. Гипотезы улучшений проверяются на train/validation, сохранённый тест не используется для настройки."]
        (staged / "errors.md").write_text("\n".join(errors) + "\n", encoding="utf-8")
        (staged / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        create_control(models_folder)
        copy_release(models_folder, staged / "release")
        outputs = {str(path.relative_to(staged)): sha256(path) for path in staged.rglob("*") if path.is_file()}
        (staged / "evaluation_manifest.json").write_text(json.dumps(dict(inputs=fingerprints, outputs=outputs), indent=2), encoding="utf-8")
        staged.rename(out)
    return summary


def exercise(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    labels = dict(department=["ИТ", "Финансы"], priority=list(PRIORITIES))
    def decode(seq, task):
        return [labels[task][int(i)] for i in seq]
    result = pd.DataFrame(dict(id=list("12345678"), version="exercise",
                               department=decode("00110011", "department"),
                               department_pred=decode("00100011", "department"),
                               priority=decode("01223333", "priority"),
                               priority_pred=decode("01323323", "priority")))
    result.to_csv(out / "predictions_test.csv", index=False)
    return summarize(result, labels, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", type=Path, default=Path("data/processed/integration-splits"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--manifest", type=Path, default=Path("data/synthetic/split_manifest.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/quality13/synthetic-integrated-v1"))
    parser.add_argument("--exercise", action="store_true")
    args = parser.parse_args()
    print(json.dumps(exercise(args.out) if args.exercise else evaluate(args.parts, args.models, args.manifest, args.out), ensure_ascii=False, indent=2))
