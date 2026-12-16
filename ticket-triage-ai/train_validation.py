"""Обучение и выбор двух моделей только по train/validation."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import joblib
import pandas as pd

from split_handoff import load_manifest
from model_io import save_models
from triage import SEED, TASKS, PRIORITIES, check_classes, fit_baselines, is_synthetic, prediction_table, read_csv, score, validate_pair


def train_validation(train_csv, validation_csv, manifest, out, sep=",", run_id=None, classes=None):
    info = load_manifest(manifest)
    train_frame, val_frame = read_csv(train_csv, sep=sep), read_csv(validation_csv, sep=sep)
    train, val = validate_pair(train_frame, val_frame)
    for name, part in [("train", train), ("validation", val)]:
        if set(part.index) != set(info["ids"][name]):
            raise ValueError(f"Изменились ID {name}; требуется прежний состав выборки")
    if is_synthetic(train_frame) != is_synthetic(val_frame):
        raise ValueError("Режимы источников train и validation различаются")
    mode = "SYNTHETIC" if is_synthetic(train_frame) else "historical"
    if mode != info["mode"]:
        raise ValueError("Режим не совпадает с манифестом")
    classes = info.get("classes") if classes is None else classes
    counts = check_classes(train, val, classes)
    out = Path(out)
    if out.exists():
        raise ValueError("Каталог обучения уже существует")
    models, labels, candidates, chosen = fit_baselines(train, val, classes=classes)
    metadata = dict(mode=mode, stage="validation_selection", seed=SEED, selected_C=chosen, acceptance=None,
                    run_id=run_id or out.name, csv_separator=sep,
                    test_evaluated=False, train_rows=len(train), validation_rows=len(val),
                    test_previously_evaluated=info.get("test_previously_evaluated", False),
                    classes=labels, validation_critical=int(val.priority.eq("критический").sum()),
                    text_model_parameters=dict(C=1.0, max_iter=500, class_weight=None,
                                               random_state=SEED, ngram_range=[1, 1]),
                    inputs={str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest()
                            for path in [train_csv, validation_csv, manifest]})
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "validation"
        staged.mkdir()
        pd.DataFrame(candidates).to_csv(staged / "validation_candidates.csv", index=False)
        pd.concat(counts, names=["task", "class"]).to_csv(staged / "class_counts.csv")
        scores = []
        predictions = {}
        for task in TASKS:
            for method, key, alias in [("majority", "dummy_" + task, "freq"), ("tfidf_lr", task, "text")]:
                metrics, matrix, pred = score(models[key], val, task, labels[task])
                predictions[task, alias] = pred
                scores.append(dict(task=task, method=method, partition="validation", **metrics))
                matrix.rename_axis("actual").to_csv(staged / f"matrix_{method}_{task}.csv")
                if task == "priority":
                    wrong = val.priority.eq("критический") & (pred != val.priority)
                    audit = val.loc[wrong, ["department", "priority"]].copy()
                    audit["predicted"] = pred[wrong]
                    audit.to_csv(staged / f"missed_{method}.csv")
        scores = pd.DataFrame(scores)
        prediction_table(val, predictions).to_csv(staged / "validation_predictions.csv", index=False, encoding="utf-8-sig")
        scores.to_csv(staged / "validation_metrics.csv", index=False)
        selected, methods = {}, {}
        for task in TASKS:
            rows = scores.loc[scores.task.eq(task)].copy()
            rows["recall_rank"] = rows.critical_recall.fillna(0)
            best = rows.sort_values(["macro_f1", "recall_rank"], ascending=False, kind="stable").iloc[0]
            methods[task] = "freq" if best.method == "majority" else "text"
            selected[task] = models["dummy_" + task] if methods[task] == "freq" else models[task]
        save_models(staged, selected, dict(run=metadata["run_id"], mode=mode, classes=labels,
                                          chosen=methods, acceptance=None, seed=SEED,
                                          selection="Macro F1 validation, затем recall critical, при равенстве freq",
                                          split_manifest_sha256=metadata["inputs"][str(manifest)],
                                          test_previously_evaluated=info.get("test_previously_evaluated", False)))
        (staged / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        joblib.dump(dict(models={t: models[t] for t in TASKS}, labels=labels, info=metadata), staged / "model.joblib")
        staged.rename(out)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sep", choices=[",", ";"], default=",")
    parser.add_argument("--run-id")
    parser.add_argument("--departments-json", type=Path)
    args = parser.parse_args()
    try:
        classes = None
        if args.departments_json:
            from data_checks import load_departments
            classes = dict(priority=list(PRIORITIES), department=load_departments(args.departments_json))
        print(train_validation(args.train, args.validation, args.manifest, args.out,
                               sep=args.sep, run_id=args.run_id, classes=classes).to_string(index=False))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Обучение остановлено: {error}\n")
