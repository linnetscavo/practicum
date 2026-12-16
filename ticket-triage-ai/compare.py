"""Сверка сохранённого прогноза API с двумя локальными моделями."""
import argparse
from pathlib import Path
import pandas as pd
from http_tools import call
from model_io import load_models, predict_frame

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", type=int)
    parser.add_argument("--base", default="http://127.0.0.1:8013")
    parser.add_argument("--models", type=Path, default=Path(__file__).parent / "models")
    args = parser.parse_args()
    _, ticket = call(args.base, "GET", f"/tickets/{args.id}")
    models, meta = load_models(args.models)
    if ticket["prediction"] is None:
        raise SystemExit("Сначала запросите прогноз для этого ID")
    direct = predict_frame(models, meta, pd.DataFrame([ticket]))
    assert ticket["prediction"]["model_version"] == meta["run"]
    for task, pred in direct.items():
        assert str(pred[0]) == ticket["prediction"][task], task
        print(task, pred[0], "совпало")
