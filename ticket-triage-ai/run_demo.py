"""Подготовка воспроизводимого учебного стенда и запуск одной командой."""
import argparse
import json
from pathlib import Path
import sys

from model_io import copy_release, create_control
from prepare_data import prepare
from split_handoff import export_parts
from train_validation import train_validation

ROOT = Path(__file__).resolve().parent


def build():
    source = ROOT / "data/synthetic/tickets_synthetic.csv"
    dictionary = source.with_suffix(".metadata.json")
    manifest = ROOT / "data/synthetic/split_manifest.json"
    prepared = ROOT / "data/processed/integration-prepared"
    parts = ROOT / "data/processed/integration-splits"
    run = ROOT / "runs/synthetic-integrated-v1"
    if not prepared.exists():
        prepare(source, prepared, dictionary)
    if not parts.exists():
        export_parts(prepared / "tickets.csv", manifest, parts)
    if not run.exists():
        train_validation(parts / "train.csv", parts / "validation.csv", manifest, run, run_id="synthetic-integrated-v1")
    create_control(run)
    copy_release(run, ROOT / "models")
    return run, parts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--port", type=int, default=8013)
    args = parser.parse_args()
    run, _ = build()
    print("SYNTHETIC ·", run, flush=True)
    if not args.prepare_only:
        import uvicorn
        from app import create_app
        uvicorn.run(create_app(ROOT), host="127.0.0.1", port=args.port)
