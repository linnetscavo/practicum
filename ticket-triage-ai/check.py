"""Изолированная контрактная проверка без рабочей базы и моделей."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as work:
    for name in ["app.py", "prepare_demo.py", "model_io.py", "triage.py", "test_contract.py", "index.html", "ui.js"]:
        shutil.copy2(root / name, Path(work) / name)
    subprocess.run([sys.executable, "-B", "-m", "unittest", "-v", "test_contract"], cwd=work, check=True)
