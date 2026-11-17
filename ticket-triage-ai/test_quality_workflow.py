"""Проверки самостоятельной работы на синтетических примерах."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from prepare_data import prepare
from triage import read_csv, synthetic

SCRIPT = Path(__file__).with_name("data_checks.py")


class QualityWorkflow(unittest.TestCase):
    def test_cli_preserves_source_and_reports_defects(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "synthetic.csv"
            frame = synthetic()
            frame.loc[0, "priority"] = "срочно-срочно"
            frame.to_csv(source, index=False, encoding="utf-8-sig")
            before = source.read_bytes()
            dictionary = root / "departments.json"
            dictionary.write_text(json.dumps(sorted(frame.department.unique())), encoding="utf-8")
            args = [sys.executable, str(SCRIPT), str(source), "--departments-json", str(dictionary)]
            result = subprocess.run(args + ["--out", str(root / "audit")], capture_output=True)
            self.assertEqual(result.returncode, 2, result.stderr)
            info = json.loads((root / "audit/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(info["checks"]["unknown_priority"], 1)
            self.assertEqual(info["sha256"], hashlib.sha256(before).hexdigest())
            self.assertEqual(source.read_bytes(), before)
            subprocess.run(args + ["--out", str(root / "second")], check=False, capture_output=True)
            self.assertEqual((root / "second/summary.json").read_bytes(), (root / "audit/summary.json").read_bytes())
            self.assertNotEqual(subprocess.run(args + ["--out", str(root / "audit")], capture_output=True).returncode, 0)

    def test_preparation_logs_changes_and_preserves_critical(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = synthetic()
            frame.loc[0, "subject"] = "  " + frame.loc[0, "subject"] + " "
            frame.loc[0, "priority"] = " low "
            source = root / "synthetic.csv"
            frame.to_csv(source, index=False, encoding="utf-8-sig")
            before = source.read_bytes()
            dictionary = root / "departments.json"
            dictionary.write_text(json.dumps(sorted(frame.department.unique())), encoding="utf-8")
            log = prepare(source, root / "prepared", dictionary)
            self.assertEqual(log["rows_before"], log["rows_after"])
            self.assertEqual(log["rows_removed"], 0)
            self.assertEqual(log["critical_before"], log["critical_after"])
            self.assertEqual(log["changed_cells"]["priority"], 1)
            self.assertEqual(log["changed_cells"]["subject"], 1)
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(read_csv(root / "prepared/tickets.csv").iloc[0].priority, "низкий")
            with self.assertRaises(ValueError):
                prepare(source, root / "prepared", dictionary)
            frame.loc[1, "priority"] = "срочно-срочно"
            frame.to_csv(source, index=False, encoding="utf-8-sig")
            with self.assertRaises(ValueError):
                prepare(source, root / "invalid", dictionary)
            self.assertFalse((root / "invalid").exists())

    def test_missing_dictionary_cannot_pass_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "synthetic.csv"
            synthetic().to_csv(source, index=False, encoding="utf-8-sig")
            result = subprocess.run([sys.executable, str(SCRIPT), str(source), "--out", str(root / "audit")], capture_output=True)
            self.assertEqual(result.returncode, 2)
            summary = json.loads((root / "audit/summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["department_dictionary_checked"])


if __name__ == "__main__":
    unittest.main()
