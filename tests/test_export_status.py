import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import export_best_bets as exporter


class ExportStatusTests(unittest.TestCase):
    def test_offseason_export_has_explicit_status_and_empty_bets(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best_bets_today.json"
            with patch.object(exporter, "OUT_PATH", path):
                exporter._write([], "MLS off-season", status="off_season")
            payload = json.loads(path.read_text())
        self.assertEqual(payload["meta"]["status"], "off_season")
        self.assertEqual(payload["bets"], [])

    def test_no_picks_and_pipeline_failure_are_distinct(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best_bets_today.json"
            with patch.object(exporter, "OUT_PATH", path):
                exporter._write([], "No qualifying MLS picks", status="no_picks")
                no_picks = json.loads(path.read_text())
                exporter._write([], "Source read failed", status="pipeline_failed")
                failed = json.loads(path.read_text())
        self.assertEqual(no_picks["meta"]["status"], "no_picks")
        self.assertEqual(failed["meta"]["status"], "pipeline_failed")


if __name__ == "__main__":
    unittest.main()
