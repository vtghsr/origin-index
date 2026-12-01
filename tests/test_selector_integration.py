"""Check the public layout export, adaptive CLI, and actual owned-memory model."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from structured_memory import load_layout


class Tests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="origin-selector-")
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        exported = subprocess.check_output([str(ROOT / "origin-layout")], text=True)
        self.payload = json.loads(exported)
        self.layout = self.folder / "layout.json"
        self.layout.write_text(exported)

    def test_adaptive_cli_and_legacy_layout_compatibility(self):
        self.assertIn("OriginIndex", self.payload["types"])
        self.assertNotIn("BI_IDX_ALL", self.payload["types"])
        old = copy.deepcopy(self.payload)
        old["types"]["BI_IDX_ALL"] = old["types"].pop("OriginIndex")
        old_layout = self.folder / "layout-server.json"
        old_layout.write_text(json.dumps(old))
        self.assertEqual(load_layout(old_layout), load_layout(self.layout))

        data = self.folder / "intervals.txt"
        data.write_text("0 1024\n" + "10 20\n" * 100 + "512 768\n" * 100)
        query = self.folder / "queries.txt"
        query.write_text("0 0\n10 20\n512 600\n1024 1024\n")
        reports = []
        for layout, name in [(self.layout, "origin"), (old_layout, "server")]:
            report = self.folder / (name + ".json")
            result = subprocess.run([
                sys.executable, str(ROOT / "scripts/select_adaptive_cost.py"), str(data),
                "--search-mode", "adaptive", "--alphas", *map(str, range(1, 17)),
                "--budget-mib", "70.57501220703125", "--extent-pct", "0.1",
                "--summary-bucket-mib", "64", "--summary-total-mib", "256",
                "--layout-json", str(layout), "--output", str(report),
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse(result.stderr, result.stderr)
            self.assertTrue(report.with_suffix(".csv").is_file())
            reports.append(json.loads(report.read_text()))
        self.assertEqual(reports[0]["selected"], reports[1]["selected"])
        self.assertEqual(reports[0]["candidates"], reports[1]["candidates"])
        report = reports[0]
        self.assertEqual(report["schema_version"], 5)
        self.assertEqual(report["memory_model"], "structured")
        self.assertEqual(report["search"]["alpha_policy"], "first-feasible")
        self.assertEqual(report["search"]["alphas"], list(range(1, 17)))
        self.assertEqual(report["budget_bytes"], int(70.57501220703125 * 2**20))
        selected = report["selected"]
        self.assertIsNotNone(selected)
        actual = subprocess.check_output([
            str(ROOT / "origin"), "-w", str(selected["w"]), "-a", str(selected["a"]),
            "--summary-bucket-mb", "64", "--summary-total-mb", "256", str(data), str(query),
        ], text=True)
        fields = dict(line.strip().split(":", 1) for line in actual.splitlines() if ":" in line)
        fields = {key.strip(): value.strip() for key, value in fields.items()}
        self.assertEqual(int(fields["Index size [Bytes]"]), selected["index_bytes_estimate"])

    def test_structural_estimates_against_constructed_indexes(self):
        subprocess.run([
            sys.executable, str(ROOT / "tests/test_structured_memory.py"),
            "--layout", str(self.layout), "--probe", str(ROOT / "build/tests/probe_index_memory"),
        ], check=True)


if __name__ == "__main__":
    unittest.main()
