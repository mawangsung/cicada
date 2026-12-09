"""odin.server (서버형 스캐폴딩) 테스트 — 표준 unittest (pytest 없이도 실행 가능)."""
import json
import tempfile
import unittest
from pathlib import Path

from odin.server import connectors, worklog


class TestWorklog(unittest.TestCase):
    def test_environment_fingerprint_has_identity(self):
        fp = worklog.environment_fingerprint()
        self.assertTrue(fp["hostname"])
        self.assertIsNotNone(fp["boot_id"])
        self.assertIn("pid", fp["namespaces"])
        self.assertEqual(worklog.session_key(fp), f"{fp['hostname']}@{fp['boot_id']}")

    def test_record_and_read_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "worklog.jsonl"
            wl = worklog.Worklog(path)
            e1 = wl.record("audit", "google_drive", {"files": 64})
            e2 = wl.record("pr_open", "github:mawangsung/cicada", {"pr": 5})
            rows = wl.read_all()
            self.assertEqual(len(rows), 2)
            for row in rows:
                json.dumps(row)  # JSON 직렬화 가능해야 함
            self.assertEqual(rows[0]["action"], "audit")
            self.assertEqual(rows[0]["target"], "google_drive")
            self.assertEqual(rows[0]["detail"], {"files": 64})
            self.assertEqual(rows[1]["target"], "github:mawangsung/cicada")
            self.assertIn("session", rows[0])
            self.assertEqual(e1["action"], rows[0]["action"])

    def test_read_all_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            wl = worklog.Worklog(Path(d) / "none.jsonl")
            self.assertEqual(wl.read_all(), [])


class TestConnectors(unittest.TestCase):
    def test_required_names(self):
        names = connectors.required_names()
        self.assertIn("github_app", names)
        self.assertIn("google_drive_mcp", names)
        self.assertIn("bigquery_", names)

    def test_check_and_missing(self):
        self.assertEqual(
            connectors.check(["github_app", "google_drive_mcp", "bigquery_"]),
            {"github_app": True, "google_drive_mcp": True, "bigquery_": True},
        )
        self.assertEqual(connectors.missing(["github_app"]), ["google_drive_mcp", "bigquery_"])
        self.assertEqual(connectors.missing([]), connectors.required_names())


if __name__ == "__main__":
    unittest.main()
