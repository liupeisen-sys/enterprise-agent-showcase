"""Regression checks for the credential-free demo shell and evidence summary."""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from enterprise_kb.demo_ui import ROOT, _benchmark_summary, mount_demo


class DemoWorkbenchTests(unittest.TestCase):
    def test_page_does_not_send_a_default_bearer_token(self):
        test_app = FastAPI()
        mount_demo(test_app)
        with patch.dict(os.environ, {"KB_LOCAL_DEMO": "1", "KB_DEMO_ANALYST_TOKEN": "injected-secret"}):
            with TestClient(test_app) as client:
                page = client.get("/")
                examples = client.get("/demo/examples")
        self.assertEqual(page.status_code, 200)
        self.assertNotIn("injected-secret", page.text + examples.text)
        self.assertNotIn("local-analyst-demo-only", page.text + examples.text)
        self.assertIn("const token=el('token').value.trim();", page.text)

    def test_committed_postgres_is_default_without_exposing_raw_rows(self):
        report = _benchmark_summary(ROOT)
        self.assertEqual(report["report_source"], "github_actions_postgres")
        self.assertEqual(report["retrieval_backend"], "PostgresStore")
        self.assertNotIn("rows", report)
        self.assertNotIn("policy", report)

    def test_unmatched_postgres_uses_labeled_memory_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / "data", root / "data")
            shutil.copytree(ROOT / "reports", root / "reports")
            postgres = root / "reports/github-actions-verified/postgres-ablation.json"
            stale = json.loads(postgres.read_text(encoding="utf-8"))
            stale["corpus_sha256"] = "stale"
            postgres.write_text(json.dumps(stale), encoding="utf-8")
            report = _benchmark_summary(root)
            self.assertEqual(report["report_source"], "memory_baseline")
            self.assertEqual(report["retrieval_backend"], "MemoryStore")


if __name__ == "__main__":
    unittest.main()
