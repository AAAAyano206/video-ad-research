"""Offline checks for persisted batch identity and input limits; submits no H3 jobs."""

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jobs import Conflict, Jobs
from server import settings


class BatchIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.runtime = Path(self.tmp.name)
        self.payload = {"request_id": str(uuid4()), "mode": "prompt50", "count": 50, "prompt": "展厅中的蓝色车"}

    def test_options_and_request_limits(self):
        job, options = settings(self.payload)
        self.assertEqual(options["seed"], 26001)
        self.assertEqual(job, self.payload["request_id"])
        for new_value in (0, 51, True, "50"):
            with self.subTest(count=new_value), self.assertRaises(ValueError):
                settings({**self.payload, "count": new_value})
        with self.assertRaises(ValueError):
            settings({**self.payload, "prompt": "   "})

    def test_replay_conflict_and_retry_claim(self):
        jobs = Jobs(self.runtime)
        key, opts = settings(self.payload)
        self.assertEqual(jobs.create(key, opts), (key, True))
        self.assertEqual(jobs.create(key, opts), (key, False))
        with self.assertRaises(Conflict):
            jobs.create(key, {**opts, "count": 49})
        jobs.update(key, "failed", "local encode failed", status="failed")
        self.assertTrue(jobs.requeue_batch(key))
        self.assertFalse(Jobs(self.runtime).requeue_batch(key))
        self.assertEqual(jobs.get(key)["status"], "queued")

    def test_existing_database_gets_new_artifact_columns(self):
        with sqlite3.connect(self.runtime / "studio.sqlite3") as db:
            db.execute("""CREATE TABLE jobs(
                id TEXT PRIMARY KEY,options TEXT NOT NULL,status TEXT NOT NULL,stage TEXT NOT NULL,
                message TEXT NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL,
                started_at TEXT,finished_at TEXT,shot TEXT,video TEXT,receipt TEXT)""")
        jobs = Jobs(self.runtime)
        key, options = settings(self.payload)
        jobs.create(key, options)
        dest = jobs.files / key / "master.mp4"
        dest.parent.mkdir()
        dest.write_bytes(b"source")
        jobs.update(key, "master_ready", "ready", artifact=("master", dest))
        self.assertEqual(Jobs(self.runtime).output(key, "master"), dest.resolve())
        self.assertEqual(jobs.get(key)["media"]["master_url"], f"/jobs/{key}/master")


if __name__ == "__main__":
    unittest.main()
