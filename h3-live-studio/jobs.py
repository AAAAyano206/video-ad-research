"""Persistent state for the live studio. A request id identifies one real model run."""

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

ARTIFACTS = ("shot", "video", "receipt", "master", "bundle")

def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Conflict(Exception):
    pass


class Jobs:
    def __init__(self, runtime: Path):
        self.runtime = runtime
        self.files = runtime / "jobs"
        self.files.mkdir(parents=True, exist_ok=True)
        self.database = runtime / "studio.sqlite3"
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, options TEXT NOT NULL, status TEXT NOT NULL,
                    stage TEXT NOT NULL, message TEXT NOT NULL, created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL, started_at TEXT, finished_at TEXT,
                    shot TEXT, video TEXT, receipt TEXT
                );
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id),
                    at TEXT NOT NULL, stage TEXT NOT NULL, message TEXT NOT NULL, data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS job_events ON events(job_id, seq);
            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(jobs)")}
            for name in ("master", "bundle"):
                if name not in columns:
                    db.execute(f"ALTER TABLE jobs ADD COLUMN {name} TEXT")

    def connect(self):
        db = sqlite3.connect(self.database, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def create(self, key, options):
        job = str(UUID(key))
        encoded = json.dumps(options, sort_keys=True)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT options FROM jobs WHERE id=?", (job,)
            ).fetchone()
            if existing:
                if existing["options"] != encoded:
                    raise Conflict("同一请求号已经绑定另一组镜头参数。")
                return job, False
            t = now()
            db.execute(
                "INSERT INTO jobs(id,options,status,stage,message,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
                (job, encoded, "queued", "queued", "已进入本地制作队列", t, t),
            )
            db.execute(
                "INSERT INTO events(job_id,at,stage,message,data) VALUES(?,?,?,?,?)",
                (job, t, "queued", "已进入本地制作队列", "{}"),
            )
        return job, True

    def update(self, job, stage, message, *, status=None, artifact=None, data=None):
        t = now()
        with closing(self.connect()) as db, db:
            db.execute(
                "UPDATE jobs SET stage=?, message=?, updated_at=? WHERE id=?",
                (stage, message, t, job),
            )
            if status:
                db.execute("UPDATE jobs SET status=? WHERE id=?", (status, job))
                if status == "running":
                    db.execute(
                        "UPDATE jobs SET started_at=COALESCE(started_at,?) WHERE id=?",
                        (t, job),
                    )
                if status in ("succeeded", "failed", "interrupted"):
                    db.execute("UPDATE jobs SET finished_at=? WHERE id=?", (t, job))
            if artifact:
                kind, file = artifact
                if kind not in ARTIFACTS:
                    raise ValueError("未知产物类型")
                relative = (
                    Path(file).resolve().relative_to((self.files / job).resolve())
                )
                if not (self.files / job / relative).is_file():
                    raise FileNotFoundError(relative.name)
                db.execute(f"UPDATE jobs SET {kind}=? WHERE id=?", (str(relative), job))
            db.execute(
                "INSERT INTO events(job_id,at,stage,message,data) VALUES(?,?,?,?,?)",
                (
                    job,
                    t,
                    stage,
                    message,
                    json.dumps(data or {}, ensure_ascii=False, default=str),
                ),
            )

    def requeue_batch(self, job):
        """Claim a failed batch once, including concurrent retry clicks."""
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status, options FROM jobs WHERE id=?", (job,)).fetchone()
            if not row or json.loads(row["options"]).get("mode") != "prompt50":
                raise ValueError("该母版批次不存在。")
            if row["status"] not in ("failed", "interrupted"):
                return False
            t = now()
            msg = "继续原批次，核对已有母版和订单后恢复。"
            db.execute("UPDATE jobs SET status='queued',stage='queued',message=?,updated_at=?,finished_at=NULL WHERE id=?", (msg, t, job))
            db.execute("INSERT INTO events(job_id,at,stage,message,data) VALUES(?,?,?,?,?)", (job,t,"queued",msg,"{}"))
            return True

    def get(self, job):
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
            if not row:
                return None
            result = dict(row)
            result["options"] = json.loads(result["options"])
            result["media"] = {}
            for kind in ARTIFACTS:
                if result.pop(kind):
                    result["media"][kind + "_url"] = f"/jobs/{job}/{kind}"
            records = db.execute(
                "SELECT at,stage,message,data FROM events WHERE job_id=? ORDER BY seq",
                (job,),
            )
            result["events"] = [
                {
                    **json.loads(r["data"]),
                    "at": r["at"],
                    "stage": r["stage"],
                    "message": r["message"],
                }
                for r in records
            ]
            return result

    def ids(self, status=None):
        with closing(self.connect()) as db:
            if status:
                rows = db.execute(
                    "SELECT id FROM jobs WHERE status=? ORDER BY created_at", (status,)
                )
            else:
                rows = db.execute(
                    "SELECT id FROM jobs ORDER BY created_at DESC LIMIT 30"
                )
            return [r["id"] for r in rows]

    def output(self, job, kind):
        if kind not in ARTIFACTS:
            return None
        with closing(self.connect()) as db:
            row = db.execute(f"SELECT {kind} FROM jobs WHERE id=?", (job,)).fetchone()
        if not row or not row[0]:
            return None
        base = (self.files / job).resolve()
        f = (base / row[0]).resolve()
        return f if f.is_relative_to(base) and f.is_file() else None
