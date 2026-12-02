import hashlib
import json
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from engine.prompt_archive import package
from engine.prompt_batch import get_master, normalize, plan
from engine.prompt_remote import identify_graph


class PromptBatchTests(unittest.TestCase):
    def test_admission_and_order_coverage(self):
        for value in (0, 51, -1, True, "50", 1.2):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize({"prompt": "测试", "count": value})
        for value in ("", "   ", None, "a" * 1201):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize({"prompt": value})
        rows = plan(50)
        self.assertEqual(len({(x["city"], x["format"], x["edit"]) for x in rows}), 50)
        self.assertEqual(sum(x["seconds"] * 24 for x in rows), 13680)
        self.assertEqual(plan(1), rows[:1])
        for row in rows:
            self.assertEqual(row["source_ranges"], row["audio_ranges"])
            self.assertEqual(
                sum(b - a for a, b in row["source_ranges"]), row["seconds"]
            )

    def test_ambiguous_ack_uses_persisted_tag_or_exclusive_prefix(self):
        key = str(uuid.uuid4())
        g = {"16": {"inputs": {"filename_prefix": f"h3-prompt50/{key}/master"}}}
        tagged = [0, "actual", {}, {"h3_local_task_id": key}]
        fallback = [0, "actual", g, {}]
        unrelated = [0, "other", {}, {"h3_local_task_id": "other"}]
        self.assertEqual(identify_graph([tagged, fallback, unrelated], key), "actual")
        self.assertEqual(identify_graph([fallback, unrelated], key), "actual")
        self.assertIsNone(identify_graph([unrelated], key))
        with self.assertRaises(RuntimeError):
            identify_graph([tagged, [0, "different", g, {}]], key)

    def test_cached_master_validated_before_network_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder) / str(uuid.uuid4())
            work.mkdir()
            (work / "master.mp4").write_bytes(b"video")
            stamp = {
                "prompt": "汽车",
                "seed": 123,
                "video_sha256": hashlib.sha256(b"video").hexdigest(),
            }
            (work / "master-receipt.json").write_text(json.dumps(stamp))
            with patch("engine.prompt_batch.native_call", side_effect=AssertionError):
                self.assertEqual(get_master(work, stamp, lambda *_: None), stamp)
                (work / "master.mp4").write_bytes(b"broken")
                with self.assertRaises(RuntimeError):
                    get_master(work, stamp, lambda *_: None)

    def test_offline_player_contains_only_escaped_user_markup(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / "variants").mkdir()
            (work / "master.mp4").write_bytes(b"master")
            (work / "master-receipt.json").write_text("{}")
            row = plan(1)[0]
            row["file"] = "variants/variant-001.mp4"
            (work / row["file"]).write_bytes(b"variant")
            data = {"variants": [row], "count": 1, "prompt": "<script>evil()</script>"}
            (work / "manifest.json").write_text(json.dumps(data))
            target = package(work, data)
            with ZipFile(target) as archive:
                html = archive.read("index.html").decode()
                self.assertIn("&lt;script&gt;evil()&lt;/script&gt;", html)
                self.assertNotIn("<script>evil()", html)
                self.assertIn(row["file"], archive.namelist())


if __name__ == "__main__":
    unittest.main()
