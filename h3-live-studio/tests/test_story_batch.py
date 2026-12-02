"""Protect the attribute-only batch contract and the receipt of a reviewed master."""

import unittest

from engine.story_batch import ENVIRONMENTS, PAINTS, VEHICLES, plan, storyboard


class StoryBatchTests(unittest.TestCase):
    def test_fifty_distinct_semantic_recipes_share_one_full_time_span(self):
        rows = plan(50)
        identities = {(r["vehicle_id"], r["paint_id"], r["environment_id"]) for r in rows}
        expected = {(v, p, e) for v in VEHICLES for p in PAINTS for e in ENVIRONMENTS}
        self.assertEqual(identities, expected)
        self.assertEqual(plan(3), rows[:3])
        for row in rows:
            self.assertEqual(row["source_ranges"], [[0, 15]])
            self.assertEqual(row["audio_ranges"], [[0, 15]])
            self.assertEqual(row["seconds"] * row["fps"], 360)
            self.assertTrue({"city", "cta", "edit", "theme"}.isdisjoint(row))

    def test_review_can_only_be_inherited_by_the_bound_h3_master(self):
        known = "d2a9abf69839aee887dfb6ac2321759f8c89956b85e3ea98498c861cce15d16d"
        self.assertTrue(storyboard(known)["timeline_verified"])
        unknown = storyboard("a" * 64)
        self.assertFalse(unknown["timeline_verified"])
        self.assertEqual(unknown["source"], "shared_template")


if __name__ == "__main__":
    unittest.main()
