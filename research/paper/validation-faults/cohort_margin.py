"""Recount the frozen batch under stricter directional-flicker limits."""
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "research/quality-round/body-paint"
THRESHOLDS = ["0", "0.005", "0.02", "0.10", "0.20", "0.50", "1.00"]


def main():
    archive = gzip.decompress((SOURCE / "final-strict-audit.json.gz").read_bytes())
    receipt = json.loads((SOURCE / "cohort-final.json").read_text())
    assert hashlib.sha256(archive).hexdigest() == receipt["quality_sha256"]
    cohorts = json.loads(archive)["variants"]
    assert len(cohorts) == 100
    margins = {}
    for name, row in cohorts.items():
        assert row["automatic_screen_pass"] and all(row["checks"].values())
        measurements = row["motion_aligned_directional_color_diagnostic"]
        thresholds = row["experimental_motion_color_gate"]
        contributions = {}
        for part in ("door", "hood"):
            m, t = measurements[part], thresholds[part]
            assert t["pass"] and t["triplet_coverage_meets_reference"]
            p95 = str(m["p95_directional_rgb_second_difference_p95_across_frames"])
            maximum = str(m["p95_directional_rgb_second_difference_maximum_frame"]["p95_directional_rgb_second_difference"])
            contributions[f"{part}_p95"] = Decimal(str(t["approved_p95_across_frames"])) - Decimal(p95)
            contributions[f"{part}_peak"] = Decimal(str(t["approved_maximum_frame_value"])) - Decimal(maximum)
        margins[name] = contributions
    min_for_case = {name: min(case.values()) for name, case in margins.items()}
    scenario = {cut: {"passing": sum(x >= Decimal(cut) for x in min_for_case.values()),
                      "flagged": sorted(name for name,x in min_for_case.items() if x < Decimal(cut))}
                for cut in THRESHOLDS}
    result = {"audit_archive_sha256": receipt["quality_sha256"], "source_videos": len(margins),
              "what_if_threshold_reduction_code_values": scenario, "min_margin_rgb": str(min(min_for_case.values())),
              "per_order_margins": {name: {k: str(x) for k, x in case.items()} for name, case in margins.items()},
              "model_or_video_exports": 0}
    (HERE / "cohort-margin.json").write_text(json.dumps(result, indent=2)+"\n")
    print({cut: count["passing"] for cut, count in scenario.items()})


if __name__ == "__main__":
    main()
