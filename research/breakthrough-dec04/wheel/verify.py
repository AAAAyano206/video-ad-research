"""Verify the saved December source-screen evidence without starting any jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FROZEN = ROOT / "research/transfer-validation/wheels"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_adjacent(case):
    readout = case["adjacent"]
    frames = case["adjacent_frames"]
    road = {index: rear for index, rear, _ in frames["road_motion"]}
    stock = dict(frames["stock_motion"])
    for _, rear, front in frames["road_motion"]:
        assert abs(rear) >= .045 and rear * front > 0 and abs(rear - front) <= .10
    assert all(abs(step) >= .045 for step in stock.values())
    assert set(road) <= set(frames["road_transforms"])
    rear_visible = set(frames["rear_visible"])
    front_visible = set(frames["front_visible"])
    assert all(i in rear_visible and i + 1 in rear_visible for i in stock)
    assert all(i in rear_visible & front_visible and i + 1 in rear_visible & front_visible for i in road)
    joint = road.keys() & stock.keys()
    same = sum(road[i] * stock[i] > 0 for i in joint)
    direction_fraction = same / len(joint) if joint else None
    assert (
        len(rear_visible), len(front_visible), len(frames["road_transforms"]),
        len(road), len(stock), len(joint), same, direction_fraction,
    ) == (
        readout["rear_rim_visible_frames"], readout["front_rim_visible_frames"],
        readout["road_transform_pairs"], readout["two_wheel_road_motion_pairs"],
        readout["nonzero_stock_spoke_pairs"], readout["joint_pairs"],
        readout["joint_same_direction_pairs"], readout["joint_same_direction_fraction"],
    )
    gates = (
        len(rear_visible) >= 96, len(road) >= 20, len(stock) >= 12,
        len(joint) >= 8 and same >= .75 * len(joint),
    )
    assert tuple(readout["gates"].values()) == gates
    assert readout["passed_observability"] == all(gates)


def verify_four_frame(result):
    windows = result["measured"]
    assert len({tuple(w["frames"]) for w in windows}) == len(windows)
    for window in windows:
        start, end = window["frames"]
        assert start % 4 == 0 and end == start + 4
        if window["road_rotation_rad"] is not None:
            assert abs(window["road_rotation_rad"]) >= .13
        if window["stock_rotation_rad"] is not None:
            assert .13 <= abs(window["stock_rotation_rad"]) <= .99
            assert window["maximum_polar_correlation"] >= .75
    road = sum(w["road_rotation_rad"] is not None for w in windows)
    stock = sum(w["stock_rotation_rad"] is not None for w in windows)
    joint = [w for w in windows if w["road_rotation_rad"] is not None and w["stock_rotation_rad"] is not None]
    same = sum(w["road_rotation_rad"] * w["stock_rotation_rad"] > 0 for w in joint)
    assert (road, stock, len(joint), same) == (
        result["road_windows"], result["stock_windows"], result["joint_windows"],
        result["matching_direction"],
    )
    gates = (road >= 10, stock >= 10, len(joint) >= 8 and same >= .75 * len(joint))
    assert tuple(result["gates"].values()) == gates
    assert result["pass"] == all(gates)


def verify_input(archive_root, lineage):
    source = archive_root / lineage["source"]
    receipt_path = source.with_name("receipt.json")
    history_path = source.with_name("history.json")
    assert sha256(source) == lineage["source_sha256"]
    assert sha256(receipt_path) == lineage["receipt_sha256"]
    assert sha256(history_path) == lineage["history_sha256"]
    receipt = read(receipt_path)
    history = read(history_path)
    checkpoints = [node["inputs"]["unet_name"] for node in history["prompt"][2].values()
                   if "unet_name" in node.get("inputs", {})]
    assert checkpoints == [lineage["checkpoint"]]
    assert history["status"]["completed"] and history["prompt"][1] == receipt["prompt_id"]
    assert receipt["video_sha256"] == lineage["source_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, help="Also hash-check private source archives against the manifest")
    args = parser.parse_args()
    report = read(HERE / "results.json")
    screen_sha = sha256(FROZEN / "screen.py")
    long_window_sha = sha256(FROZEN / "long_window.py")
    cases = report["cases"]
    for case in cases:
        lineage = case["lineage"]
        assert lineage["screen_sha256"] == screen_sha
        assert lineage["four_frame_screen_sha256"] == long_window_sha
        assert sha256(HERE / lineage["anchors"]) == lineage["annotations_sha256"]
        if args.archive_root:
            verify_input(args.archive_root, lineage)
        verify_adjacent(case)
        verify_four_frame(case["four_frame"])
    assert len({case["case"] for case in cases}) == report["screened_source_count"]
    assert sum(case["adjacent"]["passed_observability"] and case["four_frame"]["pass"]
               for case in cases) == report["both_screens_passed"]
    controls = report["checkpoints"]
    archive_path = ROOT / controls["archival_control_receipt"]
    archive = read(archive_path)
    archive_sha = sha256(archive_path)
    for arm, check in controls["archival_control_checks"].items():
        receipt = archive[arm.split("-")[0]]["arms"][arm]
        assert check["archive_sha256"] == archive_sha
        assert check["file_sha256"] == receipt["hypit"]["output"]["file_sha256"]
        assert check["frames"] == receipt["hypit"]["output"]["decoded_frames"]
        gates = receipt["gates"]
        assert (check["passing_gates"], check["gates"]) == (sum(gates.values()), len(gates))
        assert check["failed_gates"] == [key for key, state in gates.items() if not state]
        tracked_output = FROZEN / "evidence" / (arm + ".mp4")
        if tracked_output.is_file():
            assert sha256(tracked_output) == check["file_sha256"]
    print(f"Verified {len(cases)} frozen source screens and {len(controls['archival_control_checks'])} control receipts.")


if __name__ == "__main__":
    main()
