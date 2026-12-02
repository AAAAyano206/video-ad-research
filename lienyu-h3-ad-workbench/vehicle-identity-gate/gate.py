"""Check registered source windows against a specific vehicle order before assembly."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assess_order(target_sku, shots, registry=None, *, hero_finish=None, required_views=()):
    """Return an identity decision for reviewed images/video intervals. End frames are exclusive."""
    if registry is None:
        registry = json.loads((HERE / "registry.json").read_text(encoding="utf8"))
    assets = {row["sha256"]: row for row in registry["assets"]}
    reasons = []
    verdicts = []
    views = set()
    anchored_in_vehicle = False
    if target_sku not in registry["catalog"]:
        reasons.append(("review", "unknown_target_sku"))

    def fail(number, status, code):
        reasons.append((status, code))
        verdicts.append({"shot": number, "status": status, "reason": code})

    for number, shot in enumerate(shots):
        try:
            checksum = file_digest(shot["asset"])
        except (KeyError, OSError, TypeError):
            fail(number, "review", "source_unavailable")
            continue
        asset = assets.get(checksum)
        if asset is None:
            fail(number, "review", "unreviewed_source_bytes")
            continue
        start = shot.get("start_frame", 0)
        end = shot.get("end_frame", asset["frames"])
        if (type(start) is not int or type(end) is not int
                or not (0 <= start < end <= asset["frames"])):
            fail(number, "review", "invalid_source_window")
            continue
        span = next((s for s in asset["spans"] if s["start"] <= start and end <= s["end"]), None)
        if span is None:
            fail(number, "review", "window_crosses_reviewed_shot_boundary")
            continue
        if shot.get("role") != span["role"]:
            fail(number, "reject", "source_role_conflicts_with_order")
            continue
        if span["role"] == "vehicle":
            if target_sku in registry["catalog"] and span["sku"] != target_sku:
                fail(number, "reject", "vehicle_model_conflict")
                continue
            if hero_finish is not None and span["finish"] != hero_finish:
                fail(number, "reject", "hero_finish_conflict")
                continue
            if span["body"]:
                anchored_in_vehicle = True
            views.add(span["view"])
        verdicts.append({"shot": number, "status": "pass", "asset_id": asset["id"],
                         "source_sha256": checksum, "window": [start, end], "view": span["view"],
                         "visible": span["visible"]})
    if not anchored_in_vehicle:
        reasons.append(("review", "no_identity_bearing_vehicle_view"))
    if not set(required_views).issubset(views):
        reasons.append(("review", "missing_requested_view"))
    status = next((s for s in ("reject", "review") if any(r[0] == s for r in reasons)), "pass")
    return {"status": status, "reasons": sorted({r[1] for r in reasons}), "shots": verdicts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order", type=Path, help="JSON with target_sku, shots, optional hero_finish and required_views")
    args = parser.parse_args()
    order = json.loads(args.order.read_text(encoding="utf8"))
    for shot in order["shots"]:
        shot["asset"] = args.order.parent / shot["asset"]
    result = assess_order(**order)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit({"pass": 0, "reject": 2, "review": 3}[result["status"]])
