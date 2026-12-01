"""Validate source annotations, freeze them, and derive reference and revised masks."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

from protocol import BOUNDARY, CODE, CONFIG, LABELS, R2, R2_WEIGHTS_SHA256, STATE, cases, check_annotation_freeze, lock_record, read_json, require, sha256, source
from vehicle_edit_lab.files import write_new

KINDS = {"tail_lamp", "other_lamp", "glass", "wheels", "reflection", "occluder", "uncertain"}


def validate(case):
    sys.path.insert(0, str(R2))
    from masks import load_mask_annotations
    path = LABELS / (case + ".json")
    raw = read_json(path)
    require(set(raw) <= {"source_sha256", "foreground", "include", "exclude", "annotated_only",
                         "reviewed_parts", "notes"}, f"{case}: unknown annotation fields")
    require(raw.get("foreground") and raw.get("include"), f"{case}: foreground and paint labels required")
    reviewed = raw.get("reviewed_parts", {})
    require(reviewed.keys() == KINDS, f"{case}: account for each named protected part")
    marked = {p["kind"] for p in raw["exclude"]}
    require(marked <= KINDS, f"{case}: unknown part name")
    for kind in KINDS:
        require(reviewed[kind] == ("marked" if kind in marked else "absent"), f"{case}: missing trace for {kind}")
    normalized = {k: v for k, v in raw.items() if k not in {"reviewed_parts", "notes"}}
    with tempfile.TemporaryDirectory() as directory:
        checked = Path(directory) / "labels.json"
        checked.write_text(json.dumps(normalized))
        return load_mask_annotations(checked, sha256(source(case)), 144)


def rules():
    return {p.name: sha256(p) for p in (CODE / "SOURCE_RULES.md", Path(__file__), R2 / "masks.py",
                                         R2 / "paint_parts.py", R2 / "paint_v2.py", BOUNDARY)}


def freeze():
    for item in cases():
        validate(item["id"])
    record = {"design_sha256": sha256(CONFIG), "rules": rules(),
              "source_videos": {i["id"]: sha256(source(i["id"])) for i in cases()},
              "annotations": {i["id"]: sha256(LABELS / (i["id"] + ".json")) for i in cases()}}
    lock_record(STATE / "source-annotation-freeze.json", record)


def build(case, model, weights):
    import numpy as np
    sys.path.insert(0, str(R2))
    import masks
    import paint_parts
    import paint_v2
    spec = importlib.util.spec_from_file_location("r2_narrow_boundary", BOUNDARY)
    boundary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(boundary)
    annotations = validate(case)
    frames, rate = paint_parts.decode(source(case))
    require(len(frames) == 144 and rate == 24, f"{case}: expected 144 frames at 24 fps")
    raw = masks.build_masks(model, frames, annotations)
    metadata = raw["metadata"]
    weight_hash = sha256(weights)
    label_hash = sha256(LABELS / (case + ".json"))
    common = {"weights_sha256": weight_hash, "annotations_sha256": label_hash, "mask_version": paint_v2.VERSION,
              "source_sha256": annotations["source_sha256"], "direct_detections": raw["direct_detections"]}
    out = STATE / "masks" / case
    out.mkdir(parents=True, exist_ok=True)
    arrays = {k: raw[k].copy() for k in paint_v2.MASK_NAMES}
    def save(group, values):
        path = out / (group + ".npz")
        meta = json.dumps({**metadata, "r3_arm": group}, sort_keys=True)
        data = {**values, **common, "metadata_json": meta}
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                require(set(saved.files) == set(data) and all(np.array_equal(saved[k], v) for k, v in data.items()),
                        f"frozen mask changed: {path}")
        else:
            write_new(path, lambda staged: np.savez_compressed(staged, **data))
        return sha256(path)
    reference = save("reference", arrays)
    recovered = 0
    for i,frame in enumerate(frames):
        hard = paint_parts.annotation_polygons(annotations["exclude"], i, frame.shape[:2])
        candidate, _, _, _ = boundary.boundary_masks(frame, arrays["paint"][i], arrays["foreground"][i], arrays["protected"][i], hard)
        candidate &= ~hard
        recovered += int(candidate.sum())
        arrays["paint"][i] = (arrays["paint"][i].astype(bool) | candidate) & ~hard
        arrays["protected"][i] = (arrays["protected"][i].astype(bool) & ~candidate) | hard
    revised = save("revised", arrays)
    lock_record(out / "receipt.json", {**common, "rules": rules(), "reference": reference,
                "revised": revised, "candidate_pixel_frames": recovered, "source_only": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "build"])
    parser.add_argument("--weights", type=Path, default=os.environ.get("R3_YOLO_WEIGHTS"))
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
        return
    require(check_annotation_freeze()["rules"] == rules(), "source rules changed")
    require(args.weights and args.weights.is_file(), "supply the R2 YOLO weights")
    require(sha256(args.weights) == R2_WEIGHTS_SHA256, "detector differs from archived R2 weights")
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(STATE / "yolo"))
    model = YOLO(str(args.weights))
    for item in cases():
        build(item["id"], model, args.weights)


if __name__ == "__main__":
    main()
