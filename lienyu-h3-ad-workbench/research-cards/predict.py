"""Freeze a role-specific plan from a versioned knowledge card before rendering."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
LIB = HERE / "library"


def read(path):
    return json.loads(path.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path, data):
    payload = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()
    if path.exists() and path.read_bytes() != payload:
        raise ValueError(f"frozen prediction differs: {path}")
    if not path.exists():
        path.write_bytes(payload)


def check_evidence(expected, paths):
    if set(expected) != set(paths) or any(
        sha(v) != expected[k] for k, v in paths.items()
    ):
        return "evidence_changed"
    return "ok"


def native_frame(v):
    if re.fullmatch(r"[0-9]+f", v or "") is None:
        raise ValueError("card requires an explicit frame expression")
    return int(v[:-1])


def plan(path, tool_version, changes_audio, source="tail"):
    card = read(LIB / "tail-visual-range-v2.json")
    if card["tool_version"] != tool_version or changes_audio:
        return {"status": "outside_scope"}
    # This reads the fixed, explicit-frame subset documented in the card. Hypit still compiles the original SVML.
    markup = re.sub(r"(<\/?)([a-z][a-z0-9]*):", r"\1\2_", path.read_text())
    markup = re.sub(r"=\{([^{}]+)\}", r'="{\1}"', markup)
    try:
        root = ET.fromstring(markup)
        visual = root.findall("visual_Track")
        if len(visual) != 1:
            raise ValueError("visual layers are outside this card")
        layers = visual[0].findall("visual_Clip")
        if len(layers) != 3 or any(el.tag != "visual_Clip" for el in visual[0]):
            raise ValueError("card requires three picture layers")
        norm = next(
            e
            for e in root.findall("mediaop_Normalize")
            if e.attrib["source"] == "{" + source + ".video}"
        )
        if norm.get("audio") != "none":
            raise ValueError("changed source also has sound")
        key = "{" + norm.attrib["id"] + ".media}"
        picked = [v for v in layers if v.get("media") == key]
        if len(picked) != 1:
            raise ValueError("ambiguous media usage")
        clip = picked[0]
        z = int(clip.get("z", "0"))
        if any(int(v.get("z", "0")) >= z for v in layers if v is not clip):
            raise ValueError("tail is not topmost")
        timeline_key, window = clip.get("during", "").strip("{}").split(".")
        timeline = next(
            v for v in root.findall("time_Timeline") if v.get("id") == timeline_key
        )
        if visual[0].get("timeline") != "{" + timeline_key + ".timeline}":
            raise ValueError("unexpected timeline binding")
        windows = {
            w.attrib["id"]: (
                native_frame(w.attrib["from"]),
                native_frame(w.attrib["for"]),
            )
            for w in timeline.findall("time_Window")
        }
        motionid = clip.get("motion", "").strip("{}")
        motion = next(
            v for v in root.findall("visual_Motion") if v.get("id") == motionid
        )
        poses = motion.findall("visual_Pose")
        if not (
            len(poses) == 3
            and poses[0].get("at") == "start"
            and float(poses[0].get("opacity", "0")) > 0
            and poses[0].get("easing") == "linear"
            and poses[1].get("opacity") == "1"
            and poses[-1].get("at") == "end"
            and poses[-1].get("opacity") == "1"
        ):
            raise ValueError("unknown visibility envelope")
        start, length = windows[window]
        end = start + length
        if end != native_frame(timeline.attrib["end"]):
            raise ValueError("changed layer is not final")
        other = [
            windows[v.attrib["during"].strip("{}").split(".")[1]]
            for v in layers
            if v is not clip
        ]
        last_other = max(s + n for s, n in other)
        if not start <= last_other < end:
            raise ValueError("unexpected overlap pattern")
        return {
            "status": "matched",
            "clip": clip.attrib["id"],
            "window": window,
            "first": start,
            "end": end,
            "last_other_window_end": last_other,
            "positive_alpha": float(poses[0].get("opacity")),
        }
    except (ValueError, KeyError, StopIteration, TypeError, ET.ParseError):
        return {"status": "outside_scope"}


def freeze(template, out):
    out.mkdir(parents=True, exist_ok=True)
    cards = sorted(LIB.glob("*.json"))
    versions = [read(p) for p in cards]
    if [c["revision"] for c in versions if c["status"] == "active"] != [2]:
        raise ValueError("ambiguous active card")
    evidence = {str(c["revision"]): HERE.parent / c["source"] for c in versions}
    if (out / "source-lock.json").is_file():
        expected = read(out / "source-lock.json")
    else:
        expected = {k: sha(v) for k, v in evidence.items()}
        write(out / "source-lock.json", expected)
    assert check_evidence(expected, evidence) == "ok"
    current = plan(template, "0.3.3", False)
    assert current["status"] == "matched"
    historical = read(evidence["2"])["browser"]["first_changed_0based"]
    counterfactual = {**expected, "2": "0" * 64}
    negatives = {
        "unmeasured_version": plan(template, "0.3.4", False)["status"],
        "audio_changed": plan(template, "0.3.3", True)["status"],
        "altered_digest": check_evidence(counterfactual, evidence),
    }
    assert list(negatives.values()) == [
        "outside_scope",
        "outside_scope",
        "evidence_changed",
    ]
    record = {
        "study": "replay-versioned-research-card-on-unseen-dissolve",
        "source_template_sha256": sha(template),
        "card_sha256": {p.name: sha(p) for p in cards},
        "evidence": expected,
        "active_card": 2,
        "historical_card": 1,
        "intended_domain": "browser images before H.264",
        "current": current,
        "predictions": {
            "parameterized": [current["first"], current["end"]],
            "copied_previous_frame_constant": [historical, current["end"]],
            "hard_cut_rule_misapplied": [
                current["last_other_window_end"],
                current["end"],
            ],
        },
        "negative_controls": negatives,
        "role_access": {
            "new_executor": ["active_card", "new_template"],
            "reviewer": ["frozen_prediction", "red_pngs", "blue_pngs"],
            "archivist": ["previous_revisions", "source_documents", "hashes"],
        },
    }
    write(out / "prediction.json", record)
    print(record["predictions"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("template", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    freeze(a.template, a.out)
