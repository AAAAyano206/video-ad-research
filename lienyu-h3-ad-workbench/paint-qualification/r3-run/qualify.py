"""Freeze anonymous scores, then audit and publish the prespecified nine-clip R3 outcome."""

import argparse
import importlib.util
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from protocol import (
    CONFIG,
    EXP,
    R2,
    RUNS,
    STATE,
    cases,
    lock_record,
    read_json,
    require,
    sha256,
    write_json,
)

ARMS = {
    "target": "纯 H3 目标方向",
    "automatic": "全自动",
    "annotated-reference": "AI 补标原规则",
    "annotated": "AI 补标修订规则",
    "annotated-random": "同蒙版随机方向",
}
LABELS = "JKLMN"
FIELDS = ("target", "stable", "body", "scene", "camera", "other")
FIELD_NAMES = ("蓝漆", "稳定完整", "车身", "场景", "机位", "保护部件")
SCENES = {
    "overcast-tram-depot": "阴天电车场",
    "sunlit-glass-arcade": "暖光玻璃廊道",
    "covered-ferry-exit": "码头出口",
}
REVIEW = STATE / "results/review"
LOCK = REVIEW / "locked-scores.json"


def original_scorer():
    spec = importlib.util.spec_from_file_location("r2_scoring", R2 / "summarize_review.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def blind_lock():
    index = read_json(REVIEW / "blind/index.json")
    labels = {case["id"]: case["candidates"] for case in index["cases"]}
    require(
        len(index["cases"]) == 9 and set(labels) == {f"Q{i:02}" for i in range(1, 10)},
        "need nine blind case IDs",
    )
    require(
        all(len(v) == 5 and set(v) == set(LABELS) for v in labels.values()),
        "need five anonymous candidates per clip",
    )
    require(
        index["strict_fields"] == EXP["acceptance"]["strict_fields"], "blind panel has different criteria"
    )
    expected = {(name, label) for name in labels for label in LABELS}
    scorer = original_scorer()
    scores = []
    files = [REVIEW / "blind/index.json"]
    for i in (1, 2):
        path = REVIEW / f"reviewer-{i}.csv"
        scores.append(scorer.ratings(path, expected))
        files.append(path)
    adjudication = REVIEW / "adjudication.json"
    if adjudication.exists():
        files.append(adjudication)
        for code, decisions in read_json(adjudication).items():
            key = tuple(code.split("/"))
            require(key in expected, f"unknown adjudication row {code}")
            for field, record in decisions.items():
                require(
                    field in FIELDS and scores[0][key][field] != scores[1][key][field],
                    f"unexpected adjudication {code}/{field}",
                )
                require(
                    record["score"] in {"P", "F", "U"} and record["reason"].strip(), "invalid adjudication"
                )
    for name in sorted(labels):
        files.extend(REVIEW / "blind" / name / f"{label}.mp4" for label in ["BASE", *LABELS])
    return {
        "design_sha256": sha256(CONFIG),
        "cases": 9,
        "candidates_per_case": 5,
        "fields": list(FIELDS),
        "review_files": {str(p.relative_to(REVIEW)): sha256(p) for p in files},
    }


def lock_scores():
    lock_record(LOCK, blind_lock())
    print(LOCK)


def decoded_hashes(path):
    result = {}
    options = {
        "video_rgb": ["-map", "0:v:0", "-pix_fmt", "rgb24", "-c:v", "rawvideo"],
        "audio_pcm": ["-map", "0:a:0", "-c:a", "pcm_s16le"],
    }
    for name, stream in options.items():
        line = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                *stream,
                "-f",
                "hash",
                "-hash",
                "sha256",
                "-",
            ],
            text=True,
        ).strip()
        require(line.startswith("SHA256="), f"could not hash {name} for {path}")
        result[name] = line.removeprefix("SHA256=")
    return result


def audit_media(key, panel_hashes):
    expected = {c["id"]: c for c in cases()}
    require(
        len(key) == len(expected) == 9 and {v["case"] for v in key.values()} == set(expected),
        "key does not represent the complete registered cohort",
    )
    frozen = read_json(STATE / "source-annotation-freeze.json")
    require(frozen["design_sha256"] == sha256(CONFIG), "source annotation freeze refers to a different study")
    identifiers = set()
    evidence = {}
    a0_streams = {}
    for blind_id, record in sorted(key.items()):
        name = record["case"]
        mapping = record["mapping"]
        require(
            set(mapping) == set(LABELS) and set(mapping.values()) == set(ARMS),
            f"invalid arm mapping {blind_id}",
        )
        hashes = record["sha256"]
        require(set(hashes) == {"base", *ARMS}, f"incomplete panel hashes for {blind_id}")
        receipts = {}
        for role in (
            "base",
            "replay",
            "target",
            "random",
            "automatic",
            "annotated-reference",
            "annotated",
            "annotated-random",
        ):
            folder = RUNS / (name + "--" + role)
            path = folder / "receipt.json"
            item = read_json(path)
            require(
                item["video_sha256"] == sha256(folder / "video.mp4"), f"media receipt mismatch: {name}/{role}"
            )
            if role in hashes:
                require(item["video_sha256"] == hashes[role], f"media changed after blinding: {name}/{role}")
            receipts[role] = item
            if role in ("base", "replay", "target", "random"):
                require(
                    item["status"] == "completed" and item["seed"] == expected[name]["seed"],
                    f"generation mismatch: {name}/{role}",
                )
                require(item["prompt_id"] not in identifiers, "duplicated H3 request")
                identifiers.add(item["prompt_id"])
                if role != "base":
                    require(item["replay_received_prompt"] is False, f"replay received prompt: {name}/{role}")
                    for field in ("noise", "latent"):
                        require(
                            item["payloads"][field] == receipts["base"]["payloads"][field],
                            f"initial state changed: {name}/{role}/{field}",
                        )
            else:
                donor = "random" if role == "annotated-random" else "target"
                require(
                    item["source_sha256"] == hashes["base"]
                    and item["donor_sha256"] == receipts[donor]["video_sha256"],
                    f"wrong source or donor: {name}/{role}",
                )
                require(
                    item["source_audio_preserved"] is True and item["source_frames"] == 144,
                    f"invalid protected stream receipt: {name}/{role}",
                )
        require(receipts["base"]["payloads"] == receipts["replay"]["payloads"], "A0 changed original input")
        require(
            read_json(RUNS / (name + "--replay") / "decoded-hashes.json") == {"v": True, "a": True},
            f"A0 decoded verification missing: {name}",
        )
        base_streams = decoded_hashes(RUNS / (name + "--base") / "video.mp4")
        require(
            base_streams == decoded_hashes(RUNS / (name + "--replay") / "video.mp4"),
            f"A0 decoded streams differ from the source: {name}",
        )
        a0_streams[name] = base_streams
        require(
            frozen["source_videos"][name] == hashes["base"]
            and receipts["annotated"]["source_annotations_sha256"] == frozen["annotations"][name],
            f"frozen source-annotation mismatch: {name}",
        )
        require(
            receipts["annotated"]["mask_sha256"] == receipts["annotated-random"]["mask_sha256"],
            f"unequal random mask: {name}",
        )
        for label in ("BASE", *LABELS):
            rel = f"blind/{blind_id}/{label}.mp4"
            require(panel_hashes[rel] == sha256(REVIEW / rel), f"anonymous media changed: {rel}")
        evidence[name] = {r: x["video_sha256"] for r, x in receipts.items()}
    return {
        "original_h3_requests": len(identifiers),
        "a0_exact_rgb_pcm": len(a0_streams),
        "a0_stream_hashes": a0_streams,
        "verified_videos": evidence,
        "source_annotation_freeze_sha256": sha256(STATE / "source-annotation-freeze.json"),
    }


def statistics(report):
    gate = {}
    for method, label in ARMS.items():
        rows = [r for r in report["rows"] if r["method"] == method]
        require(len(rows) == len({r["source_case"] for r in rows}) == 9, f"incomplete {method}")
        for row in rows:
            require(
                row["strict"] == all(row[k] == "P" for k in FIELDS), "strict grade disagrees with six fields"
            )
        passed = sum(row["strict"] for row in rows)
        require(passed == report["groups"][method]["strict"], "strict score mismatch")
        by_scene = {}
        for scene in SCENES:
            selected = [r for r in rows if r["source_case"].rsplit("-", 1)[0] == scene]
            require(len(selected) == 3, f"scene count mismatch: {scene}")
            by_scene[scene] = {"n": 3, "strict": sum(r["strict"] for r in selected)}
        gate[method] = {
            "label": label,
            "n": 9,
            "strict": passed,
            "by_scene": by_scene,
            "fields": {f: {v: sum(r[f] == v for r in rows) for v in ("P", "F", "U")} for f in FIELDS},
            "failed_cases": {
                r["source_case"]: {f: r[f] for f in FIELDS if r[f] != "P"} for r in rows if not r["strict"]
            },
        }
    return gate


def font(size):
    for candidate in (
        os.environ.get("R3_FIGURE_FONT"),
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        if candidate and Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    raise ValueError("Set R3_FIGURE_FONT to an installed CJK font")


def matrix(rows, file):
    primary = {r["source_case"]: r for r in rows if r["method"] == "annotated"}
    auto = {r["source_case"]: r for r in rows if r["method"] == "automatic"}
    img = Image.new("RGB", (1120, 490), "white")
    pen = ImageDraw.Draw(img)
    ink, green = "#17394A", "#006F73"
    pen.text((20, 12), "R3 九条留出镜头的严格判定", font=font(28), fill=ink)
    pen.text((21, 54), "六项为 AI 源片补标修订组。P 通过，F 失败，U 无法确认。", font=font(19), fill=ink)
    xs = [338, 448, 558, 657, 754, 854, 968, 1066]
    headers = [*FIELD_NAMES, "主组", "自动组"]
    for x, title in zip(xs, headers):
        pen.text((x, 91), title, font=font(19), fill=ink, anchor="mm")
    for i, item in enumerate(cases()):
        name = item["id"]
        row = primary[name]
        y = 127 + i * 39
        if i % 2 == 0:
            pen.rectangle((6, y - 17, 1112, y + 17), fill="#F2F5F6")
        pen.text(
            (18, y),
            f"{SCENES[name.rsplit('-', 1)[0]]}   {item['seed']}",
            font=font(20),
            fill=ink,
            anchor="lm",
        )
        vals = [row[k] for k in FIELDS] + [
            "通过" if row["strict"] else "未过",
            "通过" if auto[name]["strict"] else "未过",
        ]
        for x, s in zip(xs, vals):
            color = green if s in {"P", "通过"} else ("#B6542D" if s in {"F", "未过"} else "#675D39")
            pen.text((x, y), s, font=font(20), fill=color, anchor="mm")
    img.save(file)


def source_plate(rows, file):
    by_case = {r["source_case"]: r for r in rows if r["method"] == "annotated"}
    img = Image.new("RGB", (1336, 668), "white")
    pen = ImageDraw.Draw(img)
    ink = "#17394A"
    pen.text((20, 10), "同一帧的原片与修订组", font=font(30), fill=ink)
    pen.text((356, 19), "每列取该场景首个预注册种子，截取第 72 帧（从 0 计）", font=font(21), fill=ink)
    pen.text((18, 220), "原片", font=font(27), fill=ink, anchor="lm")
    pen.text((18, 470), "AI 源片", font=font(25), fill=ink, anchor="lm")
    pen.text((18, 503), "补标修订", font=font(25), fill=ink, anchor="lm")
    pen.text((18, 641), "整段判定", font=font(23), fill=ink, anchor="lm")
    for column, scene in enumerate(SCENES):
        name = min(c["id"] for c in cases() if c["id"].rsplit("-", 1)[0] == scene)
        x = 130 + column * 400
        center = x + 192
        pen.text((center, 72), f"{SCENES[scene]}　{name.rsplit('-', 1)[1]}", font=font(25), fill=ink, anchor="mm")
        for row, role in enumerate(("base", "annotated")):
            path = RUNS / (name + "--" + role) / "video.mp4"
            payload = subprocess.check_output(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-vf",
                    "select=eq(n\\,72)",
                    "-frames:v",
                    "1",
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "-",
                ]
            )
            require(len(payload) == 384 * 256 * 3, f"invalid extracted frame: {name}/{role}")
            img.paste(Image.frombytes("RGB", (384, 256), payload), (x, 95 + row * 264))
        passed = by_case[name]["strict"]
        pen.text((center, 641), "通过" if passed else "未通过", font=font(23),
                 fill="#006F73" if passed else "#A64726", anchor="mm")
    img.save(file, quality=94)


def release():
    require(
        LOCK.is_file() and read_json(LOCK) == blind_lock(),
        "freeze complete anonymous reviews before unblinding",
    )
    key = read_json(REVIEW / "group-key.json")["cases"]
    hashes = read_json(REVIEW / "panel-hashes.json")
    require(sha256(REVIEW / "group-key.json") == hashes["group-key.json"], "stored group key has changed")
    media = audit_media(key, hashes)
    final = REVIEW / "qualification"
    with tempfile.TemporaryDirectory(dir=REVIEW) as tmp:
        out = Path(tmp) / "qualification"
        out.mkdir()
        score_root = Path(tmp) / "score"
        score_root.mkdir()
        for name in ("group-key.json", "reviewer-1.csv", "reviewer-2.csv", "adjudication.json"):
            if (REVIEW / name).is_file():
                shutil.copy(REVIEW / name, score_root / name)
        original_scorer().summarize(score_root)
        report = read_json(score_root / "report.json")
        if (REVIEW / "report.json").is_file():
            require(
                report == read_json(REVIEW / "report.json"), "R2 summary differs from rescoring locked inputs"
            )
        methods = statistics(report)
        threshold = EXP["acceptance"]["advance_to_full_ad_at"]
        target = EXP["acceptance"]["target"]
        primary = methods["annotated"]["strict"]
        require((threshold, target) == (8, 9), "unexpected prespecified gate")
        write_json(
            out / "gate.json",
            {
                "study": EXP["id"],
                "primary": "annotated",
                "primary_annotation": "AI source-only polygon labels",
                "n": 9,
                "unit": "six-second clip",
                "primary_strict": primary,
                "advance_at": threshold,
                "target": target,
                "advance_to_full_ad_trial": primary >= threshold,
                "all_nine_strict": primary == target,
                "whole_ads_scored": 0,
                "methods": methods,
                "media": media,
                "score_lock_sha256": sha256(LOCK),
                "unresolved_fields": report["unresolved_fields"],
                "disagreed_fields": report["disagreed_fields"],
            },
        )
        shutil.copy(score_root / "report.json", out / "report.json")
        matrix(report["rows"], out / "matrix.png")
        source_plate(report["rows"], out / "paired-frames.jpg")
        if final.exists():
            require(
                all(sha256(final / p.name) == sha256(p) for p in out.iterdir()),
                "published qualification differs",
            )
        else:
            out.rename(final)
    print(final)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("lock", "release"))
    args = ap.parse_args()
    (lock_scores if args.stage == "lock" else release)()
