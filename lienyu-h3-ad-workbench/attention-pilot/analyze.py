#!/usr/bin/env python3
"""Audit frozen H3 Q/K shadow samples without changing model outputs.

Expected layout::

    results/samples/<case>--<role>/**/*.npz

where ``role`` is ``capture-a``, ``capture-b`` or ``target``.  The physical
files follow ``h3-token-qk-shadow.v1`` and may be split across sequence-
parallel ranks.  The analyzer merges them by (target flat index, head), then
uses only the sparse, video-only samples.  It never estimates wall-clock speed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
DEFAULT_RAW = HERE / "results" / "samples"
DEFAULT_OUT = HERE / "results" / "analysis"
DEFAULT_DESIGN = HERE / "results" / "design.json"
DEFAULT_STREAM_AUDIT = HERE / "results" / "stream-audit.json"
ROLES = ("capture-a", "capture-b", "target")
BLOCKS = (0, 25, 49)
STEPS = (0, 1, 2, 3)
AXES = ("time", "vertical", "horizontal")
THRESHOLDS = (1e-4, 1e-3, 1e-2)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"expected a JSON object: {path}")
    return value


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(staged, path)


def load_sample(path: Path) -> dict:
    sidecar = path.with_suffix(".json")
    require(sidecar.is_file(), f"missing metadata sidecar: {sidecar}")
    metadata = read_json(sidecar)
    require(metadata.get("schema") == "h3-token-qk-shadow.v1", f"unsupported sample schema: {sidecar}")
    require(metadata.get("npz_sha256") == sha256(path), f"NPZ hash differs from sidecar: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"qk", "qk_bits", "head", "target_flat_index", "global_sequence_index",
                    "segment", "t_y_x", "pair_flat", "anchors"}
        require(required <= set(archive.files), f"missing arrays in {path}: {sorted(required - set(archive.files))}")
        values = {name: archive[name] for name in required}
    qk = values["qk"]
    bits = values["qk_bits"]
    n = qk.shape[0]
    require(qk.ndim == 3 and qk.shape[1] == 2 and qk.shape[2] == metadata.get("head_dim"),
            f"invalid Q/K shape: {path}")
    require(bits.shape == qk.shape and np.issubdtype(bits.dtype, np.unsignedinteger), f"invalid exact bits: {path}")
    for field in ("head", "target_flat_index", "global_sequence_index", "segment"):
        require(values[field].shape == (n,) and np.issubdtype(values[field].dtype, np.integer),
                f"invalid {field}: {path}")
    require(values["t_y_x"].shape == (n, 3) and np.issubdtype(values["t_y_x"].dtype, np.integer),
            f"invalid coordinates: {path}")
    require(values["pair_flat"].ndim == 2 and values["pair_flat"].shape[1] == 4,
            f"invalid pair plan: {path}")
    require(values["anchors"].ndim == 2 and values["anchors"].shape[1] == 4,
            f"invalid anchors: {path}")
    require(np.isfinite(qk).all(), f"non-finite Q/K sample: {path}")
    require(set(np.unique(values["head"]).tolist()) <= set(metadata.get("heads", [])), f"unexpected head: {path}")
    return {**values, "metadata": metadata, "path": path, "sidecar": sidecar}


def merge_samples(samples: list[dict], label: str) -> dict:
    """Join one logical block/step captured by one or more SP ranks."""
    require(samples, f"no physical samples for {label}")
    heads = np.asarray(samples[0]["metadata"]["heads"], dtype=np.int64)
    require(heads.shape == (2,) and len(set(heads.tolist())) == 2, f"expected two sampled heads: {label}")
    ignored = {"rank", "shard", "local_selected_locations", "npz_sha256"}
    baseline = {k: v for k, v in samples[0]["metadata"].items() if k not in ignored}
    pair_plan = samples[0]["pair_flat"]
    anchors = samples[0]["anchors"]
    rows = {}
    for sample in samples:
        observed = {k: v for k, v in sample["metadata"].items() if k not in ignored}
        require(observed == baseline, f"logical metadata differs across ranks: {label}")
        require(np.array_equal(sample["pair_flat"], pair_plan) and np.array_equal(sample["anchors"], anchors),
                f"selection plan differs across ranks: {label}")
        for index in range(len(sample["qk"])):
            key = int(sample["target_flat_index"][index]), int(sample["head"][index])
            value = (int(sample["global_sequence_index"][index]), int(sample["segment"][index]),
                     tuple(sample["t_y_x"][index].tolist()), sample["qk"][index], sample["qk_bits"][index])
            if key in rows:
                old = rows[key]
                require(old[:3] == value[:3] and np.array_equal(old[3], value[3]) and np.array_equal(old[4], value[4]),
                        f"overlapping SP samples disagree at {key}: {label}")
            else:
                rows[key] = value
    flats = sorted({flat for flat, _ in rows})
    require(len(flats) >= 4, f"logical sample has too few unique coordinates: {label}")
    require(set(rows) == {(flat, int(head)) for flat in flats for head in heads},
            f"not every selected location has both heads after SP merge: {label}")
    metadata = dict(baseline)
    metadata["physical_files"] = len(samples)
    metadata["ranks"] = sorted({int(s["metadata"].get("rank", 0)) for s in samples})
    qk = np.stack([[rows[flat, int(head)][3] for head in heads] for flat in flats])
    qk_bits = np.stack([[rows[flat, int(head)][4] for head in heads] for flat in flats])
    coords = np.asarray([rows[flat, int(heads[0])][2] for flat in flats], dtype=np.int64)
    indices = np.asarray([rows[flat, int(heads[0])][0] for flat in flats], dtype=np.int64)
    segments = np.asarray([rows[flat, int(heads[0])][1] for flat in flats], dtype=np.int64)
    flat_to_row = {flat: row for row, flat in enumerate(flats)}
    grid_t, grid_y, grid_x = metadata["video_grid_t_y_x"]
    require(all(0 <= t < grid_t and 0 <= y < grid_y and 0 <= x < grid_x for t, y, x in coords.tolist()),
            f"sample coordinate lies outside declared video grid: {label}")
    require(all(flat == t * grid_y * grid_x + y * grid_x + x
                for flat, (t, y, x) in zip(flats, coords.tolist())),
            f"flat index does not map to declared video grid: {label}")
    video_ranges = [range(start, stop) for start, stop in metadata["video_segments"]]
    require(all(any(index in span for span in video_ranges) for index in indices.tolist()),
            f"sample global index lies outside target video segments: {label}")
    relation_pairs = {axis: [] for axis in AXES}
    anchor_rows = []
    for _, relation, query, key in pair_plan.tolist():
        if relation == 0:
            require(query == key and query in flat_to_row, f"invalid self pair in plan: {label}")
            anchor_rows.append(flat_to_row[query])
        else:
            require(query in flat_to_row and key in flat_to_row, f"planned pair endpoint missing after SP merge: {label}")
            source_coord = coords[flat_to_row[query]]
            key_coord = coords[flat_to_row[key]]
            expected = source_coord.copy()
            expected[relation - 1] += 1
            require(np.array_equal(key_coord, expected), f"planned relation does not follow its declared axis: {label}")
            relation_pairs[AXES[relation - 1]].append((flat_to_row[query], flat_to_row[key]))
    require(all(relation_pairs.values()), f"missing one or more planned relation axes: {label}")
    require(len(anchor_rows) == len(anchors) and len(set(anchor_rows)) == len(anchor_rows),
            f"anchor plan does not map one-to-one to sampled rows: {label}")
    return {"q": qk[:, :, 0], "k": qk[:, :, 1], "q_bits": qk_bits[:, :, 0],
            "k_bits": qk_bits[:, :, 1], "coords": coords, "indices": indices, "segments": segments,
            "flats": np.asarray(flats), "heads": heads, "relation_pairs": relation_pairs,
            "anchor_rows": np.asarray(anchor_rows, dtype=np.int64),
            "metadata": metadata, "paths": [s["path"] for s in samples],
            "sidecars": [s["sidecar"] for s in samples], "path": label}


def discover(root: Path) -> tuple[list[str], dict]:
    require(root.is_dir(), f"sample root does not exist: {root}")
    folders = [path for path in root.iterdir() if path.is_dir()]
    cases = sorted({path.name.removesuffix("--" + role) for path in folders for role in ROLES
                    if path.name.endswith("--" + role)})
    require(len(cases) == 3, f"expected three registered scenes, got {cases}")
    records = {}
    for case in cases:
        for role in ROLES:
            folder = root / f"{case}--{role}"
            require(folder.is_dir(), f"missing role folder: {folder}")
            paths = sorted(folder.glob("**/*.npz"))
            physical = defaultdict(list)
            for path in paths:
                sample = load_sample(path)
                block = int(sample["metadata"]["block"])
                t_bits = int(np.asarray([float(sample["metadata"]["t_v"])], dtype=np.float64).view(np.uint64)[0])
                require(block in BLOCKS, f"unregistered block: {path}")
                require(sample["metadata"].get("request_id") == f"{case}--{role}", f"metadata path mismatch: {path}")
                physical[block, t_bits].append(sample)
            timesteps = sorted({t for _, t in physical})
            require(len(timesteps) == 4 and set(physical) == {(b, t) for b in BLOCKS for t in timesteps},
                    f"expected 12 logical block/step combinations in {folder}, got {sorted(physical)}")
            step_for = {value: index for index, value in enumerate(timesteps)}
            for (block, t_bits), samples in physical.items():
                step = step_for[t_bits]
                key = case, role, block, step
                merged = merge_samples(samples, f"{case}/{role}/block-{block}/step-{step}")
                merged["metadata"]["step"] = step
                records[key] = merged
    return cases, records


def comparable(left: dict, right: dict, label: str) -> None:
    for field in ("coords", "indices", "heads"):
        require(np.array_equal(left[field], right[field]), f"unaligned {field}: {label}")
    structural = ("source_model_sha256", "block", "step", "t_v", "video_grid_t_y_x",
                  "video_segments", "heads", "head_dim", "source_dtype", "world_size")
    for field in structural:
        require(left["metadata"].get(field) == right["metadata"].get(field),
                f"capture structural metadata differs for {field}: {label}")


def relative_l2(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    delta = np.linalg.norm(left.astype(np.float64) - right.astype(np.float64), axis=-1)
    scale = np.maximum(np.linalg.norm(left.astype(np.float64), axis=-1), 1e-12)
    return delta / scale


def summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    require(values.size > 0 and np.isfinite(values).all(), "cannot summarize empty or non-finite values")
    return {"n": int(values.size), "min": float(values.min()), "median": float(np.median(values)),
            "p95": float(np.quantile(values, 0.95)), "max": float(values.max()), "mean": float(values.mean())}


def cosine(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = left.astype(np.float64)
    b = right.astype(np.float64)
    denominator = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.divide((a * b).sum(axis=-1), denominator, out=np.zeros_like(denominator), where=denominator > 0)


def random_pairs(coords: np.ndarray, count: int) -> list[tuple[int, int]]:
    """Fixed far-coordinate control, independent of Q/K values."""
    ordered = sorted(range(len(coords)), key=lambda i: tuple(coords[i].tolist()))
    shift = max(1, len(ordered) // 2)
    candidates = [(ordered[i], ordered[(i + shift) % len(ordered)]) for i in range(len(ordered))]
    candidates = [(a, b) for a, b in candidates if a != b]
    require(candidates, "not enough coordinates for random control")
    return [candidates[i % len(candidates)] for i in range(count)]


def score_error(q: np.ndarray, k: np.ndarray, pairs: list[tuple[int, int]],
                key_rows: np.ndarray) -> dict[str, np.ndarray]:
    """Dense score error when an anchor Q or K row is replaced by its neighbor.

    The Q-side check scores the candidate Q against fixed sampled K rows.  The
    symmetric K-side check scores fixed sampled Q rows against the candidate K.
    This is a simplified neighbor-reuse audit, not a TimeRipple implementation
    or latency result.
    """
    q_errors, k_errors = [], []
    scale = math.sqrt(q.shape[-1])
    for head in range(q.shape[1]):
        keys = k[key_rows, head].astype(np.float64)
        for source, replacement in pairs:
            actual = q[source, head].astype(np.float64) @ keys.T / scale
            approximate = q[replacement, head].astype(np.float64) @ keys.T / scale
            numerator = float(np.square(approximate - actual).sum())
            denominator = max(float(np.square(actual).sum()), 1e-20)
            q_errors.append(numerator / denominator)
            queries = q[key_rows, head].astype(np.float64)
            actual_k = queries @ k[source, head].astype(np.float64) / scale
            approximate_k = queries @ k[replacement, head].astype(np.float64) / scale
            numerator_k = float(np.square(approximate_k - actual_k).sum())
            denominator_k = max(float(np.square(actual_k).sum()), 1e-20)
            k_errors.append(numerator_k / denominator_k)
    q_values = np.asarray(q_errors)
    k_values = np.asarray(k_errors)
    return {"q": q_values, "k": k_values, "combined": np.concatenate((q_values, k_values))}


def paired_drift(left: dict, right: dict) -> dict:
    comparable(left, right, f"{left['path']} vs {right['path']}")
    q_rel = relative_l2(left["q"], right["q"])
    k_rel = relative_l2(left["k"], right["k"])
    both = np.maximum(q_rel, k_rel)
    token_exact = np.logical_and(np.all(left["q_bits"] == right["q_bits"], axis=-1),
                                 np.all(left["k_bits"] == right["k_bits"], axis=-1))
    return {"tokens": int(token_exact.size), "bit_exact": int(token_exact.sum()),
            "bit_exact_fraction": float(token_exact.mean()),
            "relative_l2_max_of_qk": summary(both),
            "below": {str(value): {"count": int((both < value).sum()), "fraction": float((both < value).mean())}
                      for value in THRESHOLDS}}


def aggregate_drift(items: list[dict]) -> dict:
    tokens = sum(item["tokens"] for item in items)
    exact = sum(item["bit_exact"] for item in items)
    return {"tokens": tokens, "bit_exact": exact, "bit_exact_fraction": exact / tokens,
            "all_pairs_exact": exact == tokens,
            "below": {str(t): {"count": sum(item["below"][str(t)]["count"] for item in items),
                                "fraction": sum(item["below"][str(t)]["count"] for item in items) / tokens}
                      for t in THRESHOLDS}}


def adjacency(sample: dict) -> dict:
    result = {}
    all_count = 0
    for axis, name in enumerate(AXES):
        pairs = sample["relation_pairs"][name]
        require(pairs, f"no {name} neighbors in {sample['path']}")
        all_count += len(pairs)
        q_cos = cosine(sample["q"][[a for a, _ in pairs]], sample["q"][[b for _, b in pairs]])
        k_cos = cosine(sample["k"][[a for a, _ in pairs]], sample["k"][[b for _, b in pairs]])
        errors = score_error(sample["q"], sample["k"], pairs, sample["anchor_rows"])
        result[name] = {"coordinate_pairs": len(pairs), "q_cosine": summary(q_cos),
                        "k_cosine": summary(k_cos),
                        "qk_score_relative_squared_error": {kind: summary(values) for kind, values in errors.items()}}
    control_pairs = random_pairs(sample["coords"], all_count)
    control_error = score_error(sample["q"], sample["k"], control_pairs, sample["anchor_rows"])
    q_cos = cosine(sample["q"][[a for a, _ in control_pairs]], sample["q"][[b for _, b in control_pairs]])
    k_cos = cosine(sample["k"][[a for a, _ in control_pairs]], sample["k"][[b for _, b in control_pairs]])
    result["fixed_permuted"] = {"coordinate_pairs": len(control_pairs), "q_cosine": summary(q_cos),
                                 "k_cosine": summary(k_cos),
                                 "qk_score_relative_squared_error": {kind: summary(values) for kind, values in control_error.items()},
                                 "selection": "coordinates sorted lexicographically and shifted by half the sampled rows"}
    return result


def verify_stream_audit(path: Path | None, cases: list[str]) -> dict | None:
    if path is None:
        return None
    audit = read_json(path)
    require(set(audit.get("scenes", {})) == set(cases), "stream audit does not cover the same three scenes")
    expected_roles = {"baseline", *ROLES}
    for case, roles in audit["scenes"].items():
        require(set(roles) == expected_roles, f"stream audit roles differ for {case}")
        for role, value in roles.items():
            require(value.get("rgb_exact") is True and value.get("pcm_exact") is True,
                    f"decoded streams differ for {case}/{role}")
    expected = len(cases) * len(expected_roles)
    require(audit.get("actual_h3_requests") == expected and audit.get("exact_rgb_pcm") == expected,
            "stream request or exact-match count differs")
    return {"path": str(path), "sha256": sha256(path), "verified_cases": len(cases),
            "actual_h3_requests": expected, "exact_rgb_pcm": expected}


def font(size: int) -> ImageFont.FreeTypeFont:
    for candidate in ("/System/Library/Fonts/STHeiti Medium.ttc",
                      "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    raise ValueError("Chinese font required for figure")


def make_figure(result: dict, path: Path) -> None:
    image = Image.new("RGB", (1420, 730), "white")
    draw = ImageDraw.Draw(image)
    ink, teal, orange = "#17394A", "#006F73", "#B6542D"
    draw.text((24, 18), "原 H3 的局部 Q/K，重复运行和车色编辑后变了多少？", font=font(34), fill=ink)
    repeat = result["aggregate"]["repeat"]
    target = result["aggregate"]["target"]
    draw.rounded_rectangle((24, 82, 448, 226), radius=12, fill="#EEF5F5")
    draw.text((48, 101), "同输入重复采样", font=font(25), fill=ink)
    draw.text((48, 145), f"完全相同 {repeat['bit_exact']}/{repeat['tokens']}", font=font(31), fill=teal)
    draw.text((48, 188), "Q/K 均逐元素比较", font=font(19), fill=ink)
    draw.rounded_rectangle((474, 82, 896, 226), radius=12, fill="#FFF3EC")
    draw.text((498, 101), "同噪声车色编辑", font=font(25), fill=ink)
    draw.text((498, 145), f"完全相同 {target['bit_exact']}/{target['tokens']}", font=font(31), fill=orange)
    draw.text((498, 188), f"相对误差 < 1e-2  {target['below']['0.01']['fraction']:.1%}", font=font(19), fill=ink)
    draw.rounded_rectangle((922, 82, 1394, 226), radius=12, fill="#F3F5F6")
    draw.text((946, 101), "结论口径", font=font(25), fill=ink)
    draw.text((946, 145), "只读影子采样", font=font(28), fill=teal)
    draw.text((946, 188), "未替换计算，未测加速", font=font(19), fill=ink)

    axes = [*AXES, "fixed_permuted"]
    names = ["时间相邻", "上下相邻", "左右相邻", "固定乱序"]
    values = result["aggregate"]["adjacency_qk_error_p95"]
    maximum = max(values.values()) or 1.0
    draw.text((24, 270), "相邻 Q 或 K 复用的分数相对平方误差（各组合 95 分位的中位数）", font=font(26), fill=ink)
    for index, (axis, name) in enumerate(zip(axes, names)):
        y = 332 + index * 76
        value = values[axis]
        draw.text((28, y), name, font=font(22), fill=ink)
        width = int(880 * value / maximum)
        draw.rectangle((180, y + 3, 180 + max(2, width), y + 31), fill=teal if axis != "fixed_permuted" else orange)
        draw.text((1080, y), f"{value:.4g}", font=font(22), fill=ink)
    draw.text((24, 652), "三场景 × 四步 × 三层 × 两个头。乱序对照按坐标固定生成；条形只表示误差，不表示耗时。",
              font=font(19), fill=ink)
    first = result["aggregate"]["target_by_step"]["0"]["bit_exact"]
    block_zero = result["aggregate"]["target_by_block"]["0"]["bit_exact"]
    if first == block_zero == target["bit_exact"]:
        draw.text((24, 686), f"跨请求完全相同的 {target['bit_exact']} 项全部位于第 1 步第 0 层；第 25、49 层均为 0。",
                  font=font(19), fill=orange)
    image.save(path, quality=94)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--stream-audit", type=Path, default=DEFAULT_STREAM_AUDIT)
    args = parser.parse_args()
    raw, output = args.raw.resolve(), args.output.resolve()
    cases, records = discover(raw)
    design_path = args.design.resolve()
    design = read_json(design_path)
    require(set(design.get("scenes", ())) == set(cases) and design.get("blocks") == list(BLOCKS)
            and design.get("steps") == len(STEPS), "formal generation design differs from analyzed samples")
    require(set(design.get("roles", ())) == {"baseline", *ROLES}, "formal generation roles differ")
    repeat_items, target_items = [], []
    rows = []
    error_pool: dict[str, list[float]] = defaultdict(list)
    cosine_pool: dict[tuple[str, str], list[float]] = defaultdict(list)
    source_hashes = {}
    for case in cases:
        for block in BLOCKS:
            for step in STEPS:
                a = records[case, "capture-a", block, step]
                b = records[case, "capture-b", block, step]
                target = records[case, "target", block, step]
                repeat = paired_drift(a, b)
                edited = paired_drift(a, target)
                adjacent = adjacency(a)
                for axis, value in adjacent.items():
                    error_pool[axis].append(value["qk_score_relative_squared_error"]["combined"]["p95"])
                    cosine_pool[axis, "q"].append(value["q_cosine"]["median"])
                    cosine_pool[axis, "k"].append(value["k_cosine"]["median"])
                repeat_items.append(repeat)
                target_items.append(edited)
                rows.append({"case": case, "block": block, "step": step, "t_v": a["metadata"]["t_v"],
                             "repeat": repeat,
                             "target": edited, "capture_a_adjacency": adjacent})
                for sample in (a, b, target):
                    for path in sample["paths"]:
                        source_hashes[str(path.relative_to(raw))] = sha256(path)
                    for path in sample["sidecars"]:
                        source_hashes[str(path.relative_to(raw))] = sha256(path)
    repeat_total = aggregate_drift(repeat_items)
    require(repeat_total["all_pairs_exact"], "same-input capture-a/capture-b Q/K is not bit exact")
    target_total = aggregate_drift(target_items)
    def breakdown(field: str) -> dict:
        values = sorted({row[field] for row in rows})
        return {str(value): aggregate_drift([row["target"] for row in rows if row[field] == value])
                for value in values}

    stream = verify_stream_audit(args.stream_audit.resolve(), cases)
    result = {"schema_version": 1, "scope": {"cases": cases, "blocks": list(BLOCKS), "steps": list(STEPS),
                "heads_per_sample": 2, "roles": list(ROLES), "method": "read-only sparse video-token Q/K shadow samples"},
              "interpretation": {"qk_approximation": "two symmetric checks: replace an anchor Q and score against fixed sampled K rows; replace an anchor K and score against fixed sampled Q rows; report their combined error distribution",
                "random_control": "coordinate-only half-cycle permutation, fixed before inspecting Q/K values",
                "boundary": "simplified neighbor-reuse error audit; no forward values were replaced and no acceleration was measured"},
              "aggregate": {"repeat": repeat_total, "target": target_total,
                "target_by_block": breakdown("block"), "target_by_step": breakdown("step"),
                "target_by_scene": breakdown("case"),
                "adjacency_qk_error_p95": {axis: float(np.median(values)) for axis, values in error_pool.items()},
                "adjacency_cosine_median": {
                    axis: {kind: float(np.median(cosine_pool[axis, kind])) for kind in ("q", "k")}
                    for axis in (*AXES, "fixed_permuted")}},
              "rows": rows, "stream_audit": stream, "source_sha256": source_hashes}
    result["design"] = {"path": str(design_path), "sha256": sha256(design_path)}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "analysis.json", result)
    make_figure(result, output / "comparison.jpg")
    write_json(output / "receipt.json", {"status": "passed", "analysis_sha256": sha256(output / "analysis.json"),
        "figure_sha256": sha256(output / "comparison.jpg"), "raw_files": len(source_hashes),
        "same_input_bit_exact": repeat_total["all_pairs_exact"], "stream_audit": stream})
    print(json.dumps({"cases": cases, "raw_files": len(source_hashes), "repeat": repeat_total,
                      "target": target_total, "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
