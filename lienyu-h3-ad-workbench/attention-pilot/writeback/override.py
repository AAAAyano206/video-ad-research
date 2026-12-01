"""Apply a frozen sparse Q/K writeback in a private MiniMax-H3 worker."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT_ENV = "H3_TOKEN_WRITE_ROOT"
PRIVATE_ROOT_NAME = "h3-token-write-v1"
SOURCE_MODEL_SHA256 = "6e80371361f6c2fc14c01fa01c0bbe28057a4ac5e3d69ec1f6f730843f85bad9"
ROLES = {
    "same-target": (25, "target"),
    "early-base": (0, "capture-a"),
    "mid-base": (25, "capture-a"),
}
ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _active() -> tuple[Path, dict[str, Any]] | None:
    value = os.environ.get(ROOT_ENV)
    if not value:
        return None
    root = Path(value).expanduser().resolve(strict=True)
    if root.name != PRIVATE_ROOT_NAME:
        raise ValueError(f"{ROOT_ENV} must name the private {PRIVATE_ROOT_NAME} root")
    active_path = root / "state" / "active.json"
    if active_path.is_symlink() or not active_path.is_file():
        raise ValueError("missing regular writeback activation file")
    active = json.loads(active_path.read_text(encoding="utf-8"))
    if set(active) != {"id", "enabled"} or type(active["enabled"]) is not bool:
        raise ValueError(
            "active.json must contain exactly string id and boolean enabled"
        )
    identifier = active["id"]
    if (
        not isinstance(identifier, str)
        or not ID_PATTERN.fullmatch(identifier)
        or "--" not in identifier
    ):
        raise ValueError("active writeback id must be a case--role identifier")
    if not active["enabled"]:
        return None
    case, role = identifier.rsplit("--", 1)
    if role not in ROLES:
        raise ValueError(f"unsupported writeback role: {role}")
    return root, {
        "id": identifier,
        "case": case,
        "role": role,
        "active_sha256": _sha256(active_path),
    }


def _axis_centers(size: int, count: int) -> list[int]:
    if size < 2:
        return [0]
    usable = list(range(size - 1))
    if len(usable) <= count:
        return usable
    return sorted(
        {usable[round(i * (len(usable) - 1) / (count - 1))] for i in range(count)}
    )


def _selection(
    layout: Any, latent_t: int, latent_h: int, latent_w: int
) -> dict[str, Any]:
    """Rebuild the shadow study's video-flat selection using the current target layout."""
    grid_h, grid_w = latent_h // 2, latent_w // 2
    if latent_t < 1 or grid_h < 1 or grid_w < 1:
        raise ValueError("invalid target video grid")
    rows_per_frame = grid_h * grid_w
    segments = [(int(a), int(b)) for a, b, kind in layout.segments if kind == "video"]
    if not segments:
        raise ValueError("packed layout has no target video rows")
    flat_to_global: list[int] = []
    coordinates: list[tuple[int, int, int, int]] = []
    offset = 0
    for segment, (start, stop) in enumerate(segments):
        length = stop - start
        if length <= 0 or length % rows_per_frame:
            raise ValueError(
                "target video segment does not match the current spatial grid"
            )
        segment_t = length // rows_per_frame
        for local in range(length):
            t, spatial = divmod(local, rows_per_frame)
            y, x = divmod(spatial, grid_w)
            flat_to_global.append(start + local)
            coordinates.append((segment, offset + t, y, x))
        offset += segment_t
    if offset != latent_t:
        raise ValueError(
            "current packed video rows do not cover the target latent time"
        )
    coord_to_flat = {value[1:]: index for index, value in enumerate(coordinates)}
    selected: set[int] = set()
    for t in _axis_centers(latent_t, 3):
        for y in _axis_centers(grid_h, 4):
            for x in _axis_centers(grid_w, 4):
                selected.update(
                    (
                        coord_to_flat[(t, y, x)],
                        coord_to_flat.get((t + 1, y, x), coord_to_flat[(t, y, x)]),
                        coord_to_flat.get((t, y + 1, x), coord_to_flat[(t, y, x)]),
                        coord_to_flat.get((t, y, x + 1), coord_to_flat[(t, y, x)]),
                    )
                )
    if len(selected) != 192:
        raise ValueError(
            f"expected 192 selected target-video positions, got {len(selected)}"
        )
    return {
        "grid": (latent_t, grid_h, grid_w),
        "segments": segments,
        "flat_to_global": flat_to_global,
        "coordinates": coordinates,
        "selected_flat": sorted(selected),
    }


def make_context(
    *,
    layout: Any,
    t_v: float,
    latent_t: int,
    latent_h: int,
    latent_w: int,
    rank: int,
    world_size: int,
    shard_start: int,
    shard_stop: int,
) -> dict[str, Any] | None:
    activation = _active()
    if activation is None:
        return None
    root, active = activation
    if not (
        0 <= rank < world_size and 0 <= shard_start < shard_stop <= int(layout.seq_len)
    ):
        raise ValueError("invalid sequence-parallel shard bounds")
    return {
        "root": root,
        **active,
        "t_v": float(t_v),
        "rank": int(rank),
        "world_size": int(world_size),
        "shard_start": int(shard_start),
        "shard_stop": int(shard_stop),
        "layout_seq_len": int(layout.seq_len),
        "selection": _selection(layout, latent_t, latent_h, latent_w),
        "block": None,
    }


def _step_stem(block: int, t_v: float) -> str:
    bits = np.asarray([t_v], dtype=np.float64).view(np.uint64)[0]
    return f"block-{block:02d}-step-{int(bits):016x}"


def _load_reference(
    root: Path, case: str, reference_role: str, block: int, t_v: float
) -> tuple[
    dict[tuple[int, int], np.ndarray],
    dict[tuple[int, int], tuple[int, int, int]],
    tuple[int, int, int],
    dict[str, str],
]:
    directory = (
        root / "state" / "reference-samples" / f"{case}--{reference_role}"
    ).resolve()
    allowed = (root / "state" / "reference-samples").resolve()
    if directory.parent != allowed or directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"invalid reference sample directory: {directory}")
    files = sorted(directory.glob(f"{_step_stem(block, t_v)}-rank-*.npz"))
    if not files:
        raise ValueError(
            f"missing {reference_role} reference samples for block {block}, t={t_v}"
        )
    values: dict[tuple[int, int], np.ndarray] = {}
    coordinates: dict[tuple[int, int], tuple[int, int, int]] = {}
    grids: set[tuple[int, int, int]] = set()
    hashes: dict[str, str] = {}
    for path in files:
        sidecar = path.with_suffix(".json")
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        if metadata.get("schema") != "h3-token-qk-shadow.v1":
            raise ValueError(f"unexpected reference schema: {sidecar}")
        if metadata.get("source_model_sha256") != SOURCE_MODEL_SHA256:
            raise ValueError(f"reference model differs: {sidecar}")
        if metadata.get("block") != block or metadata.get("t_v") != t_v:
            raise ValueError(f"reference step differs: {sidecar}")
        if (
            metadata.get("head_dim") != 128
            or metadata.get("source_dtype") != "bfloat16"
            or metadata.get("stored_exact_bits_dtype") != "uint16"
            or metadata.get("heads") != [0, 28]
        ):
            raise ValueError(f"reference tensor registration differs: {sidecar}")
        grid = tuple(metadata.get("video_grid_t_y_x", ()))
        if len(grid) != 3 or not all(isinstance(value, int) for value in grid):
            raise ValueError(f"reference video grid is invalid: {sidecar}")
        grids.add(grid)
        digest = _sha256(path)
        if metadata.get("npz_sha256") != digest:
            raise ValueError(f"reference payload digest differs: {path}")
        with np.load(path, allow_pickle=False) as payload:
            required = {"qk_bits", "head", "target_flat_index", "t_y_x"}
            if not required <= set(payload.files):
                raise ValueError(f"incomplete reference payload: {path}")
            bits = payload["qk_bits"]
            heads = payload["head"]
            flats = payload["target_flat_index"]
            coords = payload["t_y_x"]
            if bits.dtype != np.uint16 or bits.ndim != 3 or bits.shape[1:] != (2, 128):
                raise ValueError(f"reference Q/K bit layout differs: {path}")
            if not (len(heads) == len(flats) == len(coords) == len(bits)):
                raise ValueError(f"reference row arrays differ: {path}")
            for index, (flat, head) in enumerate(
                zip(flats.tolist(), heads.tolist(), strict=True)
            ):
                key = (int(flat), int(head))
                if key in values:
                    raise ValueError(f"duplicate reference token/head: {key}")
                values[key] = bits[index].copy()
                coordinate = tuple(int(value) for value in coords[index].tolist())
                if len(coordinate) != 3:
                    raise ValueError(f"reference coordinate layout differs: {path}")
                coordinates[key] = coordinate
        hashes[path.name] = digest
        hashes[sidecar.name] = _sha256(sidecar)
    if len(values) != 384:
        raise ValueError(
            f"expected 192 positions x 2 heads, got {len(values)} token/head rows"
        )
    if len(grids) != 1:
        raise ValueError("reference ranks declare different video grids")
    return values, coordinates, grids.pop(), hashes


def _bits(tensor: torch.Tensor) -> np.ndarray:
    value = tensor.detach().contiguous().to("cpu")
    if value.dtype != torch.bfloat16:
        raise ValueError(f"writeback requires bfloat16 Q/K, got {value.dtype}")
    return value.view(torch.uint16).numpy()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise ValueError("refusing symlinked writeback output directory")
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"existing writeback audit differs: {path}")
        return
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".override-", delete=False
    ) as stream:
        staged = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def apply(q: torch.Tensor, k: torch.Tensor, transformer_options: dict[str, Any]):
    """Clone Q/K, write the registered sparse rows, and return unchanged or overridden tensors."""
    context = transformer_options.get("_h3_token_writeback")
    if context is None:
        return q, k
    role = context["role"]
    block, reference_role = ROLES[role]
    if context.get("block") != block or context["t_v"] != 0.0:
        return q, k
    if q.ndim != 4 or k.shape != q.shape or q.shape[0] != 1:
        raise ValueError(
            "expected equal [1, heads, local_sequence, head_dim] Q/K tensors"
        )
    if q.dtype != torch.bfloat16 or q.shape[-1] != 128:
        raise ValueError(
            "writeback was registered for bfloat16 Q/K with head dimension 128"
        )
    if q.shape[2] != context["shard_stop"] - context["shard_start"]:
        raise ValueError("current Q/K sequence differs from the registered shard")

    source, source_coords, source_grid, source_hashes = _load_reference(
        context["root"], context["case"], reference_role, block, context["t_v"]
    )
    target, target_coords, target_grid, target_hashes = _load_reference(
        context["root"], context["case"], "target", block, context["t_v"]
    )
    if set(source) != set(target):
        raise ValueError(
            "base and target references cover different video token/head rows"
        )

    selection = context["selection"]
    if source_grid != tuple(selection["grid"]) or target_grid != tuple(
        selection["grid"]
    ):
        raise ValueError("reference video grid differs from the current target grid")
    if source_coords != target_coords:
        raise ValueError(
            "base and target references map token rows to different coordinates"
        )
    for (flat, _), coordinate in source_coords.items():
        if coordinate != tuple(selection["coordinates"][flat][1:]):
            raise ValueError(
                "reference token coordinate differs from current target mapping"
            )
    heads = (0, q.shape[1] // 2)
    if tuple(sorted({head for _, head in source})) != heads:
        raise ValueError(
            "reference attention heads differ from current registered heads"
        )
    local: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    for flat in selection["selected_flat"]:
        global_index = selection["flat_to_global"][flat]
        if context["shard_start"] <= global_index < context["shard_stop"]:
            for head in heads:
                key = (flat, head)
                local.append(
                    (
                        global_index - context["shard_start"],
                        flat,
                        head,
                        source[key],
                        target[key],
                    )
                )
    if not local:
        return q, k

    before = np.stack(
        [
            _bits(torch.stack((q[0, head, local_index], k[0, head, local_index])))
            for local_index, _, head, _, _ in local
        ]
    )
    source_bits = np.stack([entry[3] for entry in local])
    target_bits = np.stack([entry[4] for entry in local])
    target_equal = np.all(before == target_bits, axis=(1, 2))
    if not bool(target_equal.all()):
        raise ValueError("current target Q/K differs from its frozen shadow reference")

    q_result = q.clone()
    k_result = k.clone()
    for index, (local_index, _, head, _, _) in enumerate(local):
        exact = (
            torch.from_numpy(source_bits[index].copy())
            .view(torch.bfloat16)
            .to(device=q.device)
        )
        q_result[0, head, local_index].copy_(exact[0])
        k_result[0, head, local_index].copy_(exact[1])
    after = np.stack(
        [
            _bits(
                torch.stack(
                    (q_result[0, head, local_index], k_result[0, head, local_index])
                )
            )
            for local_index, _, head, _, _ in local
        ]
    )
    readback_equal = np.all(after == source_bits, axis=(1, 2))
    if not bool(readback_equal.all()):
        raise ValueError(
            "Q/K writeback readback differs from the registered source bits"
        )

    destination = (
        context["root"]
        / "state"
        / "overrides"
        / context["id"]
        / f"rank-{context['rank']:02d}.json"
    ).resolve()
    allowed = (context["root"] / "state" / "overrides" / context["id"]).resolve()
    if destination.parent != allowed:
        raise ValueError("writeback output escaped the registered request directory")
    changed = np.any(before != source_bits, axis=(1, 2))
    _atomic_json(
        destination,
        {
            "schema": "h3-token-qk-writeback.v1",
            "request_id": context["id"],
            "case": context["case"],
            "role": role,
            "source_role": reference_role,
            "source_model_sha256": SOURCE_MODEL_SHA256,
            "implementation_sha256": _sha256(Path(__file__)),
            "active_sha256": context["active_sha256"],
            "rank": context["rank"],
            "world_size": context["world_size"],
            "block": block,
            "t_v": context["t_v"],
            "current_layout_seq_len": context["layout_seq_len"],
            "current_video_segments": [list(value) for value in selection["segments"]],
            "current_video_grid_t_y_x": list(selection["grid"]),
            "qk_shape": list(q.shape),
            "qk_dtype": str(q.dtype).removeprefix("torch."),
            "head_dim": q.shape[-1],
            "selected_positions_global": 192,
            "selected_heads": list(heads),
            "local_token_head_rows": len(local),
            "qk_values_per_row": 2 * q.shape[-1],
            "different_from_source_before": int(changed.sum()),
            "current_matches_frozen_target_before": int(target_equal.sum()),
            "current_matches_frozen_target_all": bool(target_equal.all()),
            "readback_matches_source": int(readback_equal.sum()),
            "readback_matches_source_all": bool(readback_equal.all()),
            "source_files_sha256": source_hashes,
            "target_files_sha256": target_hashes,
        },
    )
    return q_result, k_result
