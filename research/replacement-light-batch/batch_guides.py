"""Prepare a verified batch of compact, full-timeline fill-light guides."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

import full_timeline as audit
from prepare import HERE, REF, SOURCE, SOURCE_SHA, WORK, create_geometry, digest, dump, geometry_source, high, light_response, picture
from review_lighting import footprints, motion_links, projected_road


def packed_index(indices, desired, missing):
    found = np.searchsorted(indices, desired)
    clipped = np.minimum(found, len(indices) - 1)
    return np.where(indices[clipped] == desired, found, missing).astype(np.int32)


def pack_geometry(source, linear, geometry, protected):
    frame_size = source.shape[1] * source.shape[2]
    local = [np.flatnonzero((entry[3] > 0) & ~guard).astype(np.uint32)
             for entry, guard in zip(geometry, protected, strict=True)]
    count = np.array(list(map(len, local)), np.int32)
    indices = np.concatenate([r + np.uint32(i * frame_size) for i, r in enumerate(local)])
    vectors = []
    for key in (0, 1, 2, 3, 4):
        entries = []
        for item, pick in zip(geometry, local, strict=True):
            field = item[key]
            if key == 2:
                entries.append(np.broadcast_to(field, (len(pick), 3)))
            else:
                aliased = field.reshape(-1, 3) if field.ndim == 3 else field.ravel()
                entries.append(aliased[pick])
        vectors.append(np.concatenate(entries))
    sampled_rgb = source.reshape(-1, 3)[indices]
    sampled_linear = linear.reshape(-1, 3)[indices]
    offsets = np.concatenate((np.array([0]), np.cumsum(count)))
    return indices, local, offsets, tuple(vectors), sampled_rgb, sampled_linear


def transport(indices, local, offsets, source, alpha, original_luma, lookup, direction):
    h, w = source.shape[1:3]
    hx, hy = np.meshgrid(np.arange(w // 2, dtype=np.float32), np.arange(h // 2, dtype=np.float32))
    size = h * w
    upper = len(indices)
    # A sentinel is used for a nearby frame's point outside the visible
    # painted surface. Bilinear sampling matches image-coordinate transport.
    positions = np.full((upper, 4), upper, np.int32)
    weights = np.zeros((upper, 4), np.float32)
    agreement = np.zeros(upper, np.float32)
    for i, pix in enumerate(local):
        if not 0 <= i + direction < len(local):
            continue
        j = i + direction
        x, y = lookup[min(i, j)]
        vx = 2. * cv2.resize(x - hx, (w, h), interpolation=cv2.INTER_LINEAR).ravel()[pix]
        vy = 2. * cv2.resize(y - hy, (w, h), interpolation=cv2.INTER_LINEAR).ravel()[pix]
        px = np.clip((pix % w) + vx, 0., w - 1.)
        py = np.clip((pix // w) + vy, 0., h - 1.)
        left, top = np.floor(px).astype(np.int32), np.floor(py).astype(np.int32)
        right, bottom = np.minimum(left + 1, w - 1), np.minimum(top + 1, h - 1)
        rx, ry = (px - left).astype(np.float32), (py - top).astype(np.float32)
        corners = np.stack((top * w + left, top * w + right, bottom * w + left, bottom * w + right), axis=-1)
        weight = np.stack(((1. - rx) * (1. - ry), rx * (1. - ry), (1. - rx) * ry, rx * ry), axis=-1)
        start, stop = offsets[i:i+2]
        positions[start:stop] = packed_index(indices, corners + j * size, upper)
        weights[start:stop] = weight
        previous_luma = np.sum(original_luma[j].ravel()[corners] * weight, axis=1)
        here = original_luma[i].ravel()[pix]
        agreement[start:stop] = (.32 * REF.smoothstep(alpha[start:stop], .15, .70)
                                 * (1. - REF.smoothstep(np.abs(here - previous_luma), .015, .065)))
    return positions, weights, agreement


def blend_dose(raw, alpha, maps):
    dose = np.append(raw, np.float32(0.))
    expanded_matte = np.append(alpha, np.float32(0.))
    total = raw.copy()
    count = np.ones_like(total)
    for indices, interpolation, agreement in maps:
        amount = agreement * REF.smoothstep(np.sum(expanded_matte[indices] * interpolation, axis=1), .20, .65)
        total += amount * np.sum(dose[indices] * interpolation, axis=1)
        count += amount
    value = total / count
    value[alpha == 0] = 0.
    return value


def extract_motion(luma, samples, primary_map):
    positions, weights, confidence = primary_map
    source_lookup = positions[samples]
    interpolation = weights[samples]
    visible = ((source_lookup != len(luma)) * interpolation).sum(axis=-1) > .96
    visible &= confidence[samples] > .045
    previous = np.sum(np.append(luma, 0.)[source_lookup] * interpolation, axis=-1)
    current = luma[samples]
    measurements = [float(np.percentile(np.abs(now[mask] - old[mask]), 90))
                    for now, old, mask in zip(current[1:], previous[1:], visible[1:], strict=True)
                    if int(mask.sum()) >= 40]
    return (float(np.percentile(measurements, 95)) if measurements else None), len(measurements)


def make_sheet(path, source, indices, candidates, orders, poses, total):
    from PIL import Image, ImageDraw, ImageFont
    from prepare import FONT
    card_w, card_h = 283, 189
    canvas = Image.new("RGB", (5 * card_w + 20, 3 * card_h + 85), "#132331")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype(FONT, 27)
    font = ImageFont.truetype(FONT, 18)
    draw.text((12, 12), f"单母版相对光源位置 · {total} 条完整引导中抽看 {len(candidates)} 档", font=title, fill="#f3f8fb")
    draw.text((12, 49), "去抖与边界保护已核验；右侧为潜空间编解码前的输入，各列使用同一母版。", font=font, fill="#c4d9e9")
    used = (None, *candidates)
    for col, key in enumerate(used):
        variant = source
        order = orders.get(key)
        if key is not None:
            variant = source.copy()
            with np.load(candidates[key], allow_pickle=False) as arrays:
                variant.reshape(-1, 3)[indices] = arrays["rgb"]
        for row, frame in enumerate((36, 84, 134)):
            x = 11 + col * card_w
            y = 85 + row * card_h
            x0, y0, x1, y1 = [int(o * 1.5) for o in poses[frame]["track_box"]]
            box = (max(x0 - 19, 0), max(y0 - 10, 0), min(x1 + 28, source.shape[2]), min(y1 + 13, source.shape[1]))
            crop = Image.fromarray(variant[frame]).crop(box)
            if row == 0:
                label = (f'{order[0]} · {order[1]:+}° / {order[2]}°' if order else "原 H3 母版")
                draw.text((x, y), label, font=font, fill="#eef8ff")
            crop.thumbnail((card_w - 15, card_h - 37), Image.Resampling.LANCZOS)
            canvas.paste(crop, (x, y + 26))
            if col == 0:
                draw.text((x, y + card_h - 23), f"{frame / 24:.2f} 秒", font=font, fill="#c4d9e9")
    canvas.save(path, quality=93, subsampling=0)


def cache_identity(proof):
    methods = (Path(__file__), HERE / "prepare.py", HERE / "review_lighting.py")
    return {
        "source": proof, "source_catalog_sha256": digest(audit.CATALOG),
        "rendering_scripts_sha256": {path.name: digest(path) for path in methods},
    }


def stable_audit(work, source, protected, geometry, linear, drive, proof, poses):
    initial = time.monotonic()
    identity = cache_identity(proof)
    binding = work / "cache-identity.json"
    if binding.is_file():
        if json.loads(binding.read_text()) != identity:
            raise ValueError("Existing guides use a different frozen source or rendering recipe; give --work a fresh folder")
    else:
        if any(path.is_file() for subfolder in ("candidates", "guides") for path in (work / subfolder).glob("*.npz")):
            raise ValueError("No identity for existing cached guide archives; give --work a fresh folder")
        dump(binding, identity)
    catalog = json.loads(audit.CATALOG.read_text())
    orders = catalog["rigs"]
    if len(orders) != 122 or len({order[0] for order in orders}) != 122:
        raise ValueError("Use the frozen 122 fill settings")
    indices, local, offsets, packed, source_rgb, source_linear = pack_geometry(source, linear, geometry, protected)
    print(f"Packed {len(indices):,} licensed source support positions", flush=True)
    samples = audit.support_samples(geometry, source, linear)
    size = source.shape[1] * source.shape[2]
    global_samples = np.stack([row[-1] + i * size for i, row in enumerate(samples)])
    sample_lookup = packed_index(indices, global_samples, len(indices))
    if np.any(sample_lookup == len(indices)):
        raise ArithmeticError("Paint sampling overlaps an independently protected area")
    alpha = packed[3]
    luma = linear @ REF.LUMA
    previous = transport(indices, local, offsets, source, alpha, luma, motion_links(source), -1)
    following = transport(indices, local, offsets, source, alpha, luma, motion_links(source[::-1])[::-1], 1)
    signatures = np.zeros((len(orders), len(source), audit.POINTS), np.int16)
    motion = {}
    files = {}
    cache = work / "candidates"
    cache.mkdir(parents=True, exist_ok=True)
    raw_luma_vote = int(protected.sum())
    for oi, order in enumerate(orders):
        key = order[0]
        p = cache / f"{key}.npz"
        if not p.is_file():
            prior_archive = work / "guides" / p.name
            p = prior_archive if prior_archive.is_file() else p
        if p.is_file():
            with np.load(p, allow_pickle=False) as fields:
                guide, matte = fields["rgb"], fields["matte"]
        else:
            raw = light_response(packed, order, drive)
            matte = alpha * REF.smoothstep(raw, .00038, .006)
            dose = blend_dose(raw, matte, (previous, following))
            if not np.isfinite(dose).all() or float(dose.min()) < 0.:
                raise ValueError(f"Expected finite positive dose for {key}")
            guide = picture(source_rgb, source_linear, dose)
            staging = p.with_suffix(".part.npz")
            np.savez_compressed(staging, rgb=guide, matte=matte)
            staging.replace(p)
        if (guide.shape != source_rgb.shape or matte.shape != alpha.shape or guide.dtype != np.uint8
                or not np.isfinite(matte).all() or np.any(guide[matte == 0] != source_rgb[matte == 0])):
            raise ValueError(f"Expected an intact registered guide for {key}")
        shift = (guide.astype(np.float32) - source_rgb) @ REF.LUMA
        signatures[oi] = np.rint(shift[sample_lookup]).astype(np.int16)
        motion_error, motion_pairs = extract_motion(shift, sample_lookup, previous)
        if motion_error is None or motion_pairs < 120:
            raise ValueError(f"Too few auditable motion pairs for {key}")
        if not np.max(matte) > .60 or float(shift.min()) < -1e-7:
            raise ValueError(f"Expected additive light and valid coverage for {key}")
        files[key] = p
        per_frame_pixels = np.add.reduceat(shift >= 2., offsets[:-1])
        motion[key] = {
            "motion_compensated_8bit_luma_difference_p95_of_p90": round(motion_error, 4),
            "motion_pairs": motion_pairs, "all_frames_with_visible_2_unit_change": int((per_frame_pixels > 0).sum()),
            "min_pixels_with_at_least_2_unit_change": int(per_frame_pixels.min()),
            "modified_optics_wheel_road_shadow_pixels": 0, "protected_samples_all_frames": raw_luma_vote,
            "guard_scope_changed_pixels": 0,
        }
        if (oi + 1) % 10 == 0:
            print(f"Physical guide, optics and temporal audit {oi + 1}/{len(orders)}", flush=True)

    # A shadowed tail can enter the picture late. Count the equally sampled
    # visibility on all 144 frames and keep per-quarter results readable.
    # The earlier conservative four-quarter condition is still reported in
    # a separate diagnostic, because substituting it hides genuine tail fills.
    visible_t, visible_q, individual = audit.coverage((signatures >= 6).mean(axis=-1) >= audit.VISIBILITY_SHARE, 0)
    approved_pairs, pair_t, pair_q = audit.separation(signatures, 0)
    selected = audit.pick_orders(np.flatnonzero(individual), approved_pairs, visible_t, orders)
    if len(selected) != 100:
        print(f"Only {len(selected)}/100 orders passed pair QA after motion filtering.", flush=True)
    result = work / "guides"
    result.mkdir(exist_ok=True)
    archive = work / "support.npz"
    np.savez_compressed(archive, pixel_indices=indices, original_shape=source.shape, road_guard=protected)
    pairs = work / "pair-proof.npz"
    np.savez_compressed(pairs, signatures=signatures[selected], order_ids=[orders[i][0] for i in selected],
                        sampled_indices=global_samples, qualifying_frames=pair_t[np.ix_(selected, selected)],
                        qualifying_frames_by_quarter=pair_q[np.ix_(selected, selected)])
    manifest_rows = []
    for i in selected:
        order = orders[i]
        key = order[0]
        raw = files[key]
        copy = result / raw.name
        if raw != copy:
            raw.replace(copy)
        files[key] = copy
        with np.load(copy, allow_pickle=False) as fields:
            rebuilt = source.copy()
            rebuilt.reshape(-1, 3)[indices] = fields["rgb"]
            if np.any(rebuilt[protected] != source[protected]):
                raise ValueError(f"{key} changed source body protection")
            shape = hashlib.sha256(memoryview(rebuilt)).hexdigest()
        manifest_rows.append({
            "id": key, "fixture": order, "packed_sha256": digest(copy), "reconstructed_rgb_sha256": shape,
            "qualifying_visible_frames": int(visible_t[i]), "qualifying_visible_frames_by_quarter": visible_q[i].tolist(),
            **motion[key],
        })

    selected_pairs = [(i, j) for n, i in enumerate(selected) for j in selected[n+1:]]
    check = {
        "stage": "CPU rendered, registered 144-frame model-input guides",
        "source": proof, "source_catalog_sha256": digest(audit.CATALOG),
        "selected_input_count": len(selected), "new_H3_ModelArts_calls": 0, "new_Hypit_deliveries": 0,
        "in_scope": "original silver car, additive neutral soft-box fill; no change of sun/shadow direction",
        "origin_rgb_sha256": hashlib.sha256(memoryview(source)).hexdigest(), "support_sha256": digest(archive),
        "pair_proof_sha256": digest(pairs),
        "measured_pairs": len(selected_pairs), "qualified_pairs": sum(bool(approved_pairs[i, j]) for i, j in selected_pairs),
        "sampled_points_each_full_frame": audit.POINTS, "frames_per_guide": len(source),
        "min_pair_qualifying_frames": min(int(pair_t[i, j]) for i, j in selected_pairs),
        "min_pair_qualifying_frames_by_quarter": [min(int(pair_q[i, j, q]) for i, j in selected_pairs) for q in range(4)],
        "pairs_separated_in_each_quarter_12_frames": sum(bool(pair_q[i, j].min() >= 12) for i, j in selected_pairs),
        "mean_luma_increase_gate": {"minimum_active_fraction": audit.VISIBILITY_SHARE, "increase_8bit_luma": 6,
                                    "minimum_frames": audit.MIN_FRAMES, "frames_each_quarter_reported": True},
        "pair_visibility_gate": {"minimum_active_fraction": audit.PAIR_SHARE, "difference_8bit_luma": 5,
                                 "minimum_frames": audit.MIN_FRAMES, "frames_each_quarter_reported": True},
        "fixture_positions_count_without_power": len({audit.family_key(orders[i]) for i in selected}),
        "azimuth_distribution": dict(sorted(Counter(orders[i][1] for i in selected).items())),
        "motion_recipe": "convex linear-light transport between adjacent matching pixels preserving current support",
        "motion_p95_of_p90_range": [round(a([motion[orders[i][0]]["motion_compensated_8bit_luma_difference_p95_of_p90"] for i in selected]), 4)
                                   for a in (min, max)],
        "cpu_wall_seconds": round(time.monotonic() - initial, 3), "rows": manifest_rows,
    }
    dump(work / "batch-manifest.json", check)
    selected_orders = {orders[i][0]: orders[i] for i in selected}
    pilots = {}
    for angle in (-72, -24, 24, 72):
        hits = [i for i in selected if orders[i][1] == angle] or [min(selected, key=lambda i: abs(orders[i][1] - angle))]
        best = min(hits, key=lambda i: abs(orders[i][3] - .8) + abs(orders[i][2] - 37) * .004 + .01 * (orders[i][5] != "soft"))
        key = orders[best][0]
        pilots[key] = result / f"{key}.npz"
    make_sheet(work / "batch-guide-sheet.jpg", source, indices, pilots, selected_orders, poses, len(selected))
    print(json.dumps({key: value for key, value in check.items() if key in
                     ("selected_input_count", "measured_pairs", "qualified_pairs", "min_pair_qualifying_frames",
                      "min_pair_qualifying_frames_by_quarter", "motion_p95_of_p90_range", "cpu_wall_seconds")}),
          flush=True)


def materialize(work, key, dest):
    proof = json.loads((work / "batch-manifest.json").read_text())
    order = next((row for row in proof["rows"] if row["id"] == key), None)
    if order is None:
        raise ValueError(f"No selected full-timeline order {key}")
    if digest(SOURCE) != SOURCE_SHA or proof["source"]["sized_source_sha256"] != SOURCE_SHA:
        raise ValueError("The frozen source has changed")
    support = work / "support.npz"
    archive = work / "guides" / f"{key}.npz"
    if digest(support) != proof["support_sha256"] or digest(archive) != order["packed_sha256"]:
        raise ValueError("Archive or support checksum mismatch")
    with np.load(support, allow_pickle=False) as fields:
        indices, shape, protected = fields["pixel_indices"], tuple(fields["original_shape"]), fields["road_guard"]
    guide = high.read(SOURCE).copy()
    if guide.shape != shape or hashlib.sha256(memoryview(guide)).hexdigest() != proof["origin_rgb_sha256"]:
        raise ValueError("The decoded same-timeline master does not match the archived proof")
    with np.load(archive, allow_pickle=False) as fields:
        guide.reshape(-1, 3)[indices] = fields["rgb"]
        matte = np.zeros(shape[:-1], np.float32)
        matte.ravel()[indices] = fields["matte"]
    if hashlib.sha256(memoryview(guide)).hexdigest() != order["reconstructed_rgb_sha256"]:
        raise ValueError("Could not reconstruct the frozen 144 frame guide")
    dest.mkdir(exist_ok=True, parents=True)
    output = dest / "controls.npz"
    np.savez_compressed(output, guide=guide, matte=matte, guard_tracking=protected, guard_outside=(matte == 0))
    dump(dest / "control.json", proof["source"] | {
        "controls_sha256": digest(output), "stage": "full original-H3 VAE input, not a delivery",
        "batch_manifest_sha256": digest(work / "batch-manifest.json"), "input_camera_and_fps_unchanged": True,
        "selected_order": order, "archive_scope": proof["in_scope"],
    })
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK / "full-guides")
    parser.add_argument("--materialize", metavar="ORDER")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(2)
    if args.materialize:
        materialize(args.work, args.materialize, args.out or args.work / "controls" / args.materialize)
        return
    drive, source, observations, wheel, proof = geometry_source()
    geometry, _, linear, guards = create_geometry(source, observations, wheel, proof["door_curve_parameters_from_original"])
    independent_road = projected_road(wheel, footprints(source.shape[1:3]))
    protected = independent_road | guards["guard_optics"] | guards["guard_tire_contact_and_rims"]
    stable_audit(args.work, source, protected, geometry, linear, drive, proof, observations)


if __name__ == "__main__":
    main()
