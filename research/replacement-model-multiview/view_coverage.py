"""Estimate which proxy faces require another authentic same-car reference."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from register import ANCHOR, FONT, HERE, WHITE_FIT, digest
from fit_camera import ASSETS
from render_reference import triangle_data


WIDTH, HEIGHT = 384, 256
FOCAL = 490/1.5
SUBPIXELS = 3
SAMPLE_FRAMES = (0, 16, 24, 31, 42, 48, 56, 64, 72, 84, 96, 110, 122, 134, 143)


def surface_ids(triangles, pose):
    rotation = cv2.Rodrigues(pose[:3])[0]
    camera = triangles @ rotation.T + pose[3:]
    if np.any(camera[..., 2] <= 0):
        raise ValueError("Model intersects the optical origin")
    xy = FOCAL*camera[..., :2]/camera[..., 2, None] + np.array((WIDTH/2, HEIGHT/2))
    projected = (xy*SUBPIXELS).round().astype(np.int32)
    depth = camera[..., 2].mean(axis=1)
    ids = np.zeros((HEIGHT*SUBPIXELS, WIDTH*SUBPIXELS), dtype=np.int32)
    for i in np.argsort(-depth):
        cv2.fillConvexPoly(ids, projected[i], int(i+1))
    return ids


def statistics(ids, seen):
    visible_count = int(np.count_nonzero(ids))
    count = np.bincount(ids.ravel(), minlength=len(seen))
    surface_seen = (seen > 0)[ids] & (ids != 0)
    enough = (seen >= .5*count)[ids] & (ids != 0)
    return {"native_image_equivalent_pixel_area_visible": round(visible_count/(SUBPIXELS**2), 2),
            "fraction_of_target_pixels_on_earlier_visible_proxy_faces": round(float(surface_seen.sum()/visible_count), 4),
            "fraction_on_earlier_faces_with_half_target_native_pixel_area": round(float(enough.sum()/visible_count), 4)}


def plot(out, renders, anchor_pixels, summary):
    canvas = Image.new("RGB", (1400, 809), "#132532")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype(FONT, 26)
    small = ImageFont.truetype(FONT, 17)
    draw.text((15, 11), "同一白模的可见面 · 选择第二视角", fill="white", font=title)
    draw.text((15, 56), "颜色代表表面是否曾进入 1.29 秒角度，不代表已有新照片纹理。", fill="#d5e2e9", font=small)
    draw.text((15, 86), "绿：已见且面积相对足够　蓝：已见但先前像素较少　橙：第一次看到", fill="#c4d7e7", font=small)
    for i, f in enumerate((0, 24, 31, 48, 72, 96, 122, 134)):
        surface = renders[f]
        rating = np.full((*surface.shape, 3), (28, 43, 55), dtype=np.uint8)
        count = np.bincount(surface.ravel(), minlength=len(anchor_pixels))
        ids = surface != 0
        hits = ids & ((anchor_pixels > 0)[surface])
        enough = ids & (anchor_pixels >= .5*count)[surface]
        rating[ids] = (235, 147, 79)
        rating[hits] = (82, 154, 207)
        rating[enough] = (77, 193, 150)
        pos = (14+i%4*347, 152+i//4*316)
        draw.text(pos, f"{f/24:.2f} 秒 · 当前白模角度", fill="white", font=small)
        first = summary[f]["early_only"]["fraction_of_target_pixels_on_earlier_visible_proxy_faces"]
        both = summary[f]["early_and_proposed_late"]["fraction_of_target_pixels_on_earlier_visible_proxy_faces"]
        draw.text((pos[0], pos[1] + 28), f"已见面 {first:.1%}，加晚段预估 {both:.1%}", fill="#d5e2e9", font=small)
        raw_area = summary[f]["early_only"]["fraction_on_earlier_faces_with_half_target_native_pixel_area"]
        with_late = summary[f]["early_and_proposed_late"]["fraction_on_earlier_faces_with_half_target_native_pixel_area"]
        draw.text((pos[0], pos[1] + 54), f"来源面积达半 {raw_area:.1%} → {with_late:.1%}", fill="#d5e2e9", font=small)
        canvas.paste(Image.fromarray(rating).resize((317, 211), Image.Resampling.LANCZOS), (pos[0], pos[1]+83))
    canvas.save(out, quality=94, subsampling=0)


def run(out, late):
    entry = json.loads(WHITE_FIT.read_text())
    stable = entry["targets"]["sedan"]
    mesh = ASSETS / "sedan.glb"
    if stable["mesh_sha256"] != digest(mesh):
        raise ValueError("Expected the same licensed proxy as the ground-first fit")
    tracks = stable["road_first"]["tracks"]
    pos = np.asarray([r["pose"] for r in tracks])
    triangles, _ = triangle_data(mesh)
    renders = {index: surface_ids(triangles, pos[index]) for index in sorted(set(SAMPLE_FRAMES) | {late})}
    shape = len(triangles)+1
    early_pixels = np.bincount(renders[ANCHOR].ravel(), minlength=shape)
    late_pixels = np.bincount(renders[late].ravel(), minlength=shape)
    both = np.maximum(early_pixels, late_pixels)
    estimates = {index: {"time_s": round(index/24, 3), "early_only": statistics(renders[index], early_pixels),
                         "early_and_proposed_late": statistics(renders[index], both)}
                 for index in renders}
    value = {
        "scope": "Approximate visible triangle IDs from the same fitted sedan proxy. No later reference has been generated.",
        "visualization_resolution": [WIDTH, HEIGHT], "subpixel_samples_per_axis": SUBPIXELS,
        "same_proxy_sha256": stable["mesh_sha256"],
        "actual_early_reference_frame": ANCHOR, "proposed_later_reference_frame": late,
        "bounds": "Proxy visibility only, using per-triangle painter-order occlusion; no photographic texture, hidden detail consistency or vehicle edit validation",
        "sampling_rule": "Count the destination-visible proxy pixels if the same visible source triangle had at least half as many image pixels in the best source angle.",
        "modelarts_new_calls": 0, "hypit_new_calls": 0, "evaluated_frames": estimates,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out/"view-coverage.json").write_text(json.dumps(value, indent=2)+"\n")
    plot(out/"view-coverage.jpg", renders, early_pixels, estimates)
    for key, data in estimates.items():
        print(key, data["early_only"], data["early_and_proposed_late"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE / "evidence")
    cli.add_argument("--late", type=int, choices=range(90, 144), default=134)
    run(**vars(cli.parse_args()))
