"""Prepare a ground-registered white-model anchor for a native H3 reference test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from fit_camera import ASSETS, FONT, H, ROOT, TRACK, W, coordinates, digest, fit_track, ground_track, target_geometry


GEOMETRY_MATERIALS = ("Paint_", "Wood_Panel", "Lens", "Mirror", "Grille", "Glass", "Frit",
                      "Trim", "Gap", "Arch", "Under", "Tyre", "Tread", "Sidewall", "Alloy", "Chrome")
SHADE_GROUPS = {"Glass": 99, "Grille": 101, "Lens": 158, "Tread": 86, "Tyre": 82, "Sidewall": 98,
                "Under": 114, "Alloy": 177, "Arch": 125, "Frit": 128, "Gap": 101}


def triangle_data(file):
    blob = file.read_bytes()
    header_size = struct.unpack_from("<I", blob, 12)[0]
    values = json.loads(blob[20:20 + header_size])
    data_offset = 28 + header_size

    def read(accessor_index):
        a = values["accessors"][accessor_index]
        view = values["bufferViews"][a["bufferView"]]
        dtype = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        width = 3 if a["type"] == "VEC3" else 1
        begin = data_offset + view.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.ndarray((a["count"], width), np.dtype(dtype), blob, begin,
                          strides=(view.get("byteStride", np.dtype(dtype).itemsize * width), np.dtype(dtype).itemsize))

    clouds, brightness = [], []
    for node in values["nodes"]:
        if not (node["name"] == "Body" or node["name"].startswith("Wheel_")):
            continue
        matrix = Rotation.from_quat(node.get("rotation", (0, 0, 0, 1)))
        scale = np.array(node.get("scale", (1, 1, 1)))
        translation = node.get("translation", (0, 0, 0))
        for prim in values["meshes"][node["mesh"]]["primitives"]:
            material = values["materials"][prim["material"]]["name"]
            if not material.startswith(GEOMETRY_MATERIALS):
                continue
            verts = read(prim["attributes"]["POSITION"])
            faces = read(prim["indices"]).reshape(-1, 3)
            positions = coordinates(matrix.apply(verts * scale) + translation)
            bary = positions[faces]
            normal = np.cross(bary[:, 1] - bary[:, 0], bary[:, 2] - bary[:, 0])
            ambient = [.27, -.86, -.43]
            diffuse = np.abs(normal @ ambient) / np.maximum(1e-6, np.linalg.norm(normal, axis=1))
            gray = next((v for k, v in SHADE_GROUPS.items() if material.startswith(k)), 211)
            tone = np.rint(gray * (.66 + .43*diffuse)).clip(0, 255).astype(np.uint8)
            clouds.append(positions[faces])
            brightness.append(tone)
    return np.concatenate(clouds), np.concatenate(brightness)


def paint_proxy(background, triangles, colors, position, focal):
    rotation = cv2.Rodrigues(position[:3])[0]
    camera = triangles @ rotation.T + position[3:]
    screen = (camera[..., :2] * (focal / camera[..., 2, None]) + np.array((W/2, H/2))).round().astype(np.int32)
    ordered = np.argsort(-camera[..., 2].mean(axis=1))
    white = background.copy()
    silhouette = np.zeros((H, W), np.uint8)
    for index in ordered:
        vertices = screen[index]
        tone = int(colors[index])
        cv2.fillConvexPoly(white, vertices, (tone + 1, tone + 1, tone + 2))
        cv2.fillConvexPoly(silhouette, vertices, 255)
    return white, silhouette


def run(out, car, frame, scene):
    frames = json.loads(TRACK.read_text())["frames"]
    focal = 490.
    _, coupe_pose = fit_track(frames, target_geometry("coupe"), focal)
    geometry, target_pose = ground_track(frames, target_geometry(car), coupe_pose, focal)
    if not all(geometry[frame]["gates"].values()):
        raise ValueError("The selected frame does not meet the geometry screen")
    triangles, tones = triangle_data(ASSETS / f"{car}.glb")
    blank = np.asarray(Image.open(scene).convert("RGB").resize((W, H), Image.Resampling.LANCZOS))
    layout, matte = paint_proxy(blank, triangles, tones, target_pose[frame][0], focal)
    out.mkdir(parents=True, exist_ok=True)
    anchor = out / "white-anchor.png"
    mask = out / "white-matte.png"
    Image.fromarray(layout).resize((384, 256), Image.Resampling.LANCZOS).save(anchor)
    Image.fromarray(matte).resize((384, 256), Image.Resampling.NEAREST).save(mask)
    card = Image.new("RGB", (790, 323), "#122833")
    draw = ImageDraw.Draw(card)
    font = ImageFont.truetype(FONT, 21)
    draw.text((10, 9), f"{frame/24:.2f} 秒 · 用于 H3 出参考图的白模", fill="white", font=font)
    for i, (image, label) in enumerate(((blank, "H3 母版中去车的构图"), (layout, "同角度、固定接地的目标车白模"))):
        x = 9+i*397
        draw.text((x, 41), label, fill="#ebf2f5", font=font)
        card.paste(Image.fromarray(image).resize((384, 256)), (x, 65))
    card.save(out / "anchor-comparison.jpg", quality=94)
    proof = {"stage": "projected white guide for H3 reference only", "target_mesh": car, "frame": frame,
             "focal_px": focal, "fit": geometry[frame], "source_plate_sha256": digest(scene),
             "mesh_sha256": digest(ASSETS / f"{car}.glb"), "anchor_sha256": digest(anchor), "matte_sha256": digest(mask),
             "credits": "vinish.dev, Creative Commons Attribution 4.0; geometry converted to neutral guide",
             "measured_matte_pixels_on_work_grid": int(np.count_nonzero(matte))}
    (out / "anchor.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(proof))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--scene", required=True, type=Path)
    cli.add_argument("--frame", required=True, type=int, choices=range(144))
    cli.add_argument("--car", default="sedan", choices=("coupe", "sedan", "suv", "wagon", "pickup"))
    args = cli.parse_args()
    run(args.out, args.car, args.frame, args.scene)
