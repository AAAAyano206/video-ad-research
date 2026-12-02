"""Test continuous material support for metallic paint on the fresh H3 shot."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from edit_batch import (
    HEIGHT, MASTER_SHA256, PAINTS, WIDTH, digest, dump, latent_mask, load_masks,
    make_edit, order_rows, projection, read_basis, read_latent, read_rgb,
    save_latent, tone_paint, vae_job, weight_guard, write_reference,
)


def continuous_paint(source, maps, albedo=False):
    result = []
    for frame, car, original in zip(source, maps["car"], maps["paint"], strict=True):
        inside = car > .5
        y, x = np.where(inside)
        x0, x1 = x.min(), x.max()+1
        y0, y1 = y.min(), y.max()+1
        row, col = np.ogrid[:HEIGHT, :WIDTH]
        u = (col-x0)/(x1-x0)
        v = (row-y0)/(y1-y0)
        roof_height = np.argmax(inside, axis=0)[None, :]
        z = (row-roof_height)/(y1-y0)
        glass = (u > .12) & (u < .70) & (z < .34) & (v < .55)
        wheel = (v > .59) & (((u > .025) & (u < .19)) | ((u > .39) & (u < .645)))
        luma = frame @ np.asarray([.2126, .7152, .0722], dtype=np.float32)
        if albedo:
            glass &= (z < .23) | (luma < 91)
        # Keep deep cavities and very bright lamp cores neutral while
        # letting reflective paint carry a proportionate diffuse hue.
        tone = np.clip((luma-(28 if albedo else 39))/43, 0, 1) * np.clip(((251 if albedo else 249)-luma)/51, 0, 1)
        no_edges = np.asarray(Image.fromarray((255*inside).astype(np.uint8)).filter(ImageFilter.MinFilter(5)))/255
        geometry = np.clip(no_edges * ~(glass | wheel), 0, 1)
        disjoint = np.asarray(Image.fromarray(np.rint(255*geometry*tone).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(1.7))) / 255
        result.append(np.maximum(original, .93*disjoint).astype(np.float32))
    return np.asarray(result, dtype=np.float32)


def separated_albedo(source, color, mask):
    """Use material absorption for diffuse pixels and keep source glints."""
    frame = source.astype(np.float32)
    luma = (frame @ np.asarray([.2126, .7152, .0722], dtype=np.float32))[..., None]
    albedo = np.asarray(color, dtype=np.float32)
    albedo = .94*albedo/albedo.max()
    diffuse = np.power(luma/255, 1.18) * 255 * albedo
    specular = np.clip((luma-154)/90, 0, .56)
    material = diffuse*(1-specular) + frame*specular
    return frame + mask[...,None]*(material-frame)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--worker", type=int, default=4)
    profiles = p.add_mutually_exclusive_group()
    profiles.add_argument("--deep-tone", action="store_true")
    profiles.add_argument("--albedo", action="store_true")
    args = p.parse_args()
    work = args.work.resolve()
    master = work / "sources/master.mp4"
    if digest(master) != MASTER_SHA256:
        raise ValueError("Expected only the new frozen master")
    masks = load_masks(work / "structure/structure-masks.npz")
    source = read_rgb(master)
    refined = continuous_paint(source, masks, args.albedo)
    data = read_basis(work)
    lm = {k: latent_mask(m) for k, m in (masks | {"paint": refined}).items()}
    layer = projection(work)
    selected = [r for r in order_rows() if r["paint_id"] in ("ruby", "cobalt", "jade") and r["light_id"] == "neutral"]
    out = work / ("material-albedo" if args.albedo else "material-deep" if args.deep_tone else "material-refine")
    out.mkdir(exist_ok=True)
    ledger = {}
    for row in selected:
        name = row["paint_id"]
        _, _, color, exposure = next(p for p in PAINTS if p[0] == name)
        folder = out / name
        folder.mkdir(exist_ok=True)
        ref = folder / "reference.mp4"
        paint_hint = (separated_albedo(source, color, refined) if args.albedo
                      else tone_paint(source, color, exposure * (.80 if args.deep_tone else 1), refined))
        write_reference(ref, paint_hint)
        code, encode = vae_job("encode", ref, folder, args.worker)
        revised_data = data | {name: read_latent(code)}
        revised = make_edit(revised_data, row, lm)
        weighted, effect = weight_guard(revised, data["base"], lm["guard"], layer)
        latent = folder / "edited.latent"
        save_latent(latent, weighted)
        clip, decode = vae_job("decode", latent, folder, args.worker)
        ledger[row["id"]] = {"original_order": row, "encode": encode, "decode": decode,
                             "weight": effect, "file": str(clip.relative_to(out))}
        print(f"{name}: alternative complete {encode['seconds']:.2f}s encode {decode['seconds']:.2f}s decode", flush=True)
    dump(out / "receipt.json", {"source": MASTER_SHA256, "scope": "three new variants with continuous paint support; no donor outside this source",
         "new_direct_generation": 0, "diffuse_darkening_enabled": args.deep_tone, "separate_albedo_enabled": args.albedo,
         "mean_original_paint_support": float(masks["paint"].mean()),
         "mean_refined_paint_support": float(refined.mean()),
         "orders": ledger})


if __name__ == "__main__":
    main()
