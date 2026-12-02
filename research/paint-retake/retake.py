"""Build material-aware red, blue and green edits on the frozen fresh100 master."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "research" / "fresh100"))
from edit_batch import (HEIGHT, MASTER_SHA256, WIDTH, FRAME_COUNT, digest, dump,
                        latent_mask, projection, read_latent, read_rgb, save_latent,
                        vae_job, weight_guard, write_reference)

MATERIALS = {
    "red": (.88, .077, .050),
    "blue": (.090, .230, .86),
    "green": (.073, .61, .305),
}
PROFILES = {
    "coat": {"base_glint": .032, "narrow_gain": .32, "broad_gain": .14,
             "lift": (.0, .007, .012), "diffuse_gain": .97},
    "bright": {"base_glint": .028, "narrow_gain": .40, "broad_gain": .13,
               "lift": (.003, .010, .014), "diffuse_gain": 1.16},
    "cobalt": {"base_glint": .022, "narrow_gain": .29, "broad_gain": .095,
               "lift": (.006,.006,.014), "diffuse_gain": 1.025, "albedo": (.073,.205,.96)},
}


def to_linear(rgb):
    rgb = np.asarray(rgb, dtype=np.float32)
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)


def to_rgb(linear):
    linear = np.clip(linear, 0, 1)
    return np.where(linear <= .0031308, linear*12.92, 1.055*linear**(1/2.4)-.055)


def blur(values, radius):
    image = Image.fromarray(np.rint(np.clip(values, 0, 1)*255).astype(np.uint8))
    return np.asarray(image.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255


def material_frame(source, paint, shoulder, albedo, settings):
    image = source.astype(np.float32) / 255
    linear = to_linear(image)
    y = linear @ np.asarray([.2126, .7152, .0722], dtype=np.float32)

    # Estimate local panel illumination only from painted pixels. This avoids
    # letting dark wheel wells or windows create fake bright outlines.
    denominator = blur(paint, 7.0)
    base_light = np.divide(blur(y*paint, 7.0), denominator,
                           out=y.copy(), where=denominator >= .075)
    narrow = np.clip((y-base_light-.018)/(.09+.27*base_light), 0, 1)
    broad = np.clip((y-.18)/.56, 0, 1)
    glint = settings["base_glint"] + settings["narrow_gain"]*narrow + settings["broad_gain"]*broad
    # Attenuate the inherited silver on broad shoulder flats, while narrow
    # glints still follow the master. Cooler actual reflected highlights are
    # retained proportional to their local contrast.
    glint = np.clip(glint - .075*shoulder*broad*(1-narrow), .018, .50)
    shade = np.power(y, .92) * settings["diffuse_gain"]
    diffuse = shade[..., None] * albedo + np.asarray(settings["lift"], dtype=np.float32)*y[..., None]
    result = diffuse * (1-glint[..., None]) + linear * glint[..., None]
    out = image + paint[...,None]*(to_rgb(result)-image)
    return np.rint(np.clip(out,0,1)*255).astype(np.uint8)


def mask_data(path, edge_path=None):
    with np.load(path, allow_pickle=False) as src:
        required = ("paint", "guard", "car", "shoulder")
        result = {k: src[k].astype(np.float32) for k in required}
    if edge_path:
        with np.load(edge_path, allow_pickle=False) as edges:
            result.update({k: edges[k].astype(np.float32) for k in ("paint", "guard")})
    for key, values in result.items():
        if values.shape != (FRAME_COUNT, HEIGHT, WIDTH):
            raise ValueError(f"Wrong shape for {key}: {values.shape}")
        if values.max() > 1:
            values /= 255
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise ValueError(f"Invalid mask: {key}")
    # Both observations can contribute softly near a boundary. If the paint
    # matte/exclusion overlap strongly, freeze the protected pixel.
    result["paint"] *= 1 - np.clip((result["guard"]-.26)/.44, 0, 1)
    return result


def make_target(rgb, mask, color, profile):
    p = PROFILES[profile]
    albedo = np.asarray(p.get("albedo", MATERIALS[color]), dtype=np.float32)
    return np.stack([material_frame(frame, paint, shoulder, albedo, p)
                     for frame, paint, shoulder in zip(rgb, mask["paint"], mask["shoulder"], strict=True)])


def flow_maps(source):
    """Find high-confidence neighbor correspondences on the frozen master."""
    import cv2

    cv2.setNumThreads(2)
    y, x = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)
    grey = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in source]
    maps = {}
    for n, (first, following) in enumerate(zip(grey[:-1], grey[1:], strict=True)):
        forward = cv2.calcOpticalFlowFarneback(first, following, None, .5, 3, 17, 3, 5, 1.15, 0)
        backward = cv2.calcOpticalFlowFarneback(following, first, None, .5, 3, 17, 3, 5, 1.15, 0)
        for i, j, flow, reverse in ((n,n+1,forward,backward),(n+1,n,backward,forward)):
            xx = x+flow[...,0]
            yy = y+flow[...,1]
            return_flow = cv2.remap(reverse, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            confidence = np.linalg.norm(flow+return_flow,axis=-1) < 1.15
            confidence &= (xx>=0)&(xx<WIDTH-1)&(yy>=0)&(yy<HEIGHT-1)
            maps[i,j] = (xx,yy,confidence)
    return maps


def smooth_moving_material(source, target, paint, maps):
    """Smooth only color changes carried by the same surface between frames."""
    import cv2

    delta = target.astype(np.float32)-source
    for _ in range(2):
        result = np.empty_like(delta)
        for i, center in enumerate(delta):
            numerator = center.copy()
            denominator = np.ones(center.shape[:2],dtype=np.float32)
            for j in (i-1,i+1):
                if not 0 <= j < FRAME_COUNT:
                    continue
                xx,yy,valid = maps[i,j]
                matched = cv2.remap(paint[j],xx,yy,cv2.INTER_LINEAR)
                influence = .82 * paint[i] * matched * valid
                transported = cv2.remap(delta[j],xx,yy,cv2.INTER_LINEAR)
                numerator += influence[...,None]*transported
                denominator += influence
            result[i] = numerator/denominator[...,None]
        delta = result
    return np.rint(np.clip(source+delta,0,255)).astype(np.uint8)


def latent_regions(masks):
    paint = latent_mask(masks["paint"])
    # VAE receptive fields overlap, so preserve enough support around thin
    # panels to carry highlights without applying a hard line in latent space.
    car = latent_mask(masks["car"])
    guard = latent_mask(masks["guard"])
    region = np.clip(.36 + .24*np.clip(1.8*car,0,1) + .40*np.clip(2.25*paint,0,1), .36, 1.0)
    region *= (1 - .24*guard)
    return region, guard


def trial(work, source, masks_path, profiles, workers, motion_filter=False, edge_path=None, colors=tuple(MATERIALS)):
    if digest(source) != MASTER_SHA256:
        raise ValueError("Unexpected fresh100 master fingerprint")
    work.mkdir(parents=True, exist_ok=True)
    masks = mask_data(masks_path, edge_path)
    frames = read_rgb(source)
    maps = flow_maps(frames) if motion_filter else None
    base_dir = work/"neutral"
    base_dir.mkdir(exist_ok=True)
    neutral = base_dir/"reference.mp4"
    write_reference(neutral, frames)
    code, base_receipt = vae_job("encode", neutral, base_dir, workers[0])
    base = read_latent(code)
    weights = projection(work)
    region, guard = latent_regions(masks)
    jobs = [(color, profile) for profile in profiles for color in colors]

    def lane(worker, selected):
        result = {}
        for color, profile in selected:
            name = f"{color}-{profile}"
            dest = work / name
            dest.mkdir(exist_ok=True)
            reference = dest/"reference.mp4"
            if not reference.is_file():
                target = make_target(frames, masks, color, profile)
                if maps is not None:
                    target = smooth_moving_material(frames,target,masks["paint"],maps)
                write_reference(reference,target)
            code, encoded = vae_job("encode", reference, dest, worker)
            donor = read_latent(code)
            edit = base + region*(donor-base)
            adjusted, effect = weight_guard(edit, base, guard, weights)
            if effect["rank"] != 1:
                raise ArithmeticError(f"{name} did not apply a rank-one adjustment")
            path = dest/"edited.latent"
            save_latent(path, adjusted)
            video, decoded = vae_job("decode", path, dest, worker)
            if decoded["input_sha256"] != digest(path) or decoded["output_sha256"] != digest(video):
                raise ValueError(f"Stale VAE lineage: {name}")
            result[name] = {"color":color,"profile":profile,
                            "profile_parameters": PROFILES[profile], "reference_sha256":digest(reference),
                            "encode":encoded,"decode":decoded,"weight_adjustment":effect,
                            "stock_decode_file":f"{name}/hero.mp4"}
            print(f"{name}: {encoded['seconds']:.3f}s encode, {decoded['seconds']:.3f}s decode", flush=True)
        return result

    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        futures = [pool.submit(lane,worker,jobs[i::len(workers)]) for i,worker in enumerate(workers)]
        result = {key:value for future in futures for key,value in future.result().items()}
    dump(work/"lineage.json", {"master_sha256":MASTER_SHA256, "mask_sha256":digest(masks_path),
        "edge_masks_sha256": digest(edge_path) if edge_path else None,
        "motion_filtered_reference": motion_filter, "neutral_reference_sha256": digest(neutral), "neutral_encoding":base_receipt,
        "scope":"same master only; direct H3 comparisons are never read", "text_to_video_calls":0,
        "basis_encoding_count":1+len(result), "decode_count":len(result), "jobs":result})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=REPO/".runtime/paint-retake/model")
    p.add_argument("--master",type=Path,default=REPO/".runtime/fresh100/sources/master.mp4")
    p.add_argument("--masks",type=Path,required=True)
    p.add_argument("--edge-masks",type=Path)
    p.add_argument("--profiles", choices=tuple(PROFILES), nargs="+",default=["coat","bright"])
    p.add_argument("--colors",choices=tuple(MATERIALS),nargs="+",default=list(MATERIALS))
    p.add_argument("--motion-filter",action="store_true")
    p.add_argument("--workers",type=int,nargs="+",choices=(2,3,4),default=[2,3,4])
    args = p.parse_args()
    if len(set(args.workers)) != len(args.workers):
        raise ValueError("Each research worker may occur only once")
    trial(args.work.resolve(),args.master.resolve(),args.masks.resolve(),args.profiles,args.workers,args.motion_filter,args.edge_masks,args.colors)


if __name__ == "__main__":
    main()
