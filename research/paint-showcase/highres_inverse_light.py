"""Estimate unobserved illumination from the frozen silver body's moving reflections."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import highres_hdri_target as hdri
import highres_normal_target as normal
from highres_merge import checked, load

HIGH, REF, MAT = hdri.HIGH, hdri.REF, hdri.MATERIAL
WORK = HIGH.WORK.parent
ANGLE_SIZE, SURFACE_SIZE = (128, 64), (48, 24)


def coords(az, el, u, v):
    ax = ((az + np.pi) / (2. * np.pi) * ANGLE_SIZE[0]) % ANGLE_SIZE[0]
    ay = np.clip((.5 - el / np.pi) * (ANGLE_SIZE[1] - 1), 0, ANGLE_SIZE[1] - 1)
    sx = np.clip((u + .10) / 1.20 * (SURFACE_SIZE[0] - 1), 0, SURFACE_SIZE[0] - 1)
    sy = np.clip((v + .08) / 1.16 * (SURFACE_SIZE[1] - 1), 0, SURFACE_SIZE[1] - 1)
    return tuple(np.asarray(field, dtype=np.float32) for field in (ax, ay, sx, sy))


def sample(atlas, x, y, border):
    shape = x.shape
    if x.ndim == 1:
        x, y = x[:, None], y[:, None]
    return cv2.remap(atlas, x, y, cv2.INTER_LINEAR, borderMode=border).reshape(shape)


def smooth_bins(x, y, target, width, height, sigma, wrap=False):
    ix = np.rint(x).astype(int) % width if wrap else np.rint(x).astype(int).clip(0, width - 1)
    iy = np.rint(y).astype(int).clip(0, height - 1)
    index = iy * width + ix
    counts = np.bincount(index, minlength=width*height).reshape(height, width).astype(np.float32)
    values = np.bincount(index, weights=target, minlength=width*height).reshape(height, width).astype(np.float32)
    if wrap:
        count = hdri.roughness(counts, sigma * 360. / width)
        total = hdri.roughness(values, sigma * 360. / width)
    else:
        count, total = (cv2.GaussianBlur(grid, (0, 0), sigma) for grid in (counts, values))
    return total / (count + .18), count


def predict(angle, coverage, frame):
    ax, ay, _, _ = frame
    correction = sample(angle, ax, ay, cv2.BORDER_WRAP)
    support = sample(coverage, ax, ay, cv2.BORDER_WRAP)
    return correction * REF.smoothstep(support, .17, 1.45), support


def figure(path, angular, coverage, before, after, boxes, metrics):
    canvas = Image.new('RGB',(1498,658),'#eef3f5')
    draw = ImageDraw.Draw(canvas)
    font = MAT.codec.font
    draw.text((16,14),'从银灰车漆反推反射方向 · 留出对照',font=font(27,True),fill='#132f3d')
    draw.text((16,53),'用已观察到的车漆反光补正海岸全景。相机、车身与取样区域保持固定。',font=font(17),fill='#325269')
    for j, label in enumerate(('拟合的方向亮度变化','同母版全景亮度','逆向拟合参考')):
        draw.text((16+j*493,91),label,font=font(19,True),fill='#132f3d')
    scale = max(float(np.max(np.abs(angular))),1e-8)
    sign = np.clip(angular/scale,-1,1)
    atlas = np.stack((np.maximum(sign,0),.22*(coverage>.17),np.maximum(-sign,0)),axis=-1)
    canvas.paste(Image.fromarray(MAT.rounded(atlas)).resize((476,240),Image.Resampling.BILINEAR),(16,121))
    for row, i in enumerate(hdri.TEST):
        box = tuple(round(x*1.5) for x in boxes[i]['track_box'])
        for j, data in enumerate((before,after),1):
            crop = Image.fromarray(data[i]).crop(box)
            ratio = min(474./crop.width,139./crop.height)
            image = crop.resize((round(crop.width*ratio),round(crop.height*ratio)),Image.Resampling.LANCZOS)
            canvas.paste(image,(16+j*493,121+170*row))
        stats = metrics[str(i)]
        caption = f'{i/24.:.2f} 秒  误差下降 {100.*stats["relative_reduction"]:.1f}%'
        draw.text((509,264+170*row),caption,font=font(15),fill='#325269')
        draw.text((1002,264+170*row),f'漆面亮度平均变化 {stats["native_luma_change_mean_abs"]:.2f}',font=font(15),fill='#325269')
    canvas.save(path,quality=94)


def run(out, base):
    out.mkdir(parents=True, exist_ok=True)
    proof = load(base / 'lineage.json')
    original_light = load(hdri.OUT / 'receipt.json')
    estimated = load(normal.OUT / 'receipt.json')
    current = checked(base / 'red.mp4', proof['selected_picture_sha256'])
    if (REF.digest(MAT.MASTER) != proof['master_sha256'] or not original_light['heldout_gate_passed']
            or proof['h3_direct_used_as_input'] is not False
            or proof['target_sha256'] != REF.digest(hdri.OUT / 'receipt.json')):
        raise ValueError('Require the tracked same-shot HDRI source, prior holdout and selected native media')
    _, atlas, asset = hdri.read_atlas(hdri.OUT)
    silver, _, _, _, door, _, _, _, _ = MAT.tracking.source_state()
    boxes = load(normal.TRACK)['frame_observations']
    geometry = checked(normal.OUT / 'masks.npz', estimated['pre_encode_mask_sha256'])
    with np.load(geometry, allow_pickle=False) as arrays:
        publish_matte = arrays['normal'].astype(np.float32)
        surface_normals = arrays['surface_normals']
        white = arrays['white'].astype(np.float32)
    yaw, gain = (original_light[key] for key in ('fitted_yaw_degrees','fitted_positive_gain'))
    records, training, target_samples = [], [], []
    for i, frame in enumerate(silver):
        u, v, view = normal.side_coordinates(boxes[i]['track_box'], i, door[i], frame.shape[:2])
        az, el = hdri.ricochet(surface_normals[i], view)
        region = cv2.resize(publish_matte[i], (384, 256), interpolation=cv2.INTER_AREA)
        axes = coords(az, el, u, v)
        observed = hdri.observable_band(frame.astype(np.float32) @ REF.LUMA / 255., region)
        initial = hdri.observable_band(white[i], region)
        initial += gain * hdri.observable_band(hdri.make_delta(atlas, (az, el), region, yaw), region)
        residual = observed - initial
        records.append((axes, region, residual))
        if i in hdri.TRAIN:
            selection = np.flatnonzero((region > .22).ravel())[::4]
            training.append(np.stack([field.ravel()[selection] for field in axes]))
            target_samples.append(residual.ravel()[selection])
    ax, ay, sx, sy = np.concatenate(training, axis=1)
    wanted = np.concatenate(target_samples)
    diffuse = np.zeros_like(wanted)
    for _ in range(3):
        angular, coverage = smooth_bins(ax, ay, wanted - diffuse, *ANGLE_SIZE, 1.20, wrap=True)
        reflection = sample(angular, ax, ay, cv2.BORDER_WRAP)
        body, _ = smooth_bins(sx, sy, wanted - reflection, *SURFACE_SIZE, 1.65)
        diffuse = sample(body, sx, sy, cv2.BORDER_REFLECT101)
    metrics = {}
    base_pixels = HIGH.read(current)
    candidate = base_pixels.copy()
    masks = np.empty_like(publish_matte, dtype=np.float16)
    for i, (axes, region, residual) in enumerate(records):
        angular_detail, support = predict(angular, coverage, axes)
        correction = hdri.observable_band(angular_detail, region)
        candidate[i], masks[i] = hdri.target_image(base_pixels[i], correction, publish_matte[i], .75)
        if np.any(candidate[i, masks[i] == 0] != base_pixels[i, masks[i] == 0]):
            raise ValueError('The recovered illumination touched a protected source pixel')
        if i in hdri.TEST:
            selected = region > .22
            left = float(np.mean(residual[selected] ** 2))
            right = float(np.mean((residual - correction)[selected] ** 2))
            y_delta = (candidate[i].astype(np.float32) - base_pixels[i]) @ REF.LUMA
            active = masks[i] > .20
            metrics[str(i)] = {'fixed_hdri_mse': left,'inverse_reflectance_mse': right,'relative_reduction': (left - right) / left,
                               'angular_supported_fraction': float((support[selected] > .17).mean()),
                               'native_luma_change_mean_abs': float(np.abs(y_delta[active]).mean()) if np.any(active) else 0.}
    atlas_file = out / 'inverse-direction.npz'
    np.savez_compressed(atlas_file, angular=angular, support=coverage, diffuse=body)
    illustration = out / 'focus.jpg'
    figure(illustration, angular, coverage, base_pixels, candidate, boxes, metrics)
    improvement = [item['relative_reduction'] for item in metrics.values()]
    effect = [item['native_luma_change_mean_abs'] for item in metrics.values()]
    admitted = min(improvement) >= -.015 and float(np.mean(improvement)) > .045 and min(effect) >= .65
    paths, mask_sha = {}, None
    if admitted:
        for key, frames in (('neutral',base_pixels),('normal',candidate)):
            path = out / f'{key}.mp4'
            HIGH.output(path, frames, 0, tail=14)
            paths[key] = REF.digest(path)
        np.savez_compressed(out / 'masks.npz', normal=masks)
        mask_sha = REF.digest(out / 'masks.npz')
    REF.dump(out / 'receipt.json', {'method':'separate silver-surface variation from reflected-direction luminance using alternating regularized maps',
             'master_sha256':proof['master_sha256'],'native_source_sha256':proof['selected_picture_sha256'],
             'geometry_receipt_sha256':REF.digest(normal.OUT / 'receipt.json'),'public_hdr_proxy_asset_sha256':asset['file_sha256'],
             'direction_map_sha256':REF.digest(atlas_file),'training_samples':int(len(wanted)),
             'heldout_frames':list(hdri.TEST),'heldout':metrics,'emitted':admitted,'reference_sha256s':paths,
             'pre_encode_mask_sha256':mask_sha,'h3_direct_used_as_input':False,'focus_sha256':REF.digest(illustration)})
    print(metrics, 'emitted', admitted, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', type=Path, default=WORK / 'highres-hdri/gain-0.86')
    cli.add_argument('--out', type=Path, default=WORK / 'highres-inverse-light-source')
    args = cli.parse_args()
    cv2.setNumThreads(2)
    run(args.out.resolve(), args.base.resolve())
