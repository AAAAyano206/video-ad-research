"""Register an original-H3 four-door donor onto a full-length coupe master.

CPU control preparation only. The checked controls can be submitted to scene.py
for an independent H3 VAE/isolated-weight/Hypit run. A CPU preview is not a
qualified video delivery.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / '.runtime/remaining-delivery/station-model/shadow-preserved'
SOURCE = ROOT / 'lienyu-h3-localized-edit/results/runs/holdout--vehicle.body_class--orchard-lane--seed-9223--T0'
DONOR = ROOT / 'lienyu-h3-ad-workbench/camera-vehicle-pilot/results/native/results/runs/parked-locked-24101'
FONT = '/System/Library/Fonts/Hiragino Sans GB.ttc'
NATIVE = (384, 256)
DELIVERY = (576, 384)
COUNT = 144
SCALE = DELIVERY[0] / NATIVE[0]
DONOR_FRAME = 126
WAGON_SHA = '5e01a524864dc2ed00a69b2c9535b248b4de0afc022b626a39aa7559a50e1a65'

# Native 384x256 observations read from the actual input clips. Each row is
# frame, rear center, front center, rear tire contact, front tire contact.
GROUND_MARKS = np.array([
    (0, 88, 180, 287, 181, 88, 208, 287, 209),
    (18, 87, 181, 285, 183, 87, 208, 285, 210),
    (36, 79, 183, 281, 184, 79, 209, 281, 210),
    (54, 76, 182, 276, 184, 76, 208, 276, 211),
    (72, 81, 184, 276, 186, 81, 209, 276, 211),
    (90, 77, 181, 277, 184, 77, 209, 277, 211),
    (108, 74, 184, 276, 182, 74, 209, 276, 209),
    (126, 81, 185, 284, 186, 81, 211, 284, 211),
    (143, 90, 183, 291, 184, 90, 210, 291, 211),
], dtype=np.float32)

DONOR_CENTERS = np.float32([[92, 172], [288, 171]])
DONOR_CONTACT = np.float32([[93, 196], [289, 196]])
DONOR_BODY = np.int32([
    [30,119],[53,115],[76,106],[105,98],[140,90],[166,88],[199,91],[221,97],
    [248,114],[263,121],[304,126],[337,135],[351,141],[357,149],[357,173],
    [350,181],[319,184],[312,187],[303,192],[289,196],[277,195],[269,191],
    [262,184],[124,184],[118,189],[109,194],[94,197],[81,196],[74,191],
    [66,183],[55,178],[35,173],[27,165],[26,143],[30,138],
])

# First-frame outline used solely to seed a per-frame source matte. Positions
# follow the observed tire contacts; the unedited setting comes from the shot.
SOURCE_START = np.float32([
    [27,132],[48,130],[70,125],[93,115],[121,108],[158,105],[183,107],
    [202,113],[226,129],[244,136],[282,138],[315,145],[331,154],[349,170],
    [353,184],[349,192],[319,195],[311,203],[298,208],[282,211],[266,205],
    [258,197],[117,197],[111,202],[101,209],[87,209],[74,205],[65,198],
    [50,196],[36,191],[29,182],[29,160],[33,152],
])

sys.path.insert(0, str(HERE.parent / 'replacement-wheel'))
from run import digest, high, prepare_master  # noqa: E402


def archive_meta(folder: Path) -> dict:
    receipt = folder / 'receipt.json'
    video = folder / 'video.mp4'
    history = folder / 'history.json'
    recorded = json.loads(receipt.read_text())
    graph = history.read_text()
    model = 'minimax_h3_fl2va_int8_convrot.safetensors'
    if (recorded['status'] != 'completed' or recorded['video_sha256'] != digest(video)
            or model not in graph or 'minimax_h3_video_vae_int8_convrot.safetensors' not in graph):
        raise ValueError('Asset lacks a matching original-H3 execution receipt.')
    return {'checkpoint': model, 'video_sha256': recorded['video_sha256'],
            'archive_receipt_sha256': digest(receipt), 'history_sha256': digest(history),
            'asset': str(video.relative_to(ROOT)), 'stage': recorded['variant']}


def affine(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    a = source[1] - source[0]
    b = target[1] - target[0]
    mult = complex(*b) / complex(*a)
    matrix = np.array([[mult.real, -mult.imag], [mult.imag, mult.real]], dtype=np.float32)
    move = target[0] - matrix @ source[0]
    return np.column_stack((matrix, move))


def mask_polygon(image: np.ndarray, shape: np.ndarray, narrow: int = 9) -> np.ndarray:
    hull = cv2.fillPoly(np.zeros(image.shape[:2], np.uint8), [np.rint(shape).astype(np.int32)], 1)
    border = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (narrow, narrow))
    outer = cv2.dilate(hull, border) > 0
    inner = cv2.erode(hull, border) > 0
    seed = np.full(hull.shape, cv2.GC_BGD, dtype=np.uint8)
    seed[outer] = cv2.GC_PR_BGD
    seed[hull > 0] = cv2.GC_PR_FGD
    seed[inner] = cv2.GC_FGD
    cv2.grabCut(image, seed, None, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 1,
                mode=cv2.GC_INIT_WITH_MASK)
    component = ((seed == cv2.GC_FGD) | (seed == cv2.GC_PR_FGD)).astype(np.uint8)
    _, regions, sizes, _ = cv2.connectedComponentsWithStats(component, connectivity=8)
    return regions == (int(np.argmax(sizes[1:, cv2.CC_STAT_AREA])) + 1)


def feather(mask: np.ndarray, width: float) -> np.ndarray:
    inward = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    return np.clip(inward / width, 0, 1).astype(np.float32)


def load_frame(video: Path, f: int) -> np.ndarray:
    frame = subprocess.check_output(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(video),
                                     '-vf', f'select=eq(n\\,{f})', '-frames:v', '1', '-an',
                                     '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'], timeout=25)
    return np.frombuffer(frame, dtype=np.uint8).reshape(NATIVE[1], NATIVE[0], 3).copy()


def fitted_xy(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:, :2].T + matrix[:, 2]


def color_paint(image: np.ndarray, region: np.ndarray) -> float:
    r, g, b = image.astype(np.float32).transpose(2, 0, 1)
    red = region & (r > 70) & (r > g*1.45) & (r > b*1.20)
    return float(np.median((r*.2126 + g*.7152 + b*.0722)[red])) if np.any(red) else 77.


def rgb_output(path: Path, sequence: np.ndarray, audio: Path) -> None:
    ff = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pixel_format', 'rgb24',
          '-video_size', f'{DELIVERY[0]}x{DELIVERY[1]}', '-framerate', '24', '-i', '-', '-i', str(audio),
          '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'libx264', '-threads', '2', '-preset', 'fast',
          '-crf', '12', '-pix_fmt', 'yuv420p', '-c:a', 'copy', '-movflags', '+faststart', str(path)]
    subprocess.run(ff, input=sequence.tobytes(), check=True, timeout=50)


def audio_bytes(path: Path) -> bytes:
    return subprocess.check_output(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(path), '-map', '0:a:0',
                                    '-ac', '2', '-ar', '48000', '-f', 's16le', '-'], timeout=25)


def figure(path: Path, actual: np.ndarray, guide: np.ndarray, donor: np.ndarray, mask: np.ndarray, donor_label: str):
    panel = Image.new('RGB', (1190, 1050), '#152431')
    draw = ImageDraw.Draw(panel)
    title = ImageFont.truetype(FONT, 24)
    font = ImageFont.truetype(FONT, 17)
    draw.text((16, 8), f'原 H3 双门跑车母版 · {donor_label} · 整车 CPU 配准', font=title, fill='white')
    draw.text((16, 40), '核对四门、车顶、前后灯及接地，原声不换。此处显示控制预览。', font=font, fill='#ade1e8')
    selected = np.where(mask[..., None], donor, 27).astype(np.uint8)
    for row, f in enumerate((0, 36, 72, 108, 143)):
        y = 75+row*193
        items = ((actual[f], '原母版'), (guide[f], '完整控制'), (selected, donor_label))
        for col, (img, label) in enumerate(items):
            x = 16+col*395
            draw.text((x, y), f'{f/24:.2f} 秒 {label}' if col != 2 else label, font=font, fill='white')
            if col != 2:
                area = Image.fromarray(img).crop((16, 115, 552, 340)).resize((375, 158), Image.Resampling.LANCZOS)
            else:
                area = Image.fromarray(img).crop((16, 69, 370, 211)).resize((375, 150), Image.Resampling.LANCZOS)
            panel.paste(area, (x, y+27))
    panel.save(path, quality=94, subsampling=0)


def donor_input(wagon: Path | None):
    if wagon is None:
        return (load_frame(DONOR/'video.mp4', DONOR_FRAME), DONOR_BODY, DONOR_CENTERS, DONOR_CONTACT,
                archive_meta(DONOR), DONOR_FRAME)
    if digest(wagon) != WAGON_SHA:
        raise ValueError('Use the registered synthetic wagon reference for these observed landmarks.')
    with Image.open(wagon) as photo:
        if photo.size != (1536, 1024):
            raise ValueError('Wagon landmarks require the original 1536 by 1024 plate.')
        donor = np.asarray(photo.convert('RGB').resize(NATIVE, Image.Resampling.LANCZOS)).copy()
    outlines = np.float32([
        [79,612],[96,598],[96,531],[107,500],[129,456],[150,413],[168,369],[182,359],
        [232,357],[274,339],[315,334],[709,334],[754,341],[797,355],[859,368],
        [911,393],[970,436],[1034,480],[1102,490],[1276,510],[1370,526],[1415,550],
        [1436,574],[1443,601],[1463,623],[1460,678],[1448,710],[1406,721],[1314,739],
        [1291,743],[1272,765],[1241,782],[1195,787],[1151,778],[1111,761],[1088,736],
        [517,733],[487,748],[469,766],[438,781],[390,786],[352,782],[321,765],
        [299,741],[284,716],[245,716],[122,702],[91,685],[81,653],
    ]) / 4
    centers = np.float32([[394,686],[1196,686]]) / 4
    contact = np.float32([[394,786],[1196,787]]) / 4
    ref = {'stage': 'ImageGen fictional unbranded photorealistic reference still', 'image_sha256': WAGON_SHA,
           'vehicle_shape': 'estate wagon', 'used_as_direct_final_video_or_h3_video': False,
           'camera_reference': archive_meta(DONOR), 'camera_reference_frame': DONOR_FRAME}
    return donor, outlines, centers, contact, ref, None


def wagon_ground_references(original, marks, frame, exposed, yy, xx):
    """Recover a covered contact shadow only when the same shot supplies it."""
    contacts = marks[frame, 2:]*SCALE
    axle = marks[frame, :2]*SCALE
    plausible = np.zeros_like(exposed)
    for (wheel_x, floor_y), (_, axle_y) in zip(contacts, axle, strict=True):
        plausible |= ((np.abs(xx-wheel_x) <= 45) & (yy >= axle_y+.59*(floor_y-axle_y))
                      & (yy <= floor_y+7))
    ys, xs = np.where(exposed & plausible)
    patch = np.zeros_like(original[frame])
    support = np.zeros_like(exposed)
    if not len(ys):
        return patch, support
    samples = []
    for offset in (-12,-9,-6,-3,3,6,9,12):
        ref = frame+offset
        if not 0 <= ref < COUNT:
            continue
        xy = np.rint(fitted_xy(affine(contacts, marks[ref,2:]*SCALE), np.column_stack((xs,ys)))).astype(int)
        px = original[ref, np.clip(xy[:,1],0,DELIVERY[1]-1), np.clip(xy[:,0],0,DELIVERY[0]-1)]
        samples.append(px)
    stack = np.stack(samples)
    brightest = stack.max(axis=2)
    eligible = (brightest < 65) & (brightest-stack.min(axis=2) < 20)
    use = eligible.sum(axis=0) >= 3
    if use.any():
        reference = np.nanmedian(np.where(eligible[:,use,None],stack[:,use],np.nan),axis=0)
        patch[ys[use],xs[use]] = np.rint(reference).astype(np.uint8)
        support[ys[use],xs[use]] = True
    return patch, support


def prepare(out: Path, wagon: Path | None = None) -> None:
    cv2.setNumThreads(2)
    out.mkdir(parents=True, exist_ok=True)
    origin = archive_meta(SOURCE)
    donor, body, donor_centers, donor_contact, appearance, donor_frame = donor_input(wagon)
    master, _, _ = prepare_master(out/'master-prep', (SOURCE/'video.mp4', origin['video_sha256']))
    origin_path = out/'master-receipt.json'
    origin_path.write_text(json.dumps(origin, ensure_ascii=False, indent=2)+'\n')
    original = high.read(master)
    donor_fg = mask_polygon(donor, body)
    d_alpha = feather(donor_fg, 1.8)
    donor_color = color_paint(donor, donor_fg)
    # Premultiply before warping so station rail colors never leak off the
    # source cutout into the new car's silhouettes.
    premultiplied = donor.astype(np.float32) * d_alpha[..., None]
    marks = np.stack([np.interp(np.arange(COUNT), GROUND_MARKS[:, 0], GROUND_MARKS[:, i])
                      for i in range(1, GROUND_MARKS.shape[1])], axis=1).reshape(COUNT, 4, 2).astype(np.float32)
    source_fit = marks[0, 2:]
    guide, mattes, contact_shadows = [], [], []
    frame_notes = []
    yy, xx = np.indices(DELIVERY[::-1])
    for f, picture in enumerate(original):
        source_transform = affine(source_fit, marks[f, 2:])
        master_car = mask_polygon(picture, fitted_xy(source_transform, SOURCE_START)*SCALE, narrow=11)
        warp = affine(donor_contact, marks[f, 2:]) * SCALE
        body_alpha = cv2.warpAffine(d_alpha, warp, DELIVERY, flags=cv2.INTER_LINEAR)
        body_rgb = cv2.warpAffine(premultiplied, warp, DELIVERY, flags=cv2.INTER_LINEAR)
        old_visible = master_car & (body_alpha < .20)
        image_high, image_low = picture.max(axis=2), picture.min(axis=2)
        center, contact = marks[f, :2].mean(axis=0), marks[f, 2:].mean(axis=0)
        # Dark, weakly chromatic pixels below the axle but between the two
        # tire contacts belong to the original contact shadow. Initial broad
        # vehicle segmentation also found those pixels; they need no inpaint.
        lower_plane = (center[1]+(contact[1]-center[1])*.53)*SCALE
        contact_shadow = old_visible & (yy >= lower_plane) & (image_high < 86) & (image_high-image_low < 28)
        contact_shadow &= (xx >= marks[f, 2, 0]*SCALE-13) & (xx <= marks[f, 3, 0]*SCALE+13)
        if wagon:
            # The exposed dark crescent at the front tire footprint belongs to
            # the original road shadow. Keep it below the tire's contact arc
            # and separate from the bright body and the forward bumper tip.
            front_x, front_y = marks[f, 3]*SCALE
            axle_y = marks[f, 1, 1]*SCALE
            ground_crescent = ((xx >= front_x+10) & (xx <= front_x+43)
                               & (yy >= axle_y+.61*(front_y-axle_y)) & (yy <= front_y+5)
                               & (image_high < 65) & (image_high-image_low < 20))
            contact_shadow |= old_visible & ground_crescent
        exposed = old_visible & ~contact_shadow
        exposed_thickness = float(cv2.distanceTransform(exposed.astype(np.uint8), cv2.DIST_L2, 5).max())
        supported_shadow = np.zeros_like(exposed)
        if wagon and exposed_thickness > 6:
            shadow_rgb, supported_shadow = wagon_ground_references(original, marks, f, exposed, yy, xx)
        unsupported = exposed & ~supported_shadow
        exposed_pad = cv2.dilate(exposed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        unsupported_pad = cv2.dilate(unsupported.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        unsupported_pad &= ~supported_shadow
        exposed_thickness = float(cv2.distanceTransform(unsupported.astype(np.uint8), cv2.DIST_L2, 5).max())
        # Restore just the old edge exposed by the new silhouette. The clip is
        # rejected if the uncovered strip cannot be restored locally.
        clean = picture.copy()
        if supported_shadow.any():
            clean[supported_shadow] = shadow_rgb[supported_shadow]
        backdrop = cv2.inpaint(clean, unsupported_pad.astype(np.uint8), 3, cv2.INPAINT_TELEA)
        light = np.clip((color_paint(picture, master_car)/max(donor_color, 1.))**.5, .82, 1.28)
        merged = backdrop.astype(np.float32)*(1-body_alpha[..., None]) + body_rgb*light
        wheels = np.zeros(picture.shape[:2], np.float32)
        for center in marks[f, :2]:
            cv2.circle(wheels, tuple(np.rint(center*SCALE).astype(int)), int(20*SCALE), 1, -1)
        wheels = cv2.GaussianBlur(wheels, (0, 0), sigmaX=2.3)*np.clip(body_alpha/.78, 0, 1)
        merged = merged*(1-wheels[..., None]) + picture*wheels[..., None]
        scope = np.maximum(body_alpha, exposed_pad.astype(np.float32))
        scope = cv2.dilate(scope.astype(np.float32), np.ones((5, 5), np.uint8))
        scope[contact_shadow] = 0.
        merged = np.rint(merged).clip(0, 255).astype(np.uint8)
        merged[scope == 0] = picture[scope == 0]
        guide.append(merged)
        mattes.append(scope)
        contact_shadows.append(contact_shadow)
        centers_fit = fitted_xy(warp, donor_centers)
        center_error = np.linalg.norm(centers_fit - marks[f, :2]*SCALE, axis=1)
        shadow_delta = np.count_nonzero((scope == 0) & np.any(merged != picture, axis=-1))
        roof_source = np.argwhere(master_car)[:, 0].min()
        roof_donor = np.argwhere(body_alpha >= .65)[:, 0].min()
        frame_notes.append({'frame': f, 'source_mask_pixels': int(np.count_nonzero(master_car)),
            'edited_pixels': int(np.any(merged != picture, axis=-1).sum()),
            'same_frame_source_exposed_pixels': int(np.count_nonzero(exposed)),
            'supported_temporal_shadow_pixels': int(np.count_nonzero(supported_shadow)),
            'original_contact_shadow_pixels_retained': int(np.count_nonzero(contact_shadow)),
            'restore_max_half_width_px': round(exposed_thickness, 3),
            'outside_protection_changed_pixels': int(shadow_delta),
            'held_out_wheel_center_error_px': np.round(center_error, 3).tolist(),
            'new_roof_elevation_px': int(roof_source - roof_donor),
            'source_wheel_centers_xy': (marks[f, :2]*SCALE).tolist(),
            'source_tire_contacts_xy': (marks[f, 2:]*SCALE).tolist(),
            'visible_donor_scale': round(float(np.linalg.norm(warp[0, :2]) / SCALE), 5)})
    picture, matte = np.array(guide), np.array(mattes, dtype=np.float32)
    protected = matte == 0
    roi = np.zeros(protected.shape, bool)
    roi[:, 322:] = True
    ground = roi & protected
    upper = np.zeros(protected.shape, bool)
    upper[:, :85] = True
    upper &= protected
    if np.any(picture[protected] != original[protected]) or not (matte > .6).any(axis=(1, 2)).all():
        raise AssertionError('Whole-vehicle control does not retain the original background contract.')
    half_width = np.array([row['restore_max_half_width_px'] for row in frame_notes])
    center_max = np.array([max(row['held_out_wheel_center_error_px']) for row in frame_notes])
    exposed_ratio = np.array([row['same_frame_source_exposed_pixels']/row['source_mask_pixels']
                              for row in frame_notes])
    # Initial visual admission uses these thresholds independently of VAE.
    eval_quality = {'all_frames_have_edit': len(frame_notes) == COUNT,
                    'restoration_half_width_below_6_working_pixels': bool(half_width.max() <= 6),
                    'exposure_below_8pct_all_frames': bool(exposed_ratio.max() <= .08),
                    'median_heldout_wheel_center_error_below_10px': bool(np.median(center_max) <= 10),
                    'outside_geometry_exact': bool(np.array_equal(picture[protected], original[protected]))}
    report = {'stage': '144-frame original-H3 whole-car and wheel-ground CPU control',
              'delivery_claim': 'none; visual admission is separate from VAE/Hypit and commercial approval',
              'source_sha256': origin['video_sha256'], 'sized_source_sha256': digest(master),
              'source_asset': origin, 'donor_asset': appearance, 'donor_frame': donor_frame,
              'frames': COUNT, 'output_size': list(DELIVERY),
              'grade': eval_quality, 'admit_controls': all(eval_quality.values()),
              'heldout_wheel_center_error_median_max_px': [round(float(np.median(center_max)),3),
                                                            round(float(center_max.max()),3)],
              'old_body_exposed_ratio_median_max': [round(float(np.median(exposed_ratio)),5),
                                                    round(float(exposed_ratio.max()),5)],
              'maximum_disocclusion_halfwidth_px': round(float(half_width.max()),3),
              'original_contact_shadow_pixels_per_frame_median': round(float(np.median(
                  [row['original_contact_shadow_pixels_retained'] for row in frame_notes])), 3),
              'roof_elevation_median_px': round(float(np.median([row['new_roof_elevation_px'] for row in frame_notes])),3),
              'frames_detail': frame_notes}
    figure(out/'station-control-comparison.jpg', original, picture, donor, donor_fg,
           '虚构旅行车参考静帧' if wagon else '试车场四门轿车真实供体')
    rgb_output(out/'control-preview.mp4', picture, master)
    if audio_bytes(out/'control-preview.mp4') != audio_bytes(master):
        raise ValueError('Original audio PCM changed in the preview.')
    report['source_pcm_equal'] = True
    if report['admit_controls']:
        np.savez_compressed(out/'controls.npz', guide=picture, matte=matte, guard_ground=ground,
                            guard_upper=upper, guard_contact_shadow=np.stack(contact_shadows),
                            guard_outside=protected)
        report['controls_sha256'] = digest(out/'controls.npz')
    (out/'control.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('frames_detail','source_asset','donor_asset')},
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=WORK)
    cli.add_argument('--wagon-photo', type=Path)
    args = cli.parse_args()
    if args.wagon_photo and args.out == WORK:
        cli.error('Use a separate output directory for the experimental wagon reference.')
    prepare(args.out.resolve(), args.wagon_photo)
