"""Repair a brief donor flash using the same gallery surfaces from nearby frames."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inventory import FONT, ROOT, digest, write_json

DEFAULT_SOURCE = ROOT / '.runtime/replacement-environment-batch/flow/arcade'
DEFAULT_OUTPUT = ROOT / '.runtime/replacement-environment-library/arcade-stable'


def red_excess(rgb):
    red, green, blue = np.moveaxis(rgb.astype(np.float32), -1, 0)
    return (red > 120) & (red - green > 40) & (np.maximum(red - green, red - blue) > 55)


def align(template, donor, stable):
    def gray(rgb):
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    before, anchor = gray(template), gray(donor)
    points = cv2.goodFeaturesToTrack(before, 300, .01, 7, mask=stable.astype(np.uint8))
    if points is None:
        raise ValueError('No clean masonry features were found in the affected gallery frame.')
    shifted, tracked, _ = cv2.calcOpticalFlowPyrLK(before, anchor, points, None, winSize=(21, 21), maxLevel=3)
    if shifted is None or tracked is None:
        raise ValueError('The adjacent gallery frame could not be aligned.')
    valid = tracked[:, 0] != 0
    transform, inliers = cv2.estimateAffinePartial2D(shifted[valid], points[valid], method=cv2.RANSAC,
                                                      ransacReprojThreshold=2.)
    if transform is None or inliers is None or int(inliers.sum()) < 20:
        raise ValueError('Too few clean gallery features supported the same-scene alignment.')
    height, width = before.shape
    aligned = cv2.warpAffine(donor, transform, (width, height), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
    return aligned, int(inliers.sum())


def compare(output, before, after, frames):
    width, height = 1150, 125 + len(frames) * 144
    image = Image.new('RGB', (width, height), '#142635')
    canvas = ImageDraw.Draw(image)
    heading = ImageFont.truetype(FONT, 25)
    body = ImageFont.truetype(FONT, 17)
    canvas.text((20, 15), '玻璃廊柱远景 · 修复供体短时灯色溢出', font=heading, fill='white')
    canvas.text((20, 55), '同一供体近帧对齐后，只替换红光污染区', font=body, fill='#a7cbd8')
    for col, (sequence, label) in enumerate(((before, '原配准'), (after, '去闪后引导'))):
        x = 22 + col * 560
        canvas.text((x, 91), label, font=body, fill='white')
        for i, frame in enumerate(frames):
            tile = Image.fromarray(sequence[frame]).crop((0, 0, 560, 145)).resize((534, 138))
            image.paste(tile, (x, 121 + 144*i))
            canvas.text((x+6, 123+144*i), f'{frame/24:.2f} 秒', font=body, fill='white',
                        stroke_width=2, stroke_fill='#18232a')
    image.save(output, quality=93, subsampling=0)


def repair(source, output):
    cv2.setNumThreads(2)
    identity = json.loads((source/'control.json').read_text())
    archive = source/'controls.npz'
    if digest(archive) != identity['controls_sha256']:
        raise ValueError('Archived original H3 gallery guide changed.')
    with np.load(archive, allow_pickle=False) as stored:
        fields = {name: stored[name] for name in stored.files}
    guide = fields['guide']
    matte = fields['matte']
    affected = np.stack([red_excess(frame) for frame in guide]) & (matte > .9)
    original_counts = affected.sum(axis=(1, 2))
    bad = np.flatnonzero(original_counts > 900)
    clean = np.flatnonzero(original_counts < 450)
    if len(bad) == 0 or len(bad) > 25:
        raise ValueError('Expect one brief, localized color flash, not a scene change.')
    corrected = guide.copy()
    repairs = []
    for frame in bad:
        insertion = int(np.searchsorted(clean, frame))
        lower = clean[max(0, insertion - 1)]
        upper = clean[min(len(clean) - 1, insertion)]
        stable = (matte[frame] > .9) & ~cv2.dilate(affected[frame].astype(np.uint8), np.ones((23, 23), np.uint8)).astype(bool)
        low, left_support = align(guide[frame], guide[lower], stable)
        high, right_support = align(guide[frame], guide[upper], stable) if lower != upper else (low, left_support)
        distance = (frame - lower)/(upper - lower) if lower != upper else 0.
        target = (1-distance)*low.astype(np.float32) + distance*high.astype(np.float32)
        expand = cv2.dilate(affected[frame].astype(np.uint8), np.ones((17, 17), np.uint8))
        weight = cv2.GaussianBlur(expand.astype(np.float32), (0, 0), 4.) * (matte[frame] > .9)
        corrected[frame] = np.rint(guide[frame] + weight[..., None]*(target - guide[frame])).astype(np.uint8)
        repairs.append({'frame': int(frame), 'anchors': [int(lower), int(upper)], 'aligned_features': [left_support, right_support]})
    guards = {name: int(np.count_nonzero(np.any(corrected != guide, axis=3) & (mask > 0)))
              for name, mask in fields.items() if name.startswith('guard_')}
    if any(guards.values()):
        raise ValueError('Gallery stabilization changed a protected pixel.')
    corrected_counts = np.stack([red_excess(frame) for frame in corrected])[bad] & (matte[bad] > .9)
    before, after = int(original_counts[bad].sum()), int(corrected_counts.sum())
    if after >= .25 * before:
        raise ValueError(f'Archive flash correction left too much red overexposure: {before} to {after}.')
    output.mkdir(parents=True, exist_ok=True)
    fields['guide'] = corrected
    destination = output/'controls.npz'
    np.savez_compressed(destination, **fields)
    note = identity | {'stage': 'verified original H3 gallery guide with same-source temporal flash repair',
                       'controls_sha256': digest(destination), 'parent_controls_sha256': digest(archive),
                       'flash_affected_pixels_before_after': [before, after], 'flash_guard_changes': guards,
                       'flash_repair_frames': repairs}
    write_json(output/'control.json', note)
    compare(output/'gallery-guide-repair.jpg', guide, corrected, [int(bad[0]), int(original_counts.argmax()), int(bad[-1])])
    print(json.dumps({'frame_ids': bad.tolist(), 'flash_pixels': [before, after], 'protected_pixels': guards}))


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    args.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    values = args.parse_args()
    repair(values.source, values.output)
