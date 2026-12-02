"""Evaluate color and reflection edits on one aligned, locked-door shot."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'paint-b-door'))
from metrics import FOCUS, DoorScoring, qa


DEFINITIONS = {
    'red_excess': 'Median of R minus the mean of G and B in the same dark/midtone pigment region, in 8-bit RGB levels.',
    'pigment_region': 'Frozen edit-support upper half intersecting baseline door luma percentiles 10–75 and excluding reflection core.',
    'reflection_region': 'Frozen strongest 45% of positive silver ridge weights and original-door flanks roughly 2–5 pixels outside them.',
    'band_contrast': 'Median luma in the frozen ridge core minus median luma in its nearby flanks, in 8-bit luma levels.',
    'source_ridge_offset': 'Distance between the pixel centroid of the frozen silver ridge and the positive local luma ridges of the candidate measured in the same neighborhood, in pixels.',
    'reflection_motion': '95th percentile of the absolute local luma second difference within the ridge core after warping both adjacent frames along the silver master motion.',
    'whole_clip_summary': 'Median of available frame readings. The readings describe individual image properties.',
}


def _values(frames, key):
    return [record[key] for record in frames.values() if record[key] is not None]


def _median(frames, key):
    values = _values(frames, key)
    return qa.q(values) if values else None


def _strong(field, region, quantile):
    admitted = region & (field > 0)
    if not np.any(admitted):
        return admitted
    return admitted & (field >= np.quantile(field[admitted], quantile))


def _center(weight, region, coords):
    weight = weight[region]
    total = weight.sum()
    return coords[:, region] @ weight / total if total > 1e-7 else None


class DoorDirectionScoring:
    """Freeze all measurement regions before evaluating any edited output."""

    def __init__(self, master_rgb, baseline_rgb, door_matte, fields, flows=None):
        self.original = DoorScoring(master_rgb, baseline_rgb, door_matte, flows)
        self.pigment_field = self._field(fields, 'pigment_scope', door_matte)
        self.band_field = self._field(fields, 'reflection_band', door_matte)
        self.coords = np.indices(door_matte.shape[1:], dtype=np.float32)
        self.pigment = np.zeros(door_matte.shape, dtype=bool)
        self.core = np.zeros_like(self.pigment)
        self.flank = np.zeros_like(self.pigment)
        self.centers = {}
        baseline_luma = baseline_rgb @ qa.LUMA
        inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        for i in self.original.valid_frames:
            region = self.original.regions[i]
            core = _strong(self.band_field[i], region, .55)
            core8 = core.astype(np.uint8)
            flank = region & (cv2.dilate(core8, outer) > 0) & (cv2.dilate(core8, inner) == 0)
            if np.count_nonzero(core) >= 8 and np.count_nonzero(flank) >= 8:
                self.core[i], self.flank[i] = core, flank
                self.centers[i] = _center(self.band_field[i], core, self.coords)
            y = baseline_luma[i]
            low, high = np.quantile(y[region], (.10, .75))
            field_region = region & (y >= low) & (y <= high) & ~core
            support = _strong(self.pigment_field[i], field_region, .50)
            if np.count_nonzero(support) >= 8:
                self.pigment[i] = support
        self.band_context = self.core | self.flank

    @staticmethod
    def _field(fields, name, door_matte):
        field = np.asarray(fields[name], dtype=np.float32)
        if (field.shape != door_matte.shape or not np.isfinite(field).all()
                or field.min() < 0 or field.max() > 1):
            raise ValueError(f'{name} must be finite and fit the 144-frame door matte')
        if np.any(field[door_matte == 0] > 1e-5):
            raise ValueError(f'{name} crosses the frozen door boundary')
        return field

    def _motion(self, y, index):
        if not 0 < index < len(y) - 1:
            return None
        region = self.core[index].copy()
        warped = []
        for other in (index - 1, index + 1):
            warp_x, warp_y, good = self.original.flows[index, other]
            support = cv2.remap(self.band_context[other].astype(np.uint8), warp_x, warp_y, cv2.INTER_NEAREST)
            region &= good & (support > 0)
            warped.append(cv2.remap(y[other], warp_x, warp_y, cv2.INTER_LINEAR))
        if np.count_nonzero(region) < 8:
            return None
        residual = np.abs(2 * y[index] - warped[0] - warped[1])
        return qa.q(residual[region], 95)

    def measure(self, candidate_rgb):
        result = self.original.measure(candidate_rgb)
        luma = candidate_rgb @ qa.LUMA
        pigment = {}
        bands = {}
        for i in self.original.valid_frames:
            region = self.pigment[i]
            if region.any():
                red, green, blue = candidate_rgb[i, region].astype(np.float32).T
                pigment[int(i)] = {
                    'pixels': int(region.sum()),
                    'red_excess': qa.q(red - (green + blue) * .5),
                    'luma': qa.q(luma[i, region]),
                }
            if i not in self.centers:
                continue
            core, flank, neighborhood = self.core[i], self.flank[i], self.band_context[i]
            weights = neighborhood.astype(np.float32)
            y = luma[i]
            count = cv2.GaussianBlur(weights, (0, 0), 2.2)
            total = cv2.GaussianBlur(y * weights, (0, 0), 2.2)
            local = np.divide(total, count, out=y.copy(), where=count > .03)
            ridge = _center(np.maximum(y - local, 0), neighborhood, self.coords)
            bands[int(i)] = {
                'core_pixels': int(core.sum()),
                'flank_pixels': int(flank.sum()),
                'contrast': round(qa.q(y[core]) - qa.q(y[flank]), 6),
                'offset': None if ridge is None else round(float(np.linalg.norm(ridge - self.centers[i])), 6),
                'motion': self._motion(luma, i),
            }
        color_focus = pigment.get(FOCUS, {})
        band_focus = bands.get(FOCUS, {})
        result['direction'] = {
            'pigment': {
                'frames': len(pigment),
                'red_excess_median_rgb': _median(pigment, 'red_excess'),
                'luma_median_rgb': _median(pigment, 'luma'),
                'focus_134_pixels': color_focus.get('pixels', 0),
                'focus_134_red_excess_rgb': color_focus.get('red_excess'),
                'focus_134_luma_rgb': color_focus.get('luma'),
            },
            'reflection': {
                'frames': len(bands),
                'motion_frames': len(_values(bands, 'motion')),
                'band_contrast_median_rgb': _median(bands, 'contrast'),
                'source_ridge_offset_median_px': _median(bands, 'offset'),
                'motion_residual_median_rgb': _median(bands, 'motion'),
                'focus_134_core_pixels': band_focus.get('core_pixels', 0),
                'focus_134_flank_pixels': band_focus.get('flank_pixels', 0),
                'focus_134_band_contrast_rgb': band_focus.get('contrast'),
                'focus_134_source_ridge_offset_px': band_focus.get('offset'),
                'focus_134_motion_residual_rgb': band_focus.get('motion'),
            },
        }
        return result


def delta_scores(before, after):
    """Return signed color and stripe changes using the same measurement fields."""
    directions = {}
    for group, base in before['direction'].items():
        tested = after['direction'][group]
        directions[group] = {
            key: round(tested[key] - value, 6)
            for key, value in base.items()
            if key.endswith(('_rgb', '_px')) and value is not None and tested[key] is not None
        }
    return directions
