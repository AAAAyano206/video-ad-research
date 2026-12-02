"""Score door-write candidates on the fixed source and the incoming B finish."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'paint-retake'))
import quality as qa
from retake import flow_maps

PARTS = ROOT / '.runtime/fresh100/paint-retake/parts-masks.npz'
SHAPE = (144, 256, 384)
FOCUS = 134
NEARBY = range(130, 139)


def _boxes(coords):
    mask = np.zeros(SHAPE, dtype=bool)
    for index, (x0, y0, x1, y1) in enumerate(coords):
        mask[index, y0:y1, x0:x1] = True
    return mask


def _rgb(picture, label):
    if picture.shape != (*SHAPE, 3) or picture.dtype != np.uint8:
        raise ValueError(f'{label} must be a 144 × 256 × 384 uint8 RGB picture sequence')
    return picture


def _neighbor_slices():
    return (((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
            ((slice(None), slice(None, -1)), (slice(None), slice(1, None))))


def _dark_pairs(shadow):
    return [(first, second, shadow[first] & shadow[second])
            for first, second in _neighbor_slices()]


def _gradient(luma, pairs):
    return np.concatenate([(luma[second] - luma[first])[mask]
                           for first, second, mask in pairs])


def _spatial(luma, region, pairs, source_gradient):
    y = luma[region]
    p10, p50, p90 = np.percentile(y, (10, 50, 90))
    gradient = _gradient(luma, pairs)
    norm = np.linalg.norm(source_gradient) * np.linalg.norm(gradient)
    return {
        'pixels': int(y.size),
        'dark_span_rgb': round(float(p50 - p10), 6),
        'panel_span_rgb': round(float(p90 - p10), 6),
        'median_luma_rgb': round(float(p50), 6),
        'shadow_gradient_p90_rgb': qa.q(np.abs(gradient), 90) if gradient.size else None,
        'shadow_edge_alignment': round(float(source_gradient @ gradient / norm), 6) if norm > 1e-6 else None,
        'near_black_pct': round(float(100 * np.mean(y < 5.0)), 6),
    }


def _protection(before, after, region):
    delta = np.abs(after[region].astype(np.int16) - before[region])
    if not delta.size:
        raise ValueError('The protected region must have at least one pixel')
    return {
        'pixels': int(np.count_nonzero(region)),
        'changed_pixels': int(np.count_nonzero(np.any(delta, axis=-1))),
        'mean_abs_rgb': round(float(delta.mean()), 6),
        'max_abs_rgb': int(delta.max()),
    }


class DoorScoring:
    def __init__(self, master_rgb, baseline_rgb, door_matte, flows=None):
        master = _rgb(master_rgb, 'Master')
        self.before = _rgb(baseline_rgb, 'Before')
        if (door_matte.shape != SHAPE or not np.isfinite(door_matte).all()
                or not 0 <= door_matte.min() <= door_matte.max() <= 1):
            raise ValueError('Door matte must be a finite 144 × 256 × 384 array in [0, 1]')

        self.protocol = qa.read(qa.PROTOCOL)
        self.boxes = qa.frame_boxes(self.protocol)
        direction = np.asarray(self.protocol['baseline_cases']['red']['target_rgb'], np.float32)
        direction -= direction.mean()
        self.direction = direction / np.linalg.norm(direction)
        self.silver_door = qa.track(master, self.boxes['door'])
        self.flows = flow_maps(master) if flows is None else flows

        with np.load(PARTS, allow_pickle=False) as parts:
            self.shoulder = parts['shoulder'] > 110
            inner_door = parts['door'] > 110
        self.hood = _boxes(self.boxes['hood'])
        self.outside = door_matte == 0
        door = inner_door & (door_matte >= .12) & ~self.shoulder & ~self.hood
        self.regions = door
        self.valid_frames = np.flatnonzero(np.count_nonzero(door, axis=(1, 2)) >= 12)
        if len(self.valid_frames) < 120 or FOCUS not in self.valid_frames:
            raise ValueError('Too few tracked door pixels for reliable whole-shot and 5.58-second measurements')

        # The car faces to the right throughout this frozen shot. Pick the rear
        # section using geometry alone and freeze each nearby frame's location.
        self.rear = np.zeros(SHAPE, dtype=bool)
        columns = np.arange(SHAPE[2])[None, :]
        for i in NEARBY:
            _, x = np.where(door[i])
            if x.size:
                self.rear[i] = door[i] & (columns <= np.quantile(x, .60))

        source_y, before_y = master @ qa.LUMA, self.before @ qa.LUMA
        self.shadow_pairs = {i:self._shadow(before_y[i], source_y[i], door[i])
                             for i in self.valid_frames}
        self.rear_shadow = self._shadow(before_y[FOCUS], source_y[FOCUS], self.rear[FOCUS])

    @staticmethod
    def _shadow(before, source, region):
        # Freeze the darker half by its original position. A new bright strip
        # therefore cannot masquerade as recovery of texture in the shadows.
        shadow = region & (before <= np.median(before[region]))
        pairs = _dark_pairs(shadow)
        return pairs, _gradient(source, pairs)

    def _aligned_jumps(self, luma):
        per_frame = {}
        for i in NEARBY:
            region = self.rear[i].copy()
            transported = []
            for j in (i - 1, i + 1):
                x, y, good = self.flows[i, j]
                remap = lambda data: cv2.remap(data, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                region &= good & (remap(self.regions[j].astype(np.float32)) > .75)
                transported.append(remap(luma[j]))
            if np.count_nonzero(region) >= 12:
                residual = np.abs(2 * luma[i] - transported[0] - transported[1])[region]
                per_frame[i] = {'p95_rgb': qa.q(residual, 95), 'tracked_pixels': int(residual.size)}
        if FOCUS not in per_frame or len(per_frame) < 5:
            raise ValueError('Insufficient two-sided flow overlap around frame 134')
        return per_frame

    def measure(self, rgb):
        picture = _rgb(rgb, 'Candidate')
        luma = picture @ qa.LUMA
        tracked = [_spatial(luma[i], self.regions[i], *self.shadow_pairs[i]) for i in self.valid_frames]
        focus = _spatial(luma[FOCUS], self.rear[FOCUS], *self.rear_shadow)
        candidate_door = qa.track(picture, self.boxes['door'])
        full = qa.paint_metrics(self.silver_door, candidate_door, self.direction, self.protocol['thresholds'])
        trend = full['flash']['gain_per_frame_rgb']
        jumps = self._aligned_jumps(luma)
        result = {'measured_frames': len(tracked), 'focus_134': focus,
                  'direction_jump_p95_rgb': full['flash']['p95_rgb'],
                  'direction_jump_134_rgb': round(abs(trend[135] - 2 * trend[134] + trend[133]), 6),
                  'flow_focus_134_rgb': jumps[FOCUS]['p95_rgb'],
                  'flow_focus_window_median_rgb': qa.q([value['p95_rgb'] for value in jumps.values()]),
                  'flow_near_134': {str(i): value for i, value in jumps.items()}}
        for key in ('dark_span_rgb', 'panel_span_rgb', 'shadow_gradient_p90_rgb',
                    'shadow_edge_alignment', 'near_black_pct'):
            valid = [row[key] for row in tracked if row[key] is not None]
            result[key.removesuffix('_rgb') + '_median' + ('_rgb' if key.endswith('_rgb') else '')] = (
                qa.q(valid) if valid else None
            )
        return {'door': result, 'protection': {
            'hood': _protection(self.before, picture, self.hood),
            'shoulder': _protection(self.before, picture, self.shoulder),
            'outside_door': _protection(self.before, picture, self.outside),
        }}


def choose(by_gain, *, scoped=None):
    """Pick by measured appearance, using pre-encoding pixels for hard scope checks."""
    baseline = by_gain[1.0]['door']
    scope_results = by_gain if scoped is None else scoped
    evidence = []
    for gain, measured in by_gain.items():
        if gain == 1.0:
            continue
        door = measured['door']
        focus = door['focus_134']
        before_focus = baseline['focus_134']
        shadow_delta = door['dark_span_median_rgb'] - baseline['dark_span_median_rgb']
        focus_delta = focus['dark_span_rgb'] - before_focus['dark_span_rgb']
        direction_saving = baseline['direction_jump_p95_rgb'] - door['direction_jump_p95_rgb']
        local_saving = baseline['flow_focus_134_rgb'] - door['flow_focus_134_rgb']
        window_saving = baseline['flow_focus_window_median_rgb'] - door['flow_focus_window_median_rgb']
        original_edge, edge = before_focus['shadow_edge_alignment'], focus['shadow_edge_alignment']
        edge_delta = edge - original_edge if edge is not None and original_edge is not None else None
        gates = {
            'pre_encoding_scope_locked': all(value['changed_pixels'] == 0
                                             for value in scope_results[gain]['protection'].values()),
            'whole_shot_dark_span_retained': shadow_delta >= 0,
            'focus_dark_span_improved': focus_delta > 0,
            'no_new_black_clipping_at_focus': focus['near_black_pct'] <= before_focus['near_black_pct'],
            'focus_edges_align_with_master': edge_delta is not None and edge_delta >= -.03,
            'whole_shot_red_jump_reduced': direction_saving > 0,
            'focus_luma_jump_not_worse': local_saving >= 0,
            'nearby_luma_jumps_reduced': window_saving > 0,
        }
        evidence.append({'gain': float(gain), 'strict_pass': all(gates.values()), 'gates': gates,
                         'delta_dark_span_rgb': round(shadow_delta, 6), 'delta_focus_dark_span_rgb': round(focus_delta, 6),
                         'reduction_direction_p95_rgb': round(direction_saving, 6),
                         'reduction_flow_134_rgb': round(local_saving, 6),
                         'reduction_flow_window_rgb': round(window_saving, 6),
                         'delta_focus_shadow_edge_alignment': edge_delta})
    if not evidence:
        raise ValueError('At least one non-unit gain is required')

    # Fallback is a diagnostic movie, and remains explicitly unapproved. First
    # preserve pixels, then prefer gains meeting the most frozen quality gates.
    # Ties prefer the smaller change before considering numeric proxies.
    evidence.sort(key=lambda row: (
        row['gates']['pre_encoding_scope_locked'], row['strict_pass'], sum(row['gates'].values()),
        -abs(row['gain'] - 1.0), row['delta_focus_dark_span_rgb'], row['reduction_direction_p95_rgb'],
    ), reverse=True)
    picked = evidence[0]
    if not picked['gates']['pre_encoding_scope_locked']:
        raise ValueError('Every candidate altered protected pixels before video encoding')
    return {'selected_gain': picked['gain'], 'strict_pass': picked['strict_pass'],
            'fallback_diagnostic_only': not picked['strict_pass'], 'ranking': evidence}
