"""Select source paint with a hard vehicle boundary and explicit part exclusions."""

import json

import cv2
import numpy as np

import paint_parts as source


def load_mask_annotations(path, source_hash, frame_count):
    """Validate normalized source-only keyframe polygons before examining the donor."""
    data = json.loads(path.read_text())
    fields = {"source_sha256", "foreground", "include", "exclude", "annotated_only"}
    if not isinstance(data, dict) or set(data) - fields:
        raise ValueError("invalid source part annotation keys")
    if data.get("source_sha256") != source_hash:
        raise ValueError("part annotations must identify the exact source MP4")
    if "annotated_only" in data and type(data["annotated_only"]) is not bool:
        raise ValueError("annotated_only must be true or false")

    for operation in ("foreground", "include", "exclude"):
        polygons = data.get(operation, [])
        if not isinstance(polygons, list):
            raise ValueError(f"{operation} annotations must be a list of polygons")
        for part in polygons:
            start, end = part["start_frame"], part["end_frame"]
            if type(start) is not int or type(end) is not int or not 0 <= start <= end < frame_count:
                raise ValueError(f"invalid {operation} frame range")

            polygon = np.asarray(part["polygon"], dtype=np.float32)
            endpoint = np.asarray(part.get("polygon_end", polygon), dtype=np.float32)
            for vertices in (polygon, endpoint):
                if (vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3
                        or not np.isfinite(vertices).all() or (vertices < 0).any()
                        or (vertices > 1).any()):
                    raise ValueError(f"{operation} needs finite normalized [x, y] points")
            if endpoint.shape != polygon.shape:
                raise ValueError(f"{operation} keyframes must have corresponding vertices")
    if data.get("annotated_only") and not data.get("include"):
        raise ValueError("annotated_only requires explicit paint panels in include")
    return data


def quarantine_lamps(frame, support, red, vehicle_extent):
    """Protect lenses close to compact amber emitters or distinct clipped red lights."""
    hue, saturation, value = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    local = cv2.blur(value, (11, 11)).astype(np.int16)
    # Do not turn contiguous paint into a lamp just because sun makes it bright.
    spike = value.astype(np.int16) - local
    amber = support & (hue >= 17) & (hue <= 37) & (saturation >= 100) & (value >= 138)
    blue, green, r = (x.astype(np.int16) for x in cv2.split(frame))
    red_hot = (support & (r >= 242) & (green < 113) & (blue < 105)
               & (saturation >= 146) & (spike >= 68))
    seeds = np.zeros(frame.shape[:2], dtype=np.uint8)
    signals = amber | red_hot
    count, labels, stats, _ = cv2.connectedComponentsWithStats(signals.astype(np.uint8))
    max_area = max(8, round(vehicle_extent * .012))
    max_width = max(7, round(vehicle_extent ** .5 * .27))
    for label, (left, top, width, height, area) in enumerate(stats[1:], 1):
        if 3 <= area <= max_area and width <= max_width and height <= max_width:
            ys, xs = slice(top, top + height), slice(left, left + width)
            seeds[ys, xs] |= (labels[ys, xs] == label).astype(np.uint8)
    radius = min(7, max(2, round(vehicle_extent ** .5 * .03)))
    halo = cv2.dilate(seeds, source.kernel(radius)).astype(bool)
    return halo & (red | signals) & support


def part_masks(frame, support, include, exclude, annotated_only):
    weak, strong = source.red_support(frame)
    protected = exclude.copy()
    paint = weak & include & ~protected
    if not support.any() or annotated_only:
        return paint, protected

    locations = cv2.findNonZero(support.astype(np.uint8))
    _, y, width, height = cv2.boundingRect(locations)
    extent = width * height
    lamps = quarantine_lamps(frame, support, weak, extent)
    protected |= lamps & ~include
    candidates = weak & support & ~protected
    count, regions, stats, centers = cv2.connectedComponentsWithStats(candidates.astype(np.uint8))
    strong_counts = np.bincount(regions[strong & candidates], minlength=count)
    minimum = max(3, round(extent * .00025))
    for label, (left, top, part_width, part_height, area) in enumerate(stats[1:], 1):
        if area < minimum:
            continue
        ys, xs = slice(top, top + part_height), slice(left, left + part_width)
        part = regions[ys, xs] == label
        low_trim = (centers[label, 1] > y + height * .69 and area < max(10, extent * .008)
                    and part_width < part_height * 1.9 and area > part_width * part_height * .28)
        if low_trim:
            protected[ys, xs] |= part & ~include[ys, xs]
            continue
        if strong_counts[label] or area >= minimum * 5:
            paint[ys, xs] |= part
    return paint & ~protected, protected


def build_masks(model, frames, annotations):
    """Return source paint, the allowed vehicle outline, and protected part pixels."""
    if not frames:
        raise ValueError("at least one source frame is required")
    foreground = source.detect_vehicle(model, frames, source=True)
    shape = foreground.shape[1:]
    grid = np.meshgrid(np.arange(shape[1], dtype=np.float32), np.arange(shape[0], dtype=np.float32))
    detected = source.fill_detection_gaps(foreground, frames, grid)
    paint = np.zeros_like(foreground)
    protected = np.zeros_like(foreground)
    overridden = 0
    prior_gray = None
    for index, frame in enumerate(frames):
        fence = source.annotation_polygons(annotations.get("foreground", ()), index, shape)
        include = source.annotation_polygons(annotations.get("include", ()), index, shape)
        exclude = source.annotation_polygons(annotations.get("exclude", ()), index, shape)
        overridden += int(fence.any())
        support = fence if fence.any() else foreground[index].astype(bool)
        support |= include
        annotated_only = annotations.get("annotated_only", False)
        selected, preserve = part_masks(frame, support, include, exclude, annotated_only)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if index and selected.any() and paint[index - 1].any() and not annotated_only:
            prior = paint[index - 1] | (protected[index - 1] << 1)
            projected = source.warp_mask(prior, prior_gray, gray, grid)
            weak, _ = source.red_support(frame)
            boundary = cv2.dilate(selected.astype(np.uint8), source.kernel(1)).astype(bool)
            # Follow the last protected edge into a current lamp neighborhood.
            anchor = cv2.dilate(preserve.astype(np.uint8), source.kernel(3)).astype(bool)
            preserve |= ((projected & 2) != 0) & anchor & ~include
            selected |= ((projected & 1) != 0) & weak & boundary & support

        paint[index] = selected & support & ~preserve
        foreground[index] = support
        protected[index] = preserve
        prior_gray = gray

    selected_pixels = paint.sum(axis=(1, 2))
    return {
        "paint": paint,
        "foreground": foreground,
        "protected": protected,
        "direct_detections": detected,
        "metadata": {
            "detector_frame_coverage": detected / len(frames),
            "frames_with_foreground": int(foreground.any(axis=(1, 2)).sum()),
            "frames_with_paint": int(np.count_nonzero(selected_pixels)),
            "selected_pixel_median": float(np.median(selected_pixels)),
            "foreground_override_frames": overridden,
            "manual_part_masks": bool(annotations.get("include") or annotations.get("exclude")),
            "annotated_only": bool(annotations.get("annotated_only")),
        },
    }
