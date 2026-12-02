"""Render a deterministic cabin rig and aligned structural controls without model calls."""

import argparse
from collections import Counter
from functools import cache
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 384, 224
FRAME_COUNT, FPS = 48, 24
PALETTE = {
    "shoulder": "#77ebc0",
    "left": "#60b7ff",
    "right": "#ffba70",
    "head_tail": "#ffe17f",
    "head_tip": "#15e4e4",
}
JOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
BODY_EDGES = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)
HEAD = np.array((0.02, 0.22, 1.65))
LIGHT = np.array((-.31, -.56, .77))


def norm(vector):
    return vector / np.linalg.norm(vector)


class Camera:
    def __init__(self, frame):
        shift = math.sin((frame / (FRAME_COUNT - 1) - .5) * 1.23)
        self.origin = np.array((1.05 + .16 * shift, -3.08, 1.84))
        forward = norm(np.array((.04, .22, 1.09)) - self.origin)
        right = norm(np.cross(forward, (0, 0, 1)))
        up = np.cross(right, forward)
        self.basis = np.stack((right, -up, forward))

    def project(self, world):
        points = (np.asarray(world) - self.origin) @ self.basis.T
        view = points[..., :2] / points[..., 2, None]
        pixels = view * 321 + np.array((WIDTH / 2, HEIGHT / 2))
        return pixels, points[..., 2]


@cache
def sphere_mesh():
    vertices = []
    rings, sides = 9, 14
    for row in range(rings + 1):
        phi = math.pi * row / rings
        for col in range(sides):
            theta = 2 * math.pi * col / sides
            vertices.append((math.sin(phi) * math.cos(theta),
                             math.sin(phi) * math.sin(theta), math.cos(phi)))
    faces = []
    for row in range(rings):
        for col in range(sides):
            a = row * sides + col
            b = row * sides + (col + 1) % sides
            c, d = a + sides, b + sides
            faces.extend(((a, c, b), (b, c, d)))
    return np.asarray(vertices), np.asarray(faces)


def ellipsoid(center, extent, color, basis=None):
    v, triangles = sphere_mesh()
    v = v * np.array(extent)
    if basis is not None:
        v = v @ basis.T
    return v + np.array(center), triangles, np.asarray(color)


def limb(a, b, radius, color):
    direction = np.asarray(b) - np.asarray(a)
    axis = norm(direction)
    across = norm(np.cross(axis, (1, 0, 0) if abs(axis[0]) < .85 else (0, 1, 0)))
    basis = np.stack((across, np.cross(axis, across), axis), axis=1)
    return ellipsoid((np.asarray(a) + np.asarray(b)) / 2,
                     (radius, radius, np.linalg.norm(direction) / 2 + .034), color, basis)


def box(center, half_widths, color):
    v = np.array(((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                  (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)))
    q = ((0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 6, 5),
         (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7))
    triangles = [(a, b, c) for a, b, c, d in q] + [(a, c, d) for a, b, c, d in q]
    return v * np.asarray(half_widths) + np.asarray(center), np.asarray(triangles), np.asarray(color)


def wheel():
    objects = []
    c = np.array((.49, -.39, 1.12))
    rim = [c + (.225 * math.cos(a), .065 * math.sin(a), .225 * math.sin(a))
           for a in np.linspace(0, 2 * math.pi, 19)]
    for a, b in zip(rim[:-1], rim[1:]):
        objects.append(limb(a, b, .032, (47, 53, 58)))
    for a in (math.pi / 2, 7 * math.pi / 6, 11 * math.pi / 6):
        objects.append(limb(c, c + (.21 * math.cos(a), .055 * math.sin(a), .21 * math.sin(a)),
                            .036, (60, 66, 73)))
    objects.append(ellipsoid(c, (.11, .055, .092), (68, 78, 83)))
    return objects


def vehicle(occluder):
    parts = [
        box((0, .28, .26), (1.55, 1.21, .13), (50, 62, 74)),
        box((.02, .52, .6), (.38, .49, .115), (84, 72, 57)),
        box((-.03, .65, 1.02), (.35, .14, .45), (107, 90, 69)),
        box((-.02, .67, 1.57), (.165, .115, .15), (101, 84, 64)),
        box((-.7, .41, .7), (.85, .13, .19), (65, 76, 82)),
        box((.94, -.13, .83), (.42, .35, .16), (73, 87, 97)),
        box((.96, -.357, 1.01), (.24, .055, .084), (53, 81, 94)),
        box((.96, -.421, 1.016), (.188, .024, .062), (48, 153, 159)),
        box((-1.22, -.53, 1.13), (.072, .16, .66), (102, 119, 132)),
        box((1.36, -.58, 1.25), (.077, .14, .66), (103, 121, 133)),
        box((0, -.62, 1.89), (1.51, .15, .062), (95, 120, 137)),
    ]
    if occluder:
        parts.extend((
            box((0, -.84, .25), (1.52, .094, .51), (82, 102, 122)),
            box((0, -.89, .765), (1.53, .10, .032), (131, 154, 166)),
            box((-.74, -.948, .64), (.23, .024, .028), (184, 196, 182)),
        ))
    return parts + wheel() if occluder else parts


def actor(frame, pose_delta=0.0, flip_yaw=False):
    u = frame / (FRAME_COUNT - 1)
    reach = math.sin(math.pi * u) ** 2 + pose_delta
    yaw = -35 + 69 * math.sin(math.pi * u / 2) ** 2
    if flip_yaw:
        yaw = -yaw
    angle = math.radians(yaw)
    direction = np.array((math.sin(angle), -math.cos(angle), 0))
    side = np.array((math.cos(angle), math.sin(angle), 0))
    center = HEAD + (0, 0, .023 * math.sin(math.pi * u))
    nose = center + direction * .151 + (0, 0, -.015)
    eyes = center + direction * .127 + (0, 0, .028)
    points = np.asarray((
        nose, eyes + side * .056, eyes - side * .056,
        center + side * .138, center - side * .138,
        (-.228, .215, 1.375), (.26, .216, 1.375),
        (-.326, .045, 1.086), (.342, -.05, 1.08),
        (-.282, -.165, .925), (.43 + .112 * reach, -.19 - .19 * reach, .96 + .29 * reach),
        (-.137, .23, .763), (.167, .23, .763),
        (-.18, -.225, .59), (.204, -.263, .61),
        (-.19, -.248, .328), (.212, -.31, .337),
    ))
    jacket = (43, 111, 127)
    pants = (67, 80, 89)
    skin = (198, 151, 119)
    meshes = [
        ellipsoid((.018, .23, 1.128), (.291, .182, .341), jacket),
        ellipsoid(center + (0, 0, -.188), (.072, .077, .108), skin),
        ellipsoid(center, (.144, .144, .182), skin),
        ellipsoid(center + (0, 0, .116), (.146, .142, .073), (53, 47, 48)),
    ]
    for a, b in BODY_EDGES[1:5]:
        meshes.append(limb(points[a], points[b], .076 if a in (5, 6) else .058, jacket))
    for key in (9, 10):
        meshes.append(ellipsoid(points[key], (.062, .058, .048), skin))
    for a, b in BODY_EDGES[8:]:
        meshes.append(limb(points[a], points[b], .088, pants))
    face = [
        ellipsoid(nose, (.026, .034, .028), (183, 125, 100)),
        ellipsoid(points[1], (.02, .02, .019), (44, 61, 64)),
        ellipsoid(points[2], (.02, .02, .019), (44, 61, 64)),
        ellipsoid(center + direction * .126 + (0, 0, -.063), (.046, .017, .012), (119, 74, 65)),
    ]
    return points, center, center + direction * .31, yaw, meshes, face


def background():
    y = np.linspace(0, 1, HEIGHT)[:, None, None]
    top, bottom = np.array((42, 75, 96)), np.array((155, 173, 159))
    im = Image.fromarray(np.repeat((top * (1 - y) + bottom * y).astype(np.uint8), WIDTH, axis=1))
    d = ImageDraw.Draw(im)
    d.polygon([(0, 94), (60, 76), (124, 91), (203, 57), (278, 86), (384, 61), (384, 224), (0, 224)], fill=(72, 113, 117))
    d.polygon([(0, 126), (91, 99), (156, 113), (230, 91), (298, 109), (384, 87), (384, 224), (0, 224)], fill=(68, 102, 107))
    d.polygon([(0, 145), (187, 126), (384, 143), (384, 224), (0, 224)], fill=(214, 207, 164))
    return np.array(im)


def raster(camera, meshes, rgb=None, depth=None, white=False):
    if rgb is None:
        rgb = np.full((HEIGHT, WIDTH, 3), (29, 39, 47) if white else (0, 0, 0), dtype=np.uint8)
    if depth is None:
        depth = np.full((HEIGHT, WIDTH), np.inf)
    for vertices, faces, color in meshes:
        coords, zs = camera.project(vertices)
        for ids in faces:
            p0, p1, p2 = coords[ids]
            lo = np.maximum(np.ceil(coords[ids].min(axis=0)).astype(int), (0, 0))
            hi = np.minimum(np.floor(coords[ids].max(axis=0)).astype(int), (WIDTH - 1, HEIGHT - 1))
            if np.any(lo > hi):
                continue
            ab, ac = p1 - p0, p2 - p0
            denom = ab[0] * ac[1] - ab[1] * ac[0]
            if abs(denom) < 1e-8:
                continue
            y, x = np.ogrid[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
            b = ((x - p0[0]) * ac[1] - (y - p0[1]) * ac[0]) / denom
            c = (ab[0] * (y - p0[1]) - ab[1] * (x - p0[0])) / denom
            a = 1 - b - c
            frag_depth = 1 / (a / zs[ids[0]] + b / zs[ids[1]] + c / zs[ids[2]])
            ds = depth[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
            covered = (a >= 0) & (b >= 0) & (c >= 0) & (frag_depth < ds)
            if not covered.any():
                continue
            v0, v1, v2 = vertices[ids]
            normal = norm(np.cross(v1 - v0, v2 - v0))
            exposure = .58 + .42 * max(0, np.dot(normal, LIGHT))
            base = np.array((222, 230, 232)) if white else color
            rgb[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1][covered] = np.rint(exposure * base).astype(np.uint8)
            ds[covered] = frag_depth[covered]
    return rgb, depth


def visible(pixels, camera_z, depth):
    # A camera-space depth pass of cabin objects isolates external occlusion.
    integer = np.rint(pixels).astype(int)
    flags = []
    for (x, y), z in zip(integer, camera_z):
        flags.append(0 <= x < WIDTH and 0 <= y < HEIGHT and z <= depth[y, x] + .045)
    return flags


def draw_controls(base, points, flags, face_pixels, bone=True, head=True, face_visible=True):
    picture = Image.fromarray(base.copy()) if base is not None else Image.new("RGB", (WIDTH, HEIGHT))
    d = ImageDraw.Draw(picture)
    if bone:
        for a, b in BODY_EDGES:
            if flags[a] and flags[b]:
                key = "left" if a % 2 == 1 else "right"
                d.line([tuple(points[a]), tuple(points[b])], fill=PALETTE[key], width=3)
        for (x, y), flag in zip(points[5:], flags[5:]):
            if flag:
                d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=PALETTE["shoulder"])
    if head and face_visible:
        head_center, arrow_end = face_pixels
        direction = norm(arrow_end - head_center)
        normal = np.array((-direction[1], direction[0]))
        d.ellipse((head_center[0] - 13, head_center[1] - 13, head_center[0] + 13, head_center[1] + 13),
                  outline=PALETTE["head_tail"], width=2)
        d.line([tuple(head_center), tuple(arrow_end)], fill=PALETTE["head_tip"], width=4)
        d.polygon([tuple(arrow_end), tuple(arrow_end - 9 * direction + 4.5 * normal),
                   tuple(arrow_end - 9 * direction - 4.5 * normal)], fill=PALETTE["head_tip"])
        for xy, key in [(head_center, "head_tail"), (arrow_end, "head_tip")]:
            x, y = xy
            d.ellipse((x - 2, y - 2, x + 2, y + 2), fill=PALETTE[key])
    return picture


def frame_data(frame, cabin, pose_delta=0.0, flip_yaw=False, reference=False):
    camera = Camera(frame)
    points, center, bearing, yaw, meshes, face = actor(frame, pose_delta, flip_yaw)
    cabin_rgb, cabin_depth = raster(camera, cabin, white=True)
    projection, z = camera.project(points)
    face_points, face_z = camera.project(np.asarray((center, bearing)))
    head_visible = visible(face_points, face_z, cabin_depth)[0]
    flags = visible(projection, z, cabin_depth)
    white, white_depth = raster(camera, meshes, cabin_rgb, cabin_depth.copy(), white=True)
    output = {
        "white": Image.fromarray(white),
        "skeleton": draw_controls(None, projection, flags, face_points, head=False),
        "face": draw_controls(None, projection, flags, face_points, bone=False, face_visible=head_visible),
        "combined": draw_controls(white, projection, flags, face_points, face_visible=head_visible),
    }
    if reference:
        rgb, _ = raster(camera, [*cabin, *meshes, *face], background())
        output["reference"] = Image.fromarray(rgb)
        depth = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        finite = np.isfinite(white_depth)
        depth[finite] = np.rint(25 + 220 * (1 - np.clip((white_depth[finite] - 2.) / 2.6, 0, 1))).astype(np.uint8)
        output["depth"] = Image.fromarray(depth).convert("RGB")
    return output, projection, flags, face_points, yaw


def openpose_inputs(source, path, selected):
    # Import the real Gitee renderer, whose square RGB format matches its preprocessing.
    spec = importlib.util.spec_from_file_location("upstream_coco_pose", source)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    for frame, data in selected.items():
        _, projection, flags, _, _ = data
        square_padding = (WIDTH - HEIGHT) / 2
        coco = [(round(x, 5), round(y + square_padding, 5), int(flag))
                for (x, y), flag in zip(projection, flags)]
        points = upstream.coco_to_openpose([value for row in coco for value in row])
        upstream.render_pose(points, WIDTH).save(path / f"openpose-f{frame:02d}.png")
        (path / f"openpose-f{frame:02d}.json").write_text(json.dumps(points, indent=2) + "\n")


def jpeg_font(size):
    names = (
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    )
    for name in names:
        if Path(name).exists():
            return ImageFont.truetype(name, size, index=1 if "STHeiti" in name else 2)
    return ImageFont.load_default(size=size)


def contact_sheet(path, selected):
    panels = (("reference", "座舱参考 / 自建"), ("white", "白模 / 三维几何"),
              ("skeleton", "骨架 / 可见关节"), ("face", "脸向 / 投影方向"), ("combined", "同帧组合"))
    w, h = 289, 168
    col_step = w + 10
    left = 20
    sheet = Image.new("RGB", (left * 2 + w * len(panels) + 10 * (len(panels) - 1), 669), "#eef3f2")
    d = ImageDraw.Draw(sheet)
    d.text((left, 18), "座舱结构条件实测｜同一相机、同一帧", font=jpeg_font(34), fill="#10363c")
    d.text((left, 60), "0–47 帧 · 自建三维夹具 · 骨架隐藏被车门或方向盘遮住的关节，脸向独立编码", font=jpeg_font(21), fill="#3a5a60")
    for i, (_, label) in enumerate(panels):
        d.text((left + i * col_step, 94), label, font=jpeg_font(23), fill="#176e67")
    for j, (frame, data) in enumerate(selected.items()):
        series, _, flags, _, yaw = data
        top = 122 + j * 177
        for i, (key, _) in enumerate(panels):
            tile = series[key].resize((w, h), Image.Resampling.LANCZOS)
            x = left + i * col_step
            sheet.paste(tile, (x, top))
            if not i:
                d.rounded_rectangle((x + 5, top + h - 28, x + 245, top + h - 4), 3, fill="#17363b")
                d.text((x + 11, top + h - 27), f"F{frame:02d}   偏航 {yaw:+.0f}°   可见关节 {sum(flags[5:])}/12",
                       font=jpeg_font(15), fill="#f1fbfa")
    sheet.save(path / "same-frame-controls.jpg", quality=92, subsampling=0)


def changed_pixels(a, b):
    return int(np.any(np.asarray(a) != np.asarray(b), axis=2).sum())


def wrist_marker_error(data):
    controls, joints, flags, _, _ = data
    if not flags[10]:
        return None
    pixels = np.asarray(controls["skeleton"])
    expected = joints[10]
    x, y = np.rint(expected).astype(int)
    left, top = max(0, x - 5), max(0, y - 5)
    window = pixels[top:y + 6, left:x + 6]
    green = tuple(bytes.fromhex(PALETTE["shoulder"][1:]))
    points = np.argwhere(np.all(window == green, axis=2))
    assert len(points), f"Visible wrist marker is missing near {expected}"
    measured = points[:, ::-1].mean(axis=0) + (left, top)
    return float(np.linalg.norm(measured - expected))


def difference_sheet(path, baseline, moved_arm, moved_face, doors_off):
    arm_frame = max(range(FRAME_COUNT), key=lambda n: changed_pixels(baseline[n][0]["skeleton"], moved_arm[n][0]["skeleton"]))
    face_frame = max(range(FRAME_COUNT), key=lambda n: changed_pixels(baseline[n][0]["face"], moved_face[n][0]["face"]))
    door_frame = 9
    panels = (
        ("手腕", arm_frame, "skeleton", moved_arm, (125, 65, 255, 201)),
        ("脸朝向", face_frame, "face", moved_face, (143, 30, 241, 100)),
        ("移开遮挡物", door_frame, "combined", doors_off, None),
    )
    w, h = 336, 196
    sheet = Image.new("RGB", (1084, 565), "#edf3f2")
    d = ImageDraw.Draw(sheet)
    d.text((20, 16), "消融对照｜逐次只调整一个条件", font=jpeg_font(35), fill="#10363c")
    d.text((20, 58), "固定同一帧和相机，分别检查关节、方向编码和遮挡是否独立变化", font=jpeg_font(23), fill="#3a5a60")
    for i, (scenario, frame, lane, changed, crop) in enumerate(panels):
        x = 20 + i * 354
        d.text((x, 94), f"{scenario} / F{frame:02d}", font=jpeg_font(26), fill="#176e67")
        for row, img in enumerate((baseline[frame][0][lane], changed[frame][0][lane])):
            top = 129 + row * 210
            if crop:
                tile = Image.new("RGB", (w, h))
                magnified = ImageOps.contain(img.crop(crop), (w, h), Image.Resampling.LANCZOS)
                tile.paste(magnified, ((w - magnified.width) // 2, (h - magnified.height) // 2))
            else:
                tile = img.resize((w, h), Image.Resampling.LANCZOS)
            sheet.paste(tile, (x, top))
            d.rounded_rectangle((x + 6, top + 6, x + 64, top + 33), 2, fill="#16333a")
            d.text((x + 11, top + 8), ("基准", "改动")[row], font=jpeg_font(19), fill="#f1fbfa")
    sheet.save(path / "single-factor-controls.jpg", quality=92, subsampling=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "evidence")
    parser.add_argument("--controlnet", type=Path, default=ROOT.parents[2] / "h3-research-references/h3-image-controlnet")
    parser.add_argument("--fixtures-only", action="store_true")
    parser.add_argument("--sequence-dir", type=Path,
                        help="Optionally save all 48 aligned control frames for integration")
    args = parser.parse_args()
    path = args.out
    path.mkdir(exist_ok=True, parents=True)
    cabin = vehicle(True)
    markers = (0, 23, 47)
    selected = {i: frame_data(i, cabin, reference=True) for i in markers}
    openpose_inputs(args.controlnet / "experiments/h3-image-controlnet/prepare_coco_pose.py", path, selected)
    contact_sheet(path, selected)
    if args.fixtures_only:
        return

    all_frames = [selected.get(frame) or frame_data(frame, cabin) for frame in range(FRAME_COUNT)]
    open_frames = [frame_data(frame, vehicle(False)) for frame in range(FRAME_COUNT)]
    pose_altered = [frame_data(frame, cabin, pose_delta=.42) for frame in range(FRAME_COUNT)]
    face_altered = [frame_data(frame, cabin, flip_yaw=True) for frame in range(FRAME_COUNT)]
    measurement_keys = ("white", "skeleton", "face", "combined")
    if args.sequence_dir:
        for lane in measurement_keys:
            folder = args.sequence_dir / lane
            folder.mkdir(exist_ok=True, parents=True)
            for index, (images, *_) in enumerate(all_frames):
                images[lane].save(folder / f"frame-{index:03d}.png")
    ablation = {}
    for name, comparables in (("arm_only", pose_altered), ("yaw_only", face_altered), ("door_and_wheel_removed", open_frames)):
        ablation[name] = {}
        for lane in measurement_keys:
            diffs = [changed_pixels(a[0][lane], b[0][lane]) for a, b in zip(all_frames, comparables)]
            ablation[name][lane] = {
                "changed_frames": sum(count > 0 for count in diffs),
                "median_nonidentical_pixels_over_all_frames": float(np.median(diffs)),
            }

    track = []
    for frame, (data, opened) in enumerate(zip(all_frames, open_frames)):
        _, joints, flags, face_points, yaw = data
        track.append({
            "frame": frame,
            "time_s": frame / FPS,
            "openpose_coco17_xy": joints.round(4).tolist(),
            "externally_visible_in_cabin": list(map(bool, flags)),
            "visible_with_door_and_wheel_removed": list(map(bool, opened[2])),
            "facing_arrow_xy": face_points.round(4).tolist(),
            "yaw_deg": round(yaw, 5),
        })

    # Synthetic clock-offset injection. Pose error is compared against separately exported joint tracks.
    delay = 4
    right_wrist = np.array([frame["openpose_coco17_xy"][10] for frame in track])
    yaw = np.array([frame["yaw_deg"] for frame in track])
    place = np.linalg.norm(right_wrist[delay:] - right_wrist[:-delay], axis=1)
    angle = np.abs(yaw[delay:] - yaw[:-delay])
    marker = [value for frame in all_frames if (value := wrist_marker_error(frame)) is not None]
    hidden_counts = Counter(JOINTS[j] for frame in track for j in range(5, 17)
                            if not frame["externally_visible_in_cabin"][j])
    gate = {
        "skeleton_only_facing_invariant": ablation["yaw_only"]["skeleton"]["changed_frames"] == 0,
        "white_only_yaw_invariant_for_this_featureless_head": ablation["yaw_only"]["white"]["changed_frames"] == 0,
        "facing_only_pose_invariant": ablation["arm_only"]["face"]["changed_frames"] == 0,
        "at_least_one_occlusion_restored": any(
            not a and b for frame in track for a, b in
            zip(frame["externally_visible_in_cabin"][5:], frame["visible_with_door_and_wheel_removed"][5:])
        ),
        "combined_reacts_to_each_control": all(vals["combined"]["changed_frames"] == FRAME_COUNT
                                               for vals in ablation.values()),
        "visible_wrist_markers_within_1_5_pixels": max(marker) <= 1.5,
    }
    assert all(gate.values()), gate
    difference_sheet(path, all_frames, pose_altered, face_altered, open_frames)

    for lane in ("white", "skeleton", "face", "combined", "depth"):
        selected[23][0][lane].save(path / f"{lane}-f23.png")
    (path / "controls-track.json").write_text(json.dumps({"coco17_order": JOINTS, "frames": track}, indent=None) + "\n")
    result = {
        "evidence": "Local deterministic 3D geometry and structural condition rasterization",
        "h3_generation_calls": 0,
        "frames": FRAME_COUNT,
        "fps": FPS,
        "dimensions_px": [WIDTH, HEIGHT],
        "body_joint_observations": FRAME_COUNT * 12,
        "masked_by_cabin_occlusion_count": sum(hidden_counts.values()),
        "masked_by_cabin_counts_by_joint": dict(hidden_counts),
        "reappear_when_door_and_wheel_removed": sum(not a and b for frame in track for a, b in
            zip(frame["externally_visible_in_cabin"][5:], frame["visible_with_door_and_wheel_removed"][5:])),
        "modalities_ablation": ablation,
        "aligned_wrist_marker": {
            "visible_frames": len(marker),
            "median_error_px": round(float(np.median(marker)), 3),
            "max_error_px": round(max(marker), 3),
        },
        "injected_time_offset": {
            "frames": delay, "paired_frames": len(place),
            "right_wrist_drift_px_median": round(float(np.median(place)), 3),
            "right_wrist_drift_px_p95": round(float(np.quantile(place, .95)), 3),
            "yaw_deg_delta_median": round(float(np.median(angle)), 3),
            "yaw_deg_delta_p95": round(float(np.quantile(angle, .95)), 3),
        },
        "checks": gate,
        "upstream_pose_renderer_sha256": hashlib.sha256(
            (args.controlnet / "experiments/h3-image-controlnet/prepare_coco_pose.py").read_bytes()
        ).hexdigest(),
    }
    (path / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
