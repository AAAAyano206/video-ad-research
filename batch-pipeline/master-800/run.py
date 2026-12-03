"""Produce 800 actual ad files, then check every decoded frame and the full audio."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
MEDIA = HERE.parents[1] / ".research-archive/automotive-ad-prompt-demo/media"
MASTER = MEDIA / "red-red.mp4"
ORCHARD = MEDIA / "body-original.mp4"
THEMES = ["沿途好风景", "周末向外走", "换个节奏出发", "今天去兜风"]
CITIES = ["上海", "杭州", "成都", "武汉", "广州"]
ACTIONS = ["预约试驾", "看看内饰", "了解车型", "探索配置", "查看外观"]
SHAPES = {"wide": (768, 432), "vertical": (432, 768)}
FF = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-y"]


def run(args):
    return subprocess.run(args, check=True, capture_output=True).stdout


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def font_default():
    for name in ["/System/Library/Fonts/STHeiti Medium.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
        if Path(name).is_file():
            return name
    return None


@dataclass(frozen=True)
class Segment:
    key: str
    shape: str
    source: Path
    start: int
    seconds: int
    label: str
    copy: str


def plan():
    segments = {}
    jobs = []
    for shape, seconds, scene, theme, city, action in product(
        SHAPES, [18, 15], ["slope", "orchard"], range(4), range(5), range(5)
    ):
        key = f"{shape}-{seconds}-{scene}-t{theme+1}-c{city+1}-a{action+1}"
        opening = Segment(f"{shape}-open-{scene}-t{theme}", shape,
                          MASTER if scene == "slope" else ORCHARD, 0, 6, "出行灵感", THEMES[theme])
        middle = Segment(f"{shape}-mid-{seconds}-c{city}", shape, MASTER, 6,
                         seconds - 12, "城市出行", f"{CITIES[city]}站")
        end = Segment(f"{shape}-end-a{action}", shape, MASTER, 12, 6, "下一步", ACTIONS[action])
        parts = [opening, middle, end]
        for seg in parts:
            segments[seg.key] = seg
        jobs.append(dict(id=key, shape=shape, seconds=seconds, opening=scene, theme=THEMES[theme],
                         city=CITIES[city], action=ACTIONS[action], segments=[s.key for s in parts]))
    return segments, jobs


def plate(seg, path, font_path):
    w, h = SHAPES[seg.shape]
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    p = ImageDraw.Draw(layer)
    def put(xy, text, size, color):
        p.text(xy, text, fill=color, font=ImageFont.truetype(font_path, size))
    if seg.shape == "wide":
        p.rounded_rectangle((26, 20, 244, 99), 9, fill=(10, 25, 29, 215))
        p.rectangle((39, 36, 43, 81), fill=(146, 221, 198, 255))
        put((54, 29), seg.label, 15, (169, 224, 204))
        put((52, 54), seg.copy, 26, "white")
    else:
        put((32, 109), seg.label, 22, (160, 223, 202))
        put((30, 156), seg.copy, 39, "white")
        p.line((32, 522, w - 32, 522), fill=(100, 155, 140), width=2)
    layer.save(path)


def encode_segment(seg, cache, font_path):
    image = cache / (seg.key + ".png")
    plate(seg, image, font_path)
    w, h = SHAPES[seg.shape]
    # Preserve the full camera view for both the 16:9 master and 3:2 alternate shot.
    # Vertical layout reserves room above the picture for its text.
    area_height = h if seg.shape == "wide" else 288
    fit = (f"scale={w}:{area_height}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
           f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x14282b,setsar=1")
    run(FF + ["-threads", "2", "-ss", str(seg.start), "-i", seg.source, "-i", image,
              "-filter_complex_threads", "1", "-filter_complex", f"[0:v]{fit}[bg];[bg][1:v]overlay=0:0[v]",
              "-map", "[v]", "-an", "-t", str(seg.seconds), "-c:v", "libx264", "-threads", "2",
              "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20", "-bf", "0",
              "-g", "144", "-sc_threshold", "0", "-video_track_timescale", "12288", cache/(seg.key+".mp4")])


def audio_ref(seconds, cache):
    ref = cache / f"bed-{seconds}.m4a"
    args = ["-c:a", "copy"] if seconds == 18 else [
        "-af", "atrim=end_sample=720000,afade=t=out:st=14.75:d=0.25", "-c:a", "aac", "-b:a", "160k"]
    run(FF + ["-i", MASTER, "-vn", "-map", "0:a:0"] + args + [ref])
    return ref


def mux(job, cache, outdir):
    output = outdir / (job["id"] + ".mp4")
    # The manifest contains only cache-generated, controlled identifiers.
    listing = cache / (job["id"] + ".ffconcat")
    listing.write_text("ffconcat version 1.0\n" + "".join(
        f"file '{name}.mp4'\n" for name in job["segments"]), encoding="utf-8")
    temp = cache / ("out-" + job["id"] + ".mp4")
    run(FF + ["-f", "concat", "-safe", "1", "-i", listing, "-i", cache / f"bed-{job['seconds']}.m4a",
              "-map", "0:v", "-map", "1:a", "-c", "copy", "-movflags", "+faststart", temp])
    temp.replace(output)


def frame_hashes(path):
    data = run(FF + ["-threads", "2", "-i", path, "-map", "0:v", "-an", "-c:v", "rawvideo",
                     "-threads", "1", "-f", "framehash", "-hash", "sha256", "-"])
    return [line.rsplit(b",", 1)[1].strip() for line in data.splitlines() if not line.startswith(b"#")]


def pcm_hash(path):
    return digest(run(FF + ["-i", path, "-map", "0:a", "-vn", "-c:a", "pcm_s16le", "-f", "s16le", "-"]))


def audit(job, outdir, ref_frames, audio):
    path = outdir / (job["id"] + ".mp4")
    raw_probe = run(["ffprobe", "-v", "error", "-show_entries",
                     "stream=codec_type,codec_name,width,height,duration,nb_frames,r_frame_rate,sample_rate,channels",
                     "-of", "json", path])
    streams = json.loads(raw_probe)["streams"]
    v, a = streams
    w, h = SHAPES[job["shape"]]
    frames = frame_hashes(path)
    expected = [one for sid in job["segments"] for one in ref_frames[sid]]
    pcm = pcm_hash(path)
    checks = dict(
        picture=(v["codec_name"], v["width"], v["height"], v["r_frame_rate"]) == ("h264", w, h, "24/1"),
        sound=(a["codec_name"], a["channels"], a["sample_rate"]) == ("aac", 2, "48000"),
        duration=all(abs(float(stream["duration"])-job["seconds"]) < .0001 for stream in streams),
        frame_count=len(frames) == int(v["nb_frames"]) == job["seconds"]*24,
        all_decoded_frames=frames == expected,
        all_decoded_pcm=pcm == audio[job["seconds"]])
    return dict(**job, file_sha256=digest(path.read_bytes()), frames=len(frames), bytes=path.stat().st_size,
                decoded_sequence_sha256=digest(b"".join(frames)), pcm_sha256=pcm, checks=checks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--font", default=font_default(), help="CJK font path")
    p.add_argument("--out", type=Path, default=HERE/"exports")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if not a.font:
        p.error("Supply --font with a CJK font.")
    a.out.mkdir(parents=True, exist_ok=True)
    results = a.out.parent / "results"
    results.mkdir(exist_ok=True)
    segments, jobs = plan()
    start = perf_counter()
    with TemporaryDirectory(prefix=".master800-", dir=a.out.parent) as tmp, ThreadPoolExecutor(a.jobs) as pool:
        cache = Path(tmp)
        list(pool.map(lambda s: encode_segment(s, cache, a.font), segments.values()))
        sound = {s: audio_ref(s, cache) for s in (15, 18)}
        after_segments = perf_counter()
        print("Rendered", len(segments), "video components and two audio beds", flush=True)
        list(pool.map(lambda j: mux(j, cache, a.out), jobs))
        after_mux = perf_counter()
        print("Produced", len(jobs), "real files, auditing all frames and PCM", flush=True)
        refs = dict(zip(segments, pool.map(lambda k: frame_hashes(cache / (k+".mp4")), segments)))
        pcm = {s: pcm_hash(v) for s, v in sound.items()}
        audited = []
        for j in pool.map(lambda j: audit(j, a.out, refs, pcm), jobs):
            audited.append(j)
            if len(audited) % 100 == 0:
                print("Checked", len(audited), flush=True)
        # The cross-file comparison checks slot binding and timeline. The component reference is
        # the rendered slot itself, so a defect shared by its cache entry requires visual review.
    after_audit = perf_counter()
    manifest = results / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in audited), encoding="utf-8")
    stats = dict(total=len(audited), all_checks_pass=sum(all(r["checks"].values()) for r in audited),
                 distinct_file_hashes=len({r["file_sha256"] for r in audited}),
                 distinct_picture_sequences=len({r["decoded_sequence_sha256"] for r in audited}),
                 pass_by_check={k:sum(r["checks"][k] for r in audited) for k in audited[0]["checks"]},
                 decoded_frames=sum(r["frames"] for r in audited), total_bytes=sum(r["bytes"] for r in audited),
                 count_by_length={s:sum(r["seconds"]==s for r in audited) for s in (15,18)},
                 count_by_format={f:sum(r["shape"]==f for r in audited) for f in SHAPES},
                 unique_video_components=len(segments), unique_audio_beds=len(sound), new_h3_requests=0,
                 worker_count=a.jobs, cache_build_seconds=round(after_segments-start,2),
                 mux_seconds=round(after_mux-after_segments,2), audit_seconds=round(after_audit-after_mux,2),
                 total_wall_seconds=round(after_audit-start,2), pcm_references=pcm,
                 manifest_sha256=digest(manifest.read_bytes()), master_sha256=digest(MASTER.read_bytes()),
                 extra_shot_sha256=digest(ORCHARD.read_bytes()), font_sha256=digest(Path(a.font).read_bytes()),
                 ffmpeg=run(["ffmpeg","-version"]).decode().splitlines()[0])
    save_json(results/"summary.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    if stats["all_checks_pass"] != 800 or stats["distinct_picture_sequences"] != 800:
        raise SystemExit("Some files failed the locked technical gates. See manifest.")


if __name__ == "__main__":
    main()
