"""Extract preregistered stills from final MP4s and check their decoded audio timing."""
import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent


def read(*args):
    return subprocess.run(args, check=True, capture_output=True).stdout


def timing(duration):
    return sorted({0, round(.15*duration*24), 143, 144, round(.5*duration*24),
                   (duration-6)*24-1, (duration-6)*24, round(.85*duration*24), duration*24-1})


def pcm(path):
    raw = read("ffmpeg", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1",
               "-ar", "12000", "-f", "s16le", "-")
    return np.frombuffer(raw, dtype="<i2").astype("float64")


def correlation(left, right):
    return round(float(np.corrcoef(left, right)[0, 1]), 5)


def collect(entry, out, master_audio):
    video = HERE.parent / "exports" / entry["name"]
    meta = json.loads(read("ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,width,height,duration,nb_frames,r_frame_rate",
                          "-of", "json", str(video)))["streams"]
    duration = int(entry["expected"][1])
    frames = timing(duration)
    template = out / (video.stem + "-%02d.png")
    v = next(stream for stream in meta if stream['codec_type'] == 'video')
    width, height = v['width'], v['height']
    chunk_size = width * height * 3
    # Read every decoded frame in display order; no image muxer time-base conversion.
    cmd = ["ffmpeg","-loglevel","error","-threads","2","-i",str(video),"-an",
           "-fps_mode","passthrough","-c:v","rawvideo","-threads","1","-pix_fmt","rgb24","-f","rawvideo","-"]
    count = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as decoder:
        while True:
            chunk = decoder.stdout.read(chunk_size)
            if not chunk:
                break
            if len(chunk) != chunk_size:
                raise ValueError(f"Partial frame in {video}")
            if count in frames:
                nth = frames.index(count)+1
                Image.frombytes("RGB",(width,height),chunk).save(str(template) % nth)
            count += 1
        if decoder.wait() or count != duration*24:
            raise ValueError(f"Invalid frame count {count} in {video}")
    audio = pcm(video)
    start = (duration - 6)*12000
    return dict(sample=entry['name'], sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                frames_checked=frames, streams=meta, audio_clock={
                    'comparison':'first 2s of closing picture, delivered mono PCM vs master mono PCM downsampled to 12kHz',
                    'r_same_clock':correlation(audio[start:start+24000],master_audio[start:start+24000]),
                    'r_original_closing':correlation(audio[start:start+24000],master_audio[144000:168000]),
                    'rms_normalized':round(float(np.sqrt(np.mean(audio[start:start+24000]**2))/32768),5)})


def strip_image(entry, out, size=(300, 175), indices=None):
    dur = int(entry["expected"][1])
    chosen = indices or [round(.15*dur*24), round(.5*dur*24), round(.85*dur*24)]
    canvas = Image.new("RGB",(size[0]*len(chosen),size[1]),"#eef3f1")
    for col, n in enumerate(chosen):
        seq = timing(dur).index(n)+1
        src = out / (Path(entry['name']).stem + f"-{seq:02d}.png")
        with Image.open(src) as img:
            img.thumbnail(size, Image.Resampling.LANCZOS)
            canvas.paste(img, (col*size[0]+(size[0]-img.width)//2,(size[1]-img.height)//2))
    return canvas


def report_figure(entries, directory, font_path):
    rows = (entries[0], entries[6])
    sheet = Image.new("RGB", (1592, 838), "white")
    draw = ImageDraw.Draw(sheet)
    font = lambda size: ImageFont.truetype(str(font_path), size)
    draw.text((18, 5), "两份成片的开场、中段与结尾", font=font(39), fill="#143434")
    for col, label in enumerate(("开场 · 2.71 秒", "城市字幕 · 9.00 秒", "结尾 · 15.29 秒")):
        draw.text((18+col*524, 65), label, font=font(29), fill="#12645a")
    for row, e in enumerate(rows):
        y = 122 + row*345
        for col, n in enumerate((65,216,367)):
            item = directory / (Path(e['name']).stem + f"-{timing(18).index(n)+1:02d}.png")
            with Image.open(item) as img:
                img = img.resize((508,286), Image.Resampling.LANCZOS)
                sheet.paste(img,(18+col*524,y))
        labels = (("圆尾灯、带尾翼的红色跑车","上海站，雾桥与河岸","方形尾灯的车，展示外观"),
                  ("果园里的红色跑车，侧窗与轮毂可见","广州站，同一段雾桥与河岸","文案邀请看内饰，画面仍是外观"))[row]
        for col,label in enumerate(labels):
            draw.text((18+col*524,y+291),label,font=font(24),fill="#314d4a")
    sheet.save(HERE/"review-evidence.jpg", quality=93, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stills", type=Path, required=True, help="empty temporary directory")
    args = parser.parse_args()
    out = args.stills
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((HERE/"plan.json").read_text())
    master = HERE.parents[2] / ".research-archive/automotive-ad-prompt-demo/media/red-red.mp4"
    audio = pcm(master)
    entries = plan['sample']
    with ThreadPoolExecutor(3) as pool:
        outputs = list(pool.map(lambda e:collect(e,out,audio), entries))
    (HERE/"measurements.json").write_text(json.dumps(outputs, ensure_ascii=False, indent=2)+"\n")
    font_path = next((p for p in (Path("/System/Library/Fonts/STHeiti Medium.ttc"), Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")) if p.is_file()), None)
    if font_path is None:
        parser.error("A CJK font is required for the annotated evidence sheet")
    report_figure(entries, out, font_path)
    font = ImageFont.truetype(str(font_path),26)
    for part in range(4):
        sheet = Image.new("RGB",(1380,1640),"#f4f6f4")
        draw = ImageDraw.Draw(sheet)
        for row, entry in enumerate(entries[part*4:part*4+4]):
            draw.text((15,410*row+5),f"样本 {entry['pair']}  {entry['name']}",fill="#1c322f",font=font)
            strip=strip_image(entry,out,(448,364))
            sheet.paste(strip,(18,row*410+40))
        sheet.save(out / f"overview-{part}.jpg",quality=92)
    # Use all both-side boundary stills for the four combinations of duration and opening.
    for i in (0,4,8,12):
        entry=entries[i]
        dur=int(entry['expected'][1])
        inds=[0,143,144,(dur-6)*24-1,(dur-6)*24,dur*24-1]
        strip_image(entry,out,(310,190),inds).save(out/f"cuts-{i}.jpg",quality=90)


if __name__=="__main__":
    main()
