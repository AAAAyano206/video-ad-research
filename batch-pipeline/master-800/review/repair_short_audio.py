"""Attach shot-following source sound to one short release and compare clocks."""
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from inspect_sample import HERE, pcm, correlation, read

SOURCE = HERE.parents[2] / ".research-archive/automotive-ad-prompt-demo/media/red-red.mp4"
SHORT = HERE.parent/"exports/wide-15-slope-t2-c3-a2.mp4"
FIXED = HERE/"short-source-audio.mp4"


def video_hashes(path):
    lines = read("ffmpeg","-v","error","-i",str(path),"-an","-map","0:v:0","-c:v","rawvideo",
                 "-threads","1","-fps_mode","passthrough","-f","framehash","-hash","sha256","-").splitlines()
    return [line.rsplit(b",",1)[1].strip() for line in lines if not line.startswith(b"#")]


def probe(path):
    return json.loads(read("ffprobe","-v","error","-show_entries","stream=codec_type,duration,nb_frames",
                          "-of","json",str(path)))["streams"]


def draw_clock(stats):
    canvas = Image.new("RGB",(1440,600),"white")
    draw = ImageDraw.Draw(canvas)
    font_file = next(p for p in (Path("/System/Library/Fonts/STHeiti Medium.ttc"),
                     Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")) if p.is_file())
    font=lambda size:ImageFont.truetype(str(font_file),size)
    draw.text((20,10),"把原声和收尾画面一起提前三秒",font=font(39),fill="#193e43")
    draw.text((20,73),"横轴为交付片播放时刻，格内为母版时间。短版收尾的画面取自母版第 12–18 秒。",font=font(25),fill="#4f666a")
    left,step=205,64
    rows=[("15 秒画面",[(0,6,0,6),(6,9,6,9),(9,15,12,18)]),
          ("原批次音轨",[(0,6,0,6),(6,9,6,9),(9,15,9,15)]),
          ("修正音轨",[(0,6,0,6),(6,9,6,9),(9,15,12,18)])]
    for i,(label,parts) in enumerate(rows):
        y=160+i*104
        draw.text((20,y+20),label,font=font(29),fill="#193e43")
        for j,(a,b,src,dst) in enumerate(parts):
            color=("#dfeae9","#ecf1ee","#badbd2")[j]
            if i==1 and j==2: color="#f4d7bf"
            x=left+a*step
            draw.rectangle((x,y,x+(b-a)*step-3,y+67),fill=color)
            draw.text((x+(b-a)*step/2,y+33),f"{src}–{dst} 秒",font=font(26),anchor='mm',fill="#143c3e")
    for t in (0,6,9,15):
        x=left+t*step
        draw.text((x,120),f"{t} s",font=font(23),anchor="ma",fill="#53676b")
    draw.text((20,490),f"收尾前 2 秒与母版收尾原声的波形相关系数　{stats['prior']['r_source_close']:.4f} → {stats['fixed']['r_source_close']:.4f}",font=font(29),fill="#0f6055")
    draw.text((20,542),f"已逐帧复核修正前后 {stats['identical_decoded_video_frames']}/{stats['decoded_video_frames']} 帧完全相同。",font=font(24),fill="#4f666a")
    canvas.save(HERE/"source-audio-clock.png",optimize=True)


def main():
    # Keep 0–9 s and 12–18 s. A 5 ms fade on both sides of the join avoids a step
    # discontinuity while retaining all samples and the new shot boundary at 9 s.
    filters=("[1:a]asplit=2[left][right];"
             "[left]atrim=start_sample=0:end_sample=432000,asetpts=PTS-STARTPTS,"
             "afade=t=out:st=8.995:d=0.005[a];"
             "[right]atrim=start_sample=576000:end_sample=864000,asetpts=PTS-STARTPTS,"
             "afade=t=in:st=0:d=0.005,afade=t=out:st=5.75:d=0.25[b];"
             "[a][b]concat=n=2:v=0:a=1[bed]")
    read("ffmpeg","-nostdin","-v","error","-y","-i",str(SHORT),"-i",str(SOURCE),
         "-filter_complex",filters,"-map","0:v:0","-map","[bed]","-map_metadata","-1",
         "-c:v","copy","-c:a","aac","-b:a","160k","-movflags","+faststart",str(FIXED))
    old,new=video_hashes(SHORT),video_hashes(FIXED)
    if len(old)!=360 or old!=new:
        raise ValueError("Decoded picture changed")
    reference = pcm(SOURCE)
    samples={"prior":pcm(SHORT),"fixed":pcm(FIXED)}
    stats={"source":SOURCE.name,"prior_file":SHORT.name,"fixed_file":FIXED.name,
           "source_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
           "prior_sha256":hashlib.sha256(SHORT.read_bytes()).hexdigest(),
           "fixed_sha256":hashlib.sha256(FIXED.read_bytes()).hexdigest(),
           "decoded_video_frames":len(old),"identical_decoded_video_frames":sum(a==b for a,b in zip(old,new)),
           "comparison":"Pearson correlation on 24,000 mono PCM samples resampled to 12kHz; delivered 9–11s vs original 9–11s or 12–14s.",
           "filter":filters,"edited_streams":probe(FIXED)}
    for case,audio in samples.items():
        window=audio[108000:132000]
        stats[case]={"r_original_clock":correlation(window,reference[108000:132000]),
                     "r_source_close":correlation(window,reference[144000:168000])}
    if stats['prior']['r_source_close']>.1 or stats['fixed']['r_source_close']<.98:
        raise ValueError(stats)
    if any(abs(float(stream['duration'])-15)>.001 for stream in stats['edited_streams']):
        raise ValueError("Duration changed")
    (HERE/"audio-clock.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2)+"\n")
    draw_clock(stats)
    print(stats['prior'],stats['fixed'],stats['identical_decoded_video_frames'])


if __name__=="__main__":
    main()
