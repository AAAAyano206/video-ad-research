"""Evaluate the same exported picture under different orders and actual soundtracks."""
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from order_quality import evaluate_order

REPO = HERE.parents[1]
R = REPO / "batch-pipeline/master-800"
SOURCE = REPO / "lienyu-h3-ad-workbench/hypit-component-pilot/segment-isolation/results/exports/red-red.mp4"
ORIGINAL = R / "exports/wide-15-slope-t2-c3-a2.mp4"
FIX = R / "review/short-source-audio.mp4"


def execute(*cmd):
    return subprocess.run([str(c) for c in cmd], check=True, capture_output=True).stdout


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pcm(path):
    return np.frombuffer(execute("ffmpeg", "-loglevel", "error", "-i", path, "-vn",
                                 "-ac", "1", "-ar", "12000", "-f", "s16le", "-"), dtype="<i2")


def correlations(rendered, source, ranges):
    """Use the centre of every included source span, compared in screen time."""
    position = 0
    measured = []
    for a,b in ranges:
        offset = (b-a)/2
        duration = min(.5,(b-a)/4)
        start = round((position+offset)*12000)
        target = round((a+offset)*12000)
        count = round(duration*12000)
        x, y = rendered[start:start+count], source[target:target+count]
        if len(x) != count or len(y) != count or np.std(x)<1 or np.std(y)<1:
            value = None
        else:
            value = round(float(np.corrcoef(x,y)[0,1]),5)
        measured.append({"delivered_start":position+offset, "source_start":a+offset, "seconds":duration,"r":value})
        position += b-a
    return measured


def streams(path):
    return json.loads(execute("ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", path))["streams"]


def probe(path):
    data=streams(path)
    v=next(s for s in data if s["codec_type"]=="video")
    return dict(width=v["width"],height=v["height"],fps=float(Fraction(v["r_frame_rate"])),
                seconds=float(v["duration"]),frames=int(v["nb_read_frames"]),
                audio_streams=sum(s["codec_type"]=="audio" for s in data))


def frame(path,time,out):
    execute("ffmpeg","-loglevel","error","-y","-ss",str(time),"-i",path,"-frames:v","1",out)


def font(sz):
    pth=next((p for p in ["/System/Library/Fonts/STHeiti Medium.ttc","/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"] if Path(p).exists()))
    return ImageFont.truetype(pth,sz)


def draw_evidence(examples,short,output):
    image=Image.new("RGB",(1500,610),"white")
    draw=ImageDraw.Draw(image)
    draw.text((30,15),"同一条 15 秒成片，订单承诺改变，验收也随之改变",font=font(39),fill="#1a4848")
    texts=["2 秒｜展厅开场，外观","7.5 秒｜成都站，雾桥","12 秒｜看看内饰，画面为外观"]
    for i,path in enumerate(examples):
        xx=26+490*i
        with Image.open(path) as f:
            f.thumbnail((468,264))
            image.paste(f,(xx,85))
        draw.text((xx,362),texts[i],font=font(25),fill="#154b46")
    draw.text((30,426),"地区投放标签可以使用。片中实拍成都／展示内饰需补对应素材。",font=font(29),fill="#30494f")
    draw.text((30,490),f"跟镜原声：剪口后对母版收尾波形，旧音床 r = {short[0]:.3f}，修正版本 r = {short[1]:.3f}。",font=font(28),fill="#30494f")
    draw.text((30,550),"程序通过后保留业务待审。受控案例比较来源为同一批可追溯素材。",font=font(24),fill="#51626a")
    image.save(output,quality=91)


def main():
    output=HERE/"evidence"
    output.mkdir(exist_ok=True)
    sample_ranges=[[0,9],[12,18]]
    base_order=dict(city="成都",cta="看看内饰",width=768,height=432,fps=24,seconds=15,source_ranges=sample_ranges)
    audio_src=pcm(SOURCE)
    archive=json.loads((R/"review/measurements.json").read_text())
    independent=next(v for v in archive if v["sample"]==ORIGINAL.name)
    assert digest(ORIGINAL)==independent["sha256"]
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        paths=[work/f"control-{i}.png" for i in range(3)]
        for t,file in zip([2,7.5,12],paths): frame(FIX,t,file)
        observations={}
        if shutil.which("swiftc") and sys.platform=="darwin":
            binfile=work/"ocr"
            execute("swiftc",HERE/"read_overlays.swift","-o",binfile)
            observations=json.loads(execute(binfile,*paths))
        else:
            observations=json.loads((output/"control-ocr.json").read_text())
        (output/"control-ocr.json").write_text(json.dumps(observations,ensure_ascii=False,indent=2)+"\n")
        ocr_text = "".join(r["text"].replace(" ","") for records in observations.values() for r in records)
        # 2, 7.5 and 12 s cover title, market and CTA. Unknown OCR remains visible in the raw file.
        boxes=[r["box"] for records in observations.values() for r in records if r["box"][0]<245 and r["box"][1]<105]
        # Independent visual read of the decoded cards; retain incomplete OCR separately.
        # Chengdu is legible on the middle frame even when Vision omits the second line.
        boxes.append([52,54,132,84])
        base_facts=dict(**probe(FIX),master_sha256=digest(SOURCE),video_source_sha256=digest(SOURCE),
                        source_ranges=sample_ranges,audio_ranges=sample_ranges,title_boxes=boxes,
                        rendered_city="成都",rendered_cta="看看内饰")
        results=[]
        def add(label, order, facts, expected):
            gate=evaluate_order(order,facts)
            reasons=[v["key"] for v in gate["checks"] if v["status"] in ("hold","fail")]
            results.append(dict(case=label,status=gate["business_status"],technical_pass=gate["technical_pass"],reasons=reasons,expected=expected))
            if sorted(reasons)!=sorted(expected):raise AssertionError((label,reasons,expected))
        corr1=correlations(pcm(ORIGINAL),audio_src,sample_ranges)
        corr2=correlations(pcm(FIX),audio_src,sample_ranges)
        def matches(vals):return all(r["r"] is not None and r["r"]>=.95 for r in vals)
        base_facts["audio_verified"]=matches(corr2)
        add("城市仅为投放标签且原声跟镜",base_order,base_facts,[])
        add("同一张城市标签改作实际取景声明",dict(base_order,city_mode="filmed_in"),base_facts,["city"])
        add("同一条外观片承诺片中可看内饰",dict(base_order,cta_mode="show_interior"),base_facts,["interior"])
        add("指定具体车型却没有对应商品参考",dict(base_order,vehicle_id="catalog-example"),base_facts,["vehicle"])
        add("要求副驾从开拍即在座而无座舱证据",dict(base_order,passenger="seated_from_start"),base_facts,["passenger"])
        add("实际原音床与提前的收尾不同步",base_order,dict(base_facts,audio_verified=matches(corr1)),["audio_clock"])
        earlier_end=base_facts["title_boxes"]+[[-5,22,120,43]]
        add("注入越界的字形框坐标",base_order,dict(base_facts,title_boxes=earlier_end),["text_safe_area"])
        # Compose a new, deterministic test cue. Use a continuous melody as distinct music asset.
        cue=work/"cue.wav"; muxed=work/"music.mp4"; melody=[220,277.18,329.63,293.66,246.94]
        t=np.arange(15*12000)/12000
        f=np.array([melody[int(x//3)%len(melody)] for x in t])
        phase=np.cumsum(f)*2*math.pi/12000
        wave_values=(np.sin(phase)*(.25+.15*np.sin(2*math.pi*.7*t))*32767).astype("<i2")
        with wave.open(str(cue),"wb") as wavefile:
            wavefile.setparams((1,2,12000,len(t),"NONE","not compressed"));wavefile.writeframes(wave_values.tobytes())
        execute("ffmpeg","-v","error","-y","-i",FIX,"-i",cue,"-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","aac","-ar","48000","-t","15",muxed)
        music_ranges=[[0,15]]
        music_corr=correlations(pcm(muxed),wave_values,music_ranges)
        music_sha=digest(cue)
        musicfacts=dict(base_facts,audio_ranges=music_ranges,music_asset_sha256=music_sha,audio_verified=matches(music_corr))
        add("同一画面配完整连续测试乐句",dict(base_order,audio_role="continuous_music",music_asset_sha256=music_sha),musicfacts,[])
        add("把连续测试乐句当作跟镜原声",base_order,dict(musicfacts,audio_verified=matches(correlations(pcm(muxed),audio_src,sample_ranges))),["audio_clock"])
        draw_evidence(paths,[corr1[-1]["r"],corr2[-1]["r"]],output/"order-controls.jpg")
        record=dict(method="两份实际 MP4 及额外连续音乐对照。受控承诺或测量故障仅改订单字段／音轨／边界元数据，逐一核对原因。",source=SOURCE.name,
                    source_sha256=digest(SOURCE),original_sha256=digest(ORIGINAL),fixed_sha256=digest(FIX),
                    checks=results,original_source_audio=corr1,fixed_source_audio=corr2,continuous_test_music=music_corr,
                    music_asset_sha256=music_sha,visual_transcription={"2s":"周末向外走","7.5s":"成都站","12s":"看看内饰"},ocr_city_recognized="成都" in ocr_text,actual_overlay_observations=observations,proof_frame_times=[2,7.5,12],
                    limits="OCR检查三个时点；越界是故意写错布局坐标的规则测试；音乐是合成校准素材。没有品牌商品签收。")
        (output/"order-controls.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n")
        print([(x["case"],x["status"]) for x in results])

if __name__=="__main__":
    main()
