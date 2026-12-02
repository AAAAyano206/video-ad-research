"""Independently inspect the preregistered ten actual exports in a completed batch."""
import argparse
import tempfile
from pathlib import Path

from controls import (Image, ImageDraw, digest, pcm, correlations, execute, frame, font,
                      json, shutil, sys, probe, HERE, np)

CITIES = ["上海","杭州","成都","武汉","广州"]


def contact(sample, shots, file):
    canvas=Image.new("RGB",(1600,1568),"white"); draw=ImageDraw.Draw(canvas)
    draw.text((22,12),"一条母版的五种剪辑，在横竖画幅里的真实成片",fill="#143f40",font=font(42))
    draw.text((23,82),"每行来自同一剪辑与城市。左三格为横版，右三格为竖版；从左到右为首帧、中点及末秒。",fill="#485e62",font=font(24))
    for i in range(5):
        y=133+i*286
        wide,vertical=[row for row in sample if row["edit"]==i]
        draw.text((25,y),f"{wide['theme']}  /  {wide['seconds']} 秒  /  {wide['city']}",fill="#205953",font=font(29))
        col=0
        for r in (wide,vertical):
            iw=320 if col==0 else 174
            for p in shots[r["id"]]:
                with Image.open(p) as im:
                    im.thumbnail((iw,218))
                    left=(25+col*328) if col<3 else (1020+(col-3)*183)
                    canvas.paste(im,(left,y+44))
                col+=1
    canvas.save(file,quality=92)


def ref_at(ranges, t):
    position=0
    for begin,end in ranges:
        if t<position+end-begin:return begin+t-position
        position+=end-begin
    raise ValueError(t)


def evaluate(work,out):
    manifest=json.loads((work/"manifest.json").read_text())
    variants=manifest["variants"]
    assert len(variants)==50
    sample=sorted([v for v in variants if v["city"]==CITIES[v["edit"]]],key=lambda x:(x["edit"],x["format"]=="vertical"))
    assert len(sample)==10 and len({(r["edit"],r["format"]) for r in sample})==10
    master=work/manifest["master"]
    if digest(master)!=manifest["master_sha256"]:raise ValueError("母版摘要与批次不符")
    master_sound=pcm(master)
    items=[]
    out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp); images={}
        for row in sample:
            path=work/row["file"];assert digest(path)==row["file_sha256"]
            stats=probe(path)
            assert stats["frames"]==24*row["seconds"]
            samples=[0,row["seconds"]/2,row["seconds"]-1]
            images[row["id"]]=[]
            image_checks=[]
            for frame_no, t in enumerate(samples):
                fig=temp/f"{row['id']}-{frame_no}.png"
                frame(path,t,fig)
                original_t=ref_at(row["source_ranges"],t)
                ref=temp/"ref.png";frame(master,original_t,ref)
                images[row["id"]].append(fig)
                x,y,w,h=row["facts"]["viewport"]
                with Image.open(fig) as im, Image.open(ref) as origin:
                    view=np.array(im.convert("RGB").crop((x,y,x+w,y+h)).resize((128,85),Image.Resampling.BILINEAR),dtype=float)
                    original=np.array(origin.convert("RGB").resize((128,85),Image.Resampling.BILINEAR),dtype=float)
                    channel_error=float(np.mean(np.abs(view-original)))
                image_checks.append(dict(final_seconds=t,source_seconds=original_t,mean_8bit_rgb_error=round(channel_error,3)))
            sound=correlations(pcm(path),master_sound,row["source_ranges"])
            items.append(dict(id=row["id"],city=row["city"],theme=row["theme"],cta=row["cta"],format=row["format"],
                              seconds=row["seconds"],sha256=digest(path),picture_samples=image_checks,audio_checks=sound))
        contact(sample,images,out/"batch50-review.jpg")
        if sys.platform=="darwin" and shutil.which("swiftc"):
            cmd=temp/"ocr";execute("swiftc",HERE/"read_overlays.swift","-o",cmd)
            ocr=json.loads(execute(cmd,*[f for paths in images.values() for f in paths]))
            (out/"batch50-ocr.json").write_text(json.dumps(ocr,ensure_ascii=False,indent=2)+"\n")
        else:
            ocr_file=out/"batch50-ocr.json"
            prior=out/"batch50-review.json"
            same=prior.is_file() and json.loads(prior.read_text()).get("master_sha256")==manifest["master_sha256"]
            ocr=json.loads(ocr_file.read_text()) if same and ocr_file.exists() else {}
        for item in items:
            words={key:0 for key in ("theme","city","cta")}
            for i in range(3):
                obs=ocr.get(f"{item['id']}-{i}.png",[])
                text="".join(o["text"].replace(" ","") for o in obs)
                for key in words:words[key]+=item[key] in text
            item["ocr_frames_matching"]=words
    corr=[c["r"] for r in items for c in r["audio_checks"] if c["r"] is not None]
    diffs=[c["mean_8bit_rgb_error"] for r in items for c in r["picture_samples"]]
    result={"master_sha256":manifest["master_sha256"],"sample_size":len(items),"movie_frame_samples":len(diffs),
            "sampling":"sample-plan.json；横竖成对读片，两种画幅、五种剪辑、五城均覆盖。",
            "counterexamples":"城市名是投放标签；产品品牌、相机运动、镜头内容新意和听感需要独立审核。",
            "max_mean_8bit_rgb_error":max(diffs),"audio_windows":sum(len(r['audio_checks']) for r in items),
            "identifiable_audio_windows":len(corr),"min_identifiable_audio_r":min(corr) if corr else None,"samples":items}
    (out/"batch50-review.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="samples"},ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("completed_batch",type=Path)
    p.add_argument("--out",type=Path,default=HERE/"evidence")
    args=p.parse_args();evaluate(args.completed_batch,args.out)
