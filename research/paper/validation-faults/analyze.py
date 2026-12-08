"""Calculate split-time boundary coverage and draw the colored comparison."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inject import HERE, ROOT, WORK, read

FONT = ROOT / "research/report-fonts/NotoSansSC-Regular.ttf"
DARK = "#182b31"
TEAL = "#26797d"
WARM = "#a96039"


def main():
    result = json.loads((HERE / "results.json").read_text())
    split = json.loads((HERE / "calibration.json").read_text())
    rows = result["conditions"]
    cal_first, cal_last = split["calibration_frames_end_exclusive"]
    test_first, test_last = split["holdout_frames_end_exclusive"]
    series = {name: {int(i): v for i, v in row["boundary_mae_by_frame"].items()} for name, row in rows.items()}
    cal = [v for i, v in series["baseline"].items() if cal_first <= i < cal_last]
    limit = max(3., float(np.percentile(cal, 99)) + 1)
    summary = {"calibration_baseline_count": len(cal), "threshold": limit, "conditions": {}}
    for name, values in series.items():
        heldout = [v for i, v in values.items() if test_first <= i < test_last]
        p95 = float(np.percentile(heldout, 95))
        gates = rows[name]["frozen_technical_gates"]
        summary["conditions"][name] = {"holdout_p95": p95, "holdout_count": len(heldout),
            "passes_absolute_gate": rows[name]["boundary_gate_at_3_levels"], "passes_calibrated_gate": p95 <= limit,
            "failed_original_gates": [gate for gate,value in gates.items() if not value]}
    (HERE / "calibrated-results.json").write_text(json.dumps(summary, indent=2)+"\n")
    canvas = Image.new("RGB", (1430, 860), "white")
    draw = ImageDraw.Draw(canvas)
    def label(x, y, value, size=24, color=DARK):
        draw.text((x,y), value, font=ImageFont.truetype(str(FONT),size), fill=color)
    label(35, 17, "林间换漆故障注入与分时段边界复核", 36)
    label(35, 73, "沿冻结蒙版的外侧两像素窄带 · 第 80–143 帧留出读回 · RGB 码值范围 0–255", 23)
    x0,y0,width,height=110,126,1260,270
    top=14.
    def xy(frame,value):
        return x0+width*frame/143, y0+height*(1-float(value)/top)
    for tick in [0,3,6,9,12]:
        x,y=xy(0,tick)
        label(55,y-13,str(tick),20)
        draw.line([(x,y),(x0+width,y)],fill="#dce5e6",width=2)
    draw.line([xy(79.5,0),xy(79.5,top)],fill="#75989c",width=3)
    draw.line([xy(0,limit),xy(143,limit)],fill="#6a7373",width=2)
    for name,color in (("baseline",TEAL),("narrow_spill",WARM)):
        draw.line([xy(i,v) for i,v in sorted(series[name].items())],fill=color,width=4)
    for tick in [0,32,64,80,112,143]:
        label(xy(tick,0)[0]-11, y0+height+8, str(tick), 19)
    label(120, 444, "合格片", 22, TEAL)
    label(235, 444, "构造的窄边溢色", 22, WARM)
    label(448, 444, f"校准门槛 {limit:.2f}", 22)
    baseline = ROOT / json.loads((HERE / "protocol.json").read_text())["baseline"]
    orig=read(baseline)[104,128:227,55:359]
    fault=read(WORK/"narrow_spill.mp4")[104,128:227,55:359]
    diff=np.any(orig!=fault,axis=2)
    overlay=np.rint(orig*.45).astype(np.uint8)
    overlay[diff]=[245,149,65]
    for index, (name, frame) in enumerate((("原合格片",orig),("窄边故障",fault),("故障实际写入位置",overlay))):
        x=35+465*index
        canvas.paste(Image.fromarray(frame).resize((425,139)), (x, 506))
        label(x, 675, name+"  |  第 104 帧", 23)
    label(120,752,"十项原规则均放过窄边溢色。上图记录增加边界专门量测后，同镜头留出时段的响应。", 22)
    label(120,795,"图中故障由显式局部 RGB 处理制造，用于量测诊断。最终类比仍需自然出现的边缘错误。", 22)
    canvas.save(HERE / "fault-diagnostics.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
