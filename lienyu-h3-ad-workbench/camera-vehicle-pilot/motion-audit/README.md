# 车辆运动与相机运动的图像辅助测量

本目录只测量十二条原 H3 视频里的可见二维变化。完整视频的匿名观察者负责判断车辆是否前进、倒车，以及物理相机是否后移。本测量不读取那些判断，也不把二维光流等同于真实三维运动。

`design.json` 在媒体到齐前冻结了样本矩阵、车辆红色区域代理、背景特征运动和缺失数据口径。`collect_manifest.py` 从 ModelArts 正式回执冻结十二条媒体及摘要。`analyze.py` 对每条片的 144 帧全部计算，报告红色区域中心与宽度的首尾变化、车辆区域外的特征光流、仿射变换可靠性和可能的相邻帧异常。每条视频都保留在分母中，检测不到的帧和不满足一致性的相邻帧单列。

红色区域是源画面的高色度红色连通区域。它可能遗漏阴影、反射或无色车身，也可能包含红色背景。背景代理在红区外跟踪角点，用 RANSAC 拟合相邻帧的二维部分仿射变换。生成视频中的几何变化、视差、阴影和切镜都会影响该数值。

复现顺序如下。

```sh
python motion-audit/collect_manifest.py results/native \
  --output motion-audit/results/manifest.json

python motion-audit/analyze.py motion-audit/results/manifest.json \
  --output motion-audit/results/measurements.json

python motion-audit/figure.py motion-audit/results/measurements.json \
  --output motion-audit/results/comparison.jpg

python motion-audit/finalize.py motion-audit/results/measurements.json \
  motion-audit/results/comparison.jpg --output motion-audit/results/receipt.json
```

正式结果包括 `results/manifest.json`、`results/measurements.json`、`results/comparison.jpg` 和 `results/receipt.json`。图固定展示种子 24102 的第 0、72、143 帧。黄色框明确标为红色区域代理，避免将其误读为车辆检测真值。
