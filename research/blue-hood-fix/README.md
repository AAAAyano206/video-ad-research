# 蓝车机盖反光精修

只处理原 H3 银灰母版派生的这一条蓝车。冻结上一轮高保真蓝车作为修前，独立 H3 蓝车只做视觉对照。重点第 113、114 帧，也就是约 4.71 和 4.75 秒。所有时间均按 24 帧每秒从零计。

## 本机完整审片

本机归档 `.research-archive/legacy-demos/automotive-ad-blue-hood-demo/index.html` 支持同步播放。六秒完整四路 MP4 和机盖及轮毂、玻璃局部图在该目录。离线 ZIP 留在本机运行归档。仓库保留最新图证、代码和回执。

[机盖五时点同秒图](evidence/closeup.jpg) · [共同母版、修前、修后和 H3 直生全帧](evidence/full-frame.jpg) · [玻璃和轮毂同秒局部](evidence/protection.jpg)

## 本轮结论

根据同一母版的光流，把相邻帧的色差对齐到同一片机盖。以原 H3 VAE 编码修正前后的参考图序列，局部调整上一轮蓝车的潜变量，并在隔离内存拟合真实 VAE 投影的秩一干预。解码后把差值羽化合入原始未压缩合成画面。保护区域使用同一母版与上一轮原始 VAE 画面，在羽化范围外逐像素保持。Hypit 用同一高保真设置编排并绑定母版原声。没有新增文生视频。

第 113、114 帧的波动峰值在移动框约 **3.60→0.77**，固定框约 **2.32→1.58**。全段 144 帧的机盖波动 P95 **2.65→2.34**，在冻结上限 **2.47** 内。5 项预设检查均通过，另一个用固定框覆盖全段的辅助诊断 **1.90→3.04**。背景登记 144 帧均为零位移，音轨逐样本一致。玻璃误差接近修前，轮毂区域中位 RGB 差略升。所有数字都属于取样代理，100 条仍待完整片审看后再决定返工。

[同一母版、权重与模型回执](evidence/lineage.json) · [完整逐帧审查](qa-final.json) · [高保真交付回执](evidence/delivery.json) · [工作台媒体回执](present-receipt.json)

## 复跑

需要前一轮本机原始母版、蓝车原始 VAE 解码与同一潜变量、边缘遮罩、高保真对照文件。依赖 NumPy、Pillow、OpenCV 和 FFmpeg。使用 ModelArts 的研究工作位。

```sh
W=.runtime/blue-hood-fix
python research/blue-hood-fix/repair.py --out "$W/reproduced"
python research/blue-hood-fix/present.py --raw "$W/reproduced/blue.mp4" --work "$W/replay" --bundle "$W/replay-bundle"
python research/blue-hood-fix/qa.py --candidate "$W/replay/delivery/variants/variant-001.mp4" --out "$W/qa-replay"
```
