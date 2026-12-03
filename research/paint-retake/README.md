# 红蓝绿三色精修

同一个银灰 H3 六秒车镜为唯一派生母版。修前用上一轮红蓝绿 Hypit 返工预览，既有 H3 直生片独立做审片，不参与参考编码、选择区域或潜变量计算。

## 本机审片

打开本机归档 `.research-archive/legacy-demos/automotive-ad-paint-retake-demo/index.html`，在红、蓝、绿之间切换。工作台同时播放共同母版、修前、修后和直生对照。原视频、白模运动关联的部件图和四个固定时点的同秒图可单独复核。该文件夹与完整视频保留在本机。研究代码、同秒图、回执与 Word 进 Git。

## 修改与验证

先从母版追踪翼子板、车门和肩线，缩紧灯芯与轮胎几何保护区。按原高光亮度估计窄反光、漫反射和银蓝残留。新的参考与原片同机位，在 ModelArts 由原 H3 视频 VAE 分别编码。对齐后只给需要变化的区域加潜变量差，另在隔离内存拟合秩一 VAE 投影扰动并实测等价输入。

解码后，对背景和高置信部件核心用同一时间的母版像素软合成，过渡处羽化。蓝车混合同一母版生成的两份蓝色潜变量参考，玻璃和轮芯使用更窄的软合成。Hypit 接收三条选定素材，编排定长输出并绑定母版原声。默认交付的背景细纹检查为 0/3。只在本轮局部 Hypit Runtime 对 H.264 转码启用 CRF 8，原声逐样本保持，马赛克或压缩细纹变化降低。

预设检查项覆盖门板与机盖、玻璃、轮毂、镜头登记和色彩跨帧跳动。最终红绿过代理门槛，蓝车机盖的跨帧跳动仍高于门槛。全帧的代理分不等于商业质量。用户看过整段之后，才把本轮的方法用于 100 条。

[部件标注](parts-evidence/README.md) · [三色同秒全图](evidence/three-color-board.jpg) · [三色同秒局部](evidence/hood-and-shoulder.jpg) · [VAE 试验记录](evidence/model-trials.json) · [冻结门槛](quality-protocol.json) · [交付与独立审查](quality-hypit-hq.json)

## 复跑

先依部件说明从同一母版制备并冻结两份本机遮罩。重放初始两种材料配置、缩紧遮罩、光流试验与蓝色专项的 ModelArts 命令如下。光流试验需要 OpenCV，其余用 NumPy、Pillow、FFmpeg。所有模型读写限于现有研究作业位置和单独实验缓存。

```sh
MASKS=.runtime/fresh100/paint-retake
W=.runtime/paint-retake
python research/paint-retake/retake.py --masks "$MASKS/parts-masks.npz"
python research/paint-retake/retake.py --work "$W/tight" --masks "$MASKS/parts-masks.npz" --edge-masks "$MASKS/edge-masks.npz" --profiles coat
python research/paint-retake/retake.py --work "$W/motion" --masks "$MASKS/parts-masks.npz" --edge-masks "$MASKS/edge-masks.npz" --profiles coat --motion-filter
python research/paint-retake/retake.py --work "$W/cobalt" --masks "$MASKS/parts-masks.npz" --edge-masks "$MASKS/edge-masks.npz" --profiles cobalt --workers 3 --colors blue
python research/paint-retake/blend_blue.py
python research/paint-retake/retain.py --parts "$MASKS/parts-masks.npz" --edge "$MASKS/edge-masks.npz" --trials "$W/tight" --blue "$W/blue-mixed/hero.mp4" --blue-glass-wheels --out "$W/retain-mixed"
python research/paint-retake/present.py --repaired "$W/retain-mixed/variants" --hypit-crf 8 --work "$W/hq-replay" --bundle "$W/hq-replay-bundle"
python research/paint-retake/quality.py --after "$W/hq-replay/delivery" --out "$W/final-quality"
```

后续 [H3 参考资产分流与成本验证](reference-routing.md) 把车型、轮毂、车标、环境和人物分别建账。大场景和座舱结构可用白模、骨架及脸向做可测的约束。
