# 同母版换车标验证

用轮毂实验的同一条 6 秒 H3 银车母版，将机盖标记替换为项目绘制的青色无字徽记。车标由原 H3 VAE 完成局部潜空间编辑，在 ModelArts 使用临时隔离权重解码，由 Hypit 交付完整成片。

- [母版原片](../replacement-wheel/evidence/source-master.mp4)
- [换车标完整视频](evidence/badge-replacement.mp4)
- [3.00、4.25、5.58 秒同秒放大图](evidence/same-time-badge.jpg)
- [母版车标位置和像素大小](evidence/geometry-audit.jpg)
- [数据与交付回执](evidence/summary.json)

在原片上标注 23 个关键帧，其余 121 帧用机盖和灯缘锚点跟踪。将车标附近放大 7.5 倍，经原 H3 VAE 编码后写入局部差值。独立留出区域的边界激活误差由 0.03145 降至 0.03048。解码回贴时补了一部分丢失的细节，前 39 帧保持原样，之后渐入 31 帧，余下 74 帧使用完整编辑强度。实际成片 144 帧、24 fps，原声逐样本一致。新增文生视频调用 0 次。

第 5.58 秒的原标记约 5 × 3 像素，足以验证落点和基本轮廓。需要清楚还原徽记字样时，应改用有可辨特征的近景，并提供目标图样。

## 复现

从仓库根目录运行，输入母版位于 `.runtime/fresh100/sources/master.mp4`，ModelArts 与 Hypit 使用主项目既有研究配置。

```sh
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/replacement-badge/geometry.py --source .runtime/fresh100/sources/master.mp4 --out .runtime/replacement-badge/geometry
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/replacement-badge/run.py --work .runtime/replacement-badge --geometry .runtime/replacement-badge/geometry/poses.json
```
