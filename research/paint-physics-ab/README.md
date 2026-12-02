# 同一红车的遮罩去噪与物理差分反射

固定银灰母版和上一轮红车。两条研究试片均实际交给 Hypit，都是六秒、24 fps、144 帧。对照依次显示银灰母版、上一轮红车、A 弱档和 B。100 条继续等三色整段的视觉验收。

本机完整四路 MP4 在 `.runtime/paint-physics-ab/publish/red-ab-comparison.mp4`。 [实际成片同秒图](evidence/comparison.jpg) · [独立核验摘要](evidence/summary.json) · [Hypit 交付回执](evidence/delivery.json)

## A 原 H3 遮罩去噪

用同一个真实红车 VAE 潜变量、同一 seed、同一逐帧车漆遮罩在 ModelArts 原 H3 FL2VA INT8 与 Turbo 图上跑两档。遮罩覆盖 1,522/18,048 个视频潜变量位置，外部最大绝对误差 4.77×10⁻⁷，音频占位潜变量最大误差 2.98×10⁻⁸。主模型仍处理完整张量，遮罩面积不能用于推算时延。弱档为两步、13.954 秒，第二次共享热工位的中档为三步、5.617 秒。两次的热机与缓存条件不同。

两档都补出 4.33、5.58 秒的暖色肩线，也在后轮前方的原漆面上生成了类似进气口的黑色凹痕。弱档在 2.67 秒的机盖还出现折痕状反光。选更保守的弱档用作共同成片对照。用原 H3 解码差值回填源区域，编码前之外逐像素保持上一轮，Hypit 恢复母版原声。**A 证明主模型能补出反射，也说明锁住遮罩外仍不够。**

[原 H3 解码三路图](evidence/sampling.jpg) · [弱档实际采样](evidence/sampling.json) · [中档实际采样](evidence/sampling-moderate.json) · [弱档写回谱系](evidence/a-lineage.json)

## B 银灰校准后算红漆差分

从母版跟踪、部件遮罩和原银漆亮度拟合近似曲面及天空、护栏、路面照明。第 64、104、134 帧和附近帧不参与拟合，共使用 35 帧拟合。用同一曲面和灯光比较平面及曲面模型。留出帧汇总线性亮度误差 **0.0886→0.0707**，亮带重合 **0.080→0.164**。肩线亮带中心误差 **52.8→18.6 像素**，机盖却从 **12.0→23.9 像素**，门板从 **17.7→37.9 像素**。反光位置校准仍失败。

用相同曲面与照明计算红、银差值，只作为原 H3 VAE 参考，施加隔离秩一干预并实际解码，最终只回填漆面。试片没有出现 A 的假进气口，机盖和肩线偏蓝紫，亮带也不够清楚。CPU 拟合 0.662 秒，144 帧物理计算 0.789 秒，含编码本地阶段 3.441 秒。原 H3 VAE 编码约 3.03 秒、解码约 3.02 秒。这条路线没有视频主模型去噪。

[留出校准图](evidence/silver-calibration.jpg) · [留出检查与物理计算回执](evidence/physical-calibration.json) · [VAE 与隔离权重谱系](evidence/b-lineage.json)

## 同一口径验收

两条都保住 144 帧的背景对位，玻璃、轮毂达到当前红车的保护范围，母版原声逐样本相同。相对基线，A 的机盖和门板波动都增加，B 的机盖略稳、门板波动仍增加。观感均未通过。A 下一步要约束遮罩内部的车身结构，B 先把银灰机盖和门板反光位置校准。三色完整片观感通过后做 100 条。100 条验收满意后再讨论换母版和车型。

## 本机复跑

准备冻结母版、留存的当前红车 VAE 研究输入和 ModelArts 研究工位。NumPy、Pillow、OpenCV、FFmpeg 用于本机参考与合成。

```sh
W=.runtime/paint-physics-ab
python research/paint-physics-ab/masked_h3.py --out "$W/masked"
python research/paint-physics-ab/apply_masked.py --source "$W/masked/weak" --out "$W/replay-a"
python research/paint-physics-ab/physical.py --out "$W/replay-physics"
python research/paint-physics-ab/apply_physical.py --source "$W/replay-physics" --out "$W/replay-b"
python research/paint-physics-ab/present.py --a "$W/replay-a/red.mp4" --a-receipt "$W/replay-a/lineage.json" --b "$W/replay-b/red.mp4" --b-receipt "$W/replay-b/lineage.json" --out "$W/replay-publish"
python research/paint-physics-ab/audit.py --publish "$W/replay-publish" --out "$W/replay-audit"
```
