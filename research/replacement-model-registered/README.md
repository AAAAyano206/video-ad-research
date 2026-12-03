# 用原 H3 参考图配准后侧窗及车顶

沿用 144 帧银灰母版。上一版从母版拉伸后车顶，接合处出现折线和重影。本轮取已核验的 [原 H3 B 组 PNG](../h3-reference-stills/evidence/scene-only-shooting-brake/reference.png) 的实际后侧窗纹理，用两只近侧轮的中心和后视镜对齐母版。两轮中心固定沿道路运动的位置，后视镜提供窗线旁的第三个对齐点。只处理后立柱、后侧窗和相邻车顶。母版的驾驶员、玻璃前部、车头、轮毂和道路都设有保护区域。

| 检查 | 实测 |
| --- | --- |
| 帧覆盖 | 0–82 帧逐像素等于母版，83–143 帧有编辑，92–143 帧的参考输入权重至少 0.85 |
| 保护区 | 车头、道路、后视镜、两轮、驾驶员和编辑区外均为 0 改动像素，按进入模型前的 RGB 引导实测 |
| 第 134 帧（5.58 秒） | 后侧窗及邻接区域改动 5,239 像素。轮廓新增 155 像素、去除 230 像素，76 列的上轮廓移动至少 2 像素 |
| 复看 | 后侧窗出现清晰的新弧线和立柱，前部造型仍为母版。视角接近时最自然，渐入区可见两套轮廓混合 |

当前只有一个可信参考视角。这个样本支持后段局部车型结构控制，要在早段、转角或整车都换型，还需要可配准的多视角同车型参考，并重新核对车轮位置和车体连续性。

## 实际派生

把配准控制送到 ModelArts 原 H3 VAE，做普通潜变量及隔离秩三对照，再由 Hypit 交付完整六秒片。实际测量覆盖 **57 帧**高权重区域。输出和参考的区域 RGB 平均绝对误差中位数由母版的 **33.41** 降到 **4.85**。前车身、道路、后视镜、轮毂和驾驶员保护区 P95 分别为 **0.81、0.83、1.50、1.29、0.81**，原声音轨逐样本一致。后侧窗轮廓比上一版顺，渐入和整车多视角问题仍需验证。 [实际成片](evidence/registered-variant.mp4) · [三组同秒对照](evidence/comparison.jpg) · [实际回执](evidence/summary.json)

## 补足早段视角的实跑

用母版 **1.29 秒**的去车构图作第一张参考，已取得的 B 组银色快背图作第二张参考。在 ModelArts 实际调用原 H3 Ref2VA 四步生成，模型阶段 **16.521 秒**，本机到取图 **19.231 秒**。结果带有目标车的窄灯轮廓，车尾和后轮被裁出，前轮和车身也没有对上母版。该张图登记为早段几何准入未过，六秒派生仍保留此前报告的后段覆盖范围。 [实际输入与输出](evidence/early-reference/comparison.jpg) · [原 H3 作业回执](evidence/early-reference/receipt.json)

## 复跑与交接

在仓库根目录运行下列命令，输入使用同一 Hypit 尺寸规范下的冻结版母带。

```sh
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/replacement-model-registered/control.py --out .runtime/replacement-model-registered
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/replacement-wheel/scene.py --work .runtime/replacement-model-registered --controls .runtime/replacement-model-registered/controls.npz --name registered-body --frames 24 95 134 --crop 29 108 425 240 --strength 1.08 --detail .38
```

`same-time-guide.jpg` 是实际输入与引导同秒对照。`controls.npz` 包含整段 `guide` RGB、`matte` 局部写入权重、保护区、轮廓增减及两条逐列车顶边界。`control.json` 记录母版、参考图和模型回执的绑定以及逐帧范围。进入模型和成片后需要重新测量保护区和全段外观。
