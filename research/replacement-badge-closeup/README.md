# 原 H3 车标特写的内图配准

用真实原 H3 Ref2VA 生成 6 秒银色盾牌特写，再用该母版的单帧作输入，独立生成**青色底和银色斜线**的 H3 参考图。实验将参考图中的颜色和银线亮度细节配准到各帧盾牌内侧，保留母版上扫过车标的暖反光。目标图和母版均关联原 H3 的作业回执和 SHA-256。

- **跟踪范围**覆盖 144 帧。13 个放大关键帧实读盾牌外沿，其余 131 帧以边缘附近的往返光流细调，控制局部缩放和位移。
- **内图范围**逐帧保留至少 5.8 像素外沿安全距。高强度区随推镜从 2,366 像素增长到 12,232 像素。5.58 秒有 13,123 像素受图案替换影响。
- **反光和保护**以逐帧母版的亮度为基底，在明亮区域降低青色色度的写入。引导内部亮度第 95 百分位的时间序列相关系数为 0.99956。镀铬圈、机盖、机盖接缝和蒙版外在进入模型前的 RGB 检查均为 **0 改动像素**。

该试验验证一款自行设计的银线图案如何贴合原盾牌。同一车标换底色或简单内图具备用原镜头继续验证的条件。品牌文字、变形外框、细小透空图案和更复杂反射需要各自建立参考和验收指标。

实际成片由 ModelArts 上的原 H3 VAE 编解码、隔离秩三以及 Hypit 交付。**144 帧**均有清楚的徽记编辑区域，实际成片对参考的区域 RGB 均差中位数由母版的 **13.62** 降到 **2.84**。保护区逐帧 RGB 均差 P95 为镀铬外沿 **1.38**、机盖 **0.46**、接缝 **0.61**，原声逐样本一致。暖反光仍可从实片看见。 [原版六秒特写](evidence/source-master.mp4) · [替换图案六秒成片](evidence/badge-variant.mp4) · [实际同秒放大图](evidence/comparison.jpg) · [交付回执](evidence/summary.json)

## 复跑

将已核验的原 H3 参考图、母版及对应回执放在 `.runtime/replacement-badge-closeup/` 的 `source/` 和 `target/` 子目录。Hypit 母版准备回执需与 `--source` 对应。

```sh
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless \
  python research/replacement-badge-closeup/control.py --out .runtime/replacement-badge-closeup/control
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless \
  python research/replacement-wheel/scene.py --work .runtime/replacement-badge-closeup --controls .runtime/replacement-badge-closeup/control/controls.npz --master .runtime/replacement-badge-closeup/source/reference-native.mp4 --master-receipt .runtime/replacement-badge-closeup/source/master-receipt.json --name macro-teal-shield --frames 16 83 134 --crop 175 113 394 280 --strength 1.09 --detail .49
```

`same-time-guide.jpg` 含真实原 H3 参考，以及五组母版与引导的同秒全画面和局部放大。`control.json`、`verified.json` 和 `controls.npz` 分别提供来源与跟踪、导出前保护区核验，以及潜空间实验所需的 RGB、写入权重和保护蒙版。
