# 同一母版的轮毂替换

在原银灰六秒镜头上，将前后可见轮毂从密细辐换成原创的五组分叉轮辐。两路视频保持相同的运镜和原声音轨。原 H3 VAE 在 ModelArts 分别编码母版和参考，隔离秩三干预作用于解码入口，Hypit 完整交付母版对照和替换片。

[原片](evidence/source-master.mp4) · [同画幅母版](evidence/comparison-master.mp4) · [Hypit 替换成片](evidence/wheel-replacement.mp4) · [实测回执](evidence/summary.json)

![三个同秒的全景及局部放大](evidence/same-time-wheel.jpg)

## 怎么让轮毂随车走

从每只轮毂的 23 个母版关键帧拟合轮面投影，再连续插值到 144 帧。遮罩限制在轮面内部，避开轮胎肩部、轮拱和估计接地点。利用原片路面特征估计滚动量，制作连续减速的相位曲线，2.75 秒开始锁定相位。前段由图像测量约束，整条滚动曲线含投影误差和拟合假设。原片部分时段的轮辐纹理不随路面相对移动转动，暂无可标定的实际车速或转速。

[轮面跟踪与保护区](evidence/geometry-audit.jpg) · [路面证据和相位曲线](evidence/road-motion.jpg) · [成片七个连续原帧](evidence/wheel-motion.jpg)

## 原 H3、隔离权重与 Hypit 分别做什么

1. 按同一母版的运动绘制目标轮面引导，透视投影随原轮心移动。胎面、车体及路面继续沿用母版。
2. 原 H3 VAE 用同样条件编码原片及参考，把潜变量差写进轮面范围。隔离的秩三投影收敛轮面边缘的变化，留出格激活误差从 0.01150 降至 0.01130，生产权重保持原样。
3. 复解码取得轮面差异，保留原 H3 的较宽光泽和变化。纯 VAE 对照会残留旧细辐，最终用参考补回编码丢失的细轮辐，融合系数 0.84 作用在缺失的高频差值上。
4. Hypit 实际构建两次，共执行六个本地操作。原声 PCM 与源片逐样本一致，新增文生视频和外部 Hypit 调用均为零。

## 实际验收

| 项目 | 交付文件实测 |
| --- | --- |
| 画面时钟 | 576×384、24 fps、144 帧、6 秒 |
| 前轮／后轮旋转 | 可辨的 52/52、33/33 个移动间隔与参考同向，角度差中位数 0.67°、0.57° |
| 前／后轮拱 | 逐帧 RGB 均差 P95 为 1.53、1.61，覆盖可测的 135、121 帧 |
| 前／后接地邻域 | 两轮各测 144 帧，逐帧 RGB 均差 P95 为 1.30、1.37 |
| 轮面外 | 逐帧 RGB 均差 P95 为 0.76 |

本次是已有轮胎和车身上替换轮面。五组轮辐存在 72° 周期歧义，远处后轮的少量像素和不可辨时段单独排除。晚段高倍放大时，刹车盘的细碎纹理仍比原片平滑。下一次迁移需要有明确滚动的原片、可校准的地面轨迹和轮面实物对照。

## 复跑

从仓库根目录运行。先将冻结母版置于原运行路径 `.runtime/fresh100/sources/master.mp4`，其 SHA-256 可从回执核对。以下命令使用本项目的原 H3 ModelArts 工位和 Hypit 环境。

```sh
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/replacement-wheel/geometry.py --source .runtime/fresh100/sources/master.mp4 --out .runtime/replacement-wheel/geometry
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/replacement-wheel/motion.py --source .runtime/fresh100/sources/master.mp4 --poses .runtime/replacement-wheel/geometry/poses.json --phase-model approach-and-brake --out .runtime/replacement-wheel/motion-smoothed.json
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/replacement-wheel/run.py --work .runtime/replacement-wheel/refined --wheel --poses .runtime/replacement-wheel/geometry/poses.json --mattes .runtime/replacement-wheel/geometry/rim-mattes.npz --motion .runtime/replacement-wheel/motion-smoothed.json --detail 0.84
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/replacement-wheel/run.py --work .runtime/replacement-wheel/refined --publish-source .runtime/replacement-wheel/refined/rim-detail.mp4
```

使用 [复核脚本](review.py) 对两个实际交付文件复验轮辐、轮拱、接地和原声。要复现相位指标，将同一轮生成的 `guide.mp4`、轮面参数和遮罩一起交给该脚本。
