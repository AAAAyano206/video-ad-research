# 同一母版的远景分层

本轮把海岸远景换成有轨电车线路旁的天空、列车顶部和接触网。远景取自归档的原 H3 FL2VA INT8 作业，使用第 110 帧的第 0–62 行。从归档车身标注确认原红车最靠上的位置在第 67.5 行以后。归档源片、车身标注、原 H3 作业 ID 和 checkpoint 都在构造时核验。

母版每个关键时刻人工标记护栏顶或山坡与道路的交界线，插值后再留 4 像素安全边距。远景按遮挡边界对齐，并根据母版原天空的中值光流缓慢移动。143 次相邻帧检测中，有 140 次保留至少五个核验过的特征点。为了保持一张远景图的采样覆盖，画面中的应用范围压缩到左右各 29 像素。远景亮度按统一幅度略作偏暖调整。

RGB 引导的 **144 帧**均有可见环境变化，每帧改动像素中位数 **89,166**。逐像素核对，母版车辆及反射、护栏、路面与阴影区域和蒙版外均为 **0 改动像素**。实际由 ModelArts 原 H3 VAE、隔离秩三与 Hypit 交付。远景引导区的逐帧 RGB 均差中位数由母版对引导的 **31.41** 降到成片对引导的 **2.89**。车辆、路面和阴影、护栏的保护区 P95 分别为 **1.31、0.87、0.89**，原声逐样本一致。 [六秒成片](evidence/environment-variant.mp4) · [同秒对照](evidence/comparison.jpg) · [实际回执](evidence/summary.json)

列车和接触网取自一张静态远景。摄像机运动用上述有限范围近似对齐。护栏顶保留了母版的细蓝边，原车的玻璃及漆面反射仍对应母版的海边光线。若要把远景换成可信的整镜头场景，需继续加入多帧远景、深度分层和与新场景匹配的局部反射。

## 运行与证据

```sh
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/replacement-environment/control.py --out .runtime/replacement-environment/control
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/replacement-wheel/scene.py --work .runtime/replacement-environment --controls .runtime/replacement-environment/control/controls.npz --name distant-depot --frames 6 50 95 134 --crop 0 0 576 210 --strength 1.07 --detail .32
```

运行目录下的 `same-time-guide.jpg` 是原始供体以及五个时刻的母版与远景引导对照。`controls.npz` 提供 RGB 画面、局部权重和可供下游强校验的保护蒙版。`control.json` 保存素材验证信息、控制文件哈希和逐帧对齐信息。
