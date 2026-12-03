# 固定侧视的完整换型控制

用一条原 H3 果园双门跑车做母版，选择原 H3 固定机位试车场红色四门轿车的第 126 帧作真实供体。画面中的车门、车顶、保险杠、灯组和整车轮廓来自这一供体。原片轮心和胎底接地点在 9 个时刻人工读点，并在其间插值。把四门轿车按胎底两点进行相似配准，保留母版轮心内圈的真实运动和原接地暗影。解遮挡只作用于露出的窄边，整车外和受保护路面沿用母版像素。

**144 帧控制通过本轮 CPU 门槛。** 不参与拟合的轮心误差，按每帧两轮的最差值统计，中位 **2.653**、最大 **5.604 像素**。新车顶比原车的最高点高 **9 像素**（中位）。保回因较暗而被原分割误纳的接地影后，原车露出区最大 **2.394%**，最大局部复原半宽 **5.794 像素**，低于预设的 **6 像素**。遮罩外像素完全相同，144 帧预览的双声道 PCM 与原片一致。

源片存在可见彩光，预览中的背景沿用源片。轮心检查以人工读点为基准，未覆盖大幅转弯和遮挡。这项记录只包括控制准备与本机预览。原 H3 VAE、隔离权重及 Hypit 通过单独执行和验收后登记。

在仓库根目录执行。预览图为 `station-control-comparison.jpg`，位于默认输出目录。

```sh
uv run --offline --python 3.12 --with numpy --with opencv-python --with Pillow \
  python research/replacement-model-multiview/station_model.py
```

研究工位满足原项目余量后，使用已生成的 `controls.npz` 和 `master-receipt.json`。

```sh
uv run --offline --python 3.12 --with numpy --with opencv-python --with Pillow \
  python research/replacement-wheel/scene.py \
  --work .runtime/remaining-delivery/station-model/actual \
  --controls .runtime/remaining-delivery/station-model/shadow-preserved/controls.npz \
  --master lienyu-h3-localized-edit/results/runs/holdout--vehicle.body_class--orchard-lane--seed-9223--T0/video.mp4 \
  --master-receipt .runtime/remaining-delivery/station-model/shadow-preserved/master-receipt.json \
  --name orchard-four-door --frames 0 36 72 108 143 --crop 25 120 554 332 --strength 1.12 --detail .30
```

## 实际出片和修复边界

同一整车控制已由原 H3 VAE 编解码、隔离秩三和 Hypit 实际导出。144 帧有效编辑区内，原母版到控制图的逐帧 RGB 均差中位数 **41.95/255**，成片到控制图降至 **7.74/255**。受保护路面的逐帧均差 P95 为 **0.664/255**，遮罩外为 **1.029/255**，PCM 原声逐样本一致。可见前后两扇门、较高车顶、不同的灯和尾部外形。已运行的是这组宽侧视配对，未扩批到不同视角。

原 H3 母版中 0.75、1.50、3.00 和 4.50 秒等位置有明显短时彩光。对已经导出的实片只在原母版中检测出的彩光区域恢复颜色，背景恢复使用同镜头附近清洁帧，树线和路面各自配准，并排除参考帧的车辆像素。CPU 候选在 **62/144 帧**找到受支持的修复区域，相对配准参考的 RGB 均差由 **51.808 降至 17.492/255**，遮罩外在重编码前 **0** 像素变化，预览原声逐样本一致。**1.50 秒路面仍偏亮，4.50 秒仍见轻微绿边。** 百条交付和商用品质均待独立验收。

```sh
uv run --offline --python 3.12 --with numpy --with opencv-python --with Pillow \
  python research/replacement-model-multiview/station_flare_recovery.py \
  --out .runtime/remaining-delivery/station-model/flare-recovery-v4
```
