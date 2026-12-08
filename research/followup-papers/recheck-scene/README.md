# 跨母版飞水时序与交付色彩基线

这轮在此前飞水开发母版之外，取已登记的**原 H3 #12107** 红车后侧跟拍湿路原片。先用原片、轮胎接地标记和既有前景遮罩冻结可见路面测区，再实际用 Hypit 导出同步和迟排 **26 帧（约 1.083 秒）**的六秒成片。同步和迟排臂使用同一当前帧轮位、光学层、遮挡、背景和原声。**本轮新增层为二维光学散射，新增原 H3、VAE、ModelArts 作业均为 0。** [原 H3 已存回执](../../../lienyu-h3-ad-workbench/r2/results/runs/rainy-layby-12107--base/receipt.json) · [出片前冻结协议](PROTOCOL.md) · [实际 Hypit 回执](delivery-receipt.json)

![同秒成片局部、首轮逐帧时序和两种交付基线的保护读数](cross-master-rain.png)

| 固定时段（各 11 帧） | 首轮同步／迟排 | 同输入基线补验同步／迟排 |
| --- | ---: | ---: |
| 原窗 51–61 | 1.634／0.0015 | 1.853／0 |
| 原窗 96–106 | 1.381／0.0018 | 1.623／0 |
| 后移窗 77–87 | 0.0004／1.441 | 0／1.669 |
| 后移窗 122–132 | 0.0009／1.294 | 0／1.460 |

统计量为每帧的可见路面测区内正亮度差均值，再在各窗取时间中位。亮度由解码 RGB 换算，单位是 8 位码值。四个窗的时序均通过，整个首轮仍因保护项超阈值而退回。首轮关闭层从原 AVC 直接进入 Hypit，两个变体通过 RGB 中间载体送入。从三个保护区逐帧算 RGB MAE 后取时间 P95，首轮两臂约为前景 **0.6437**、后胎接地 **0.4083**、顶部 **0.2505**，超过冻结门槛 **0.25**。出片前合成数组在保护区域的写入数为 **0**。 [首轮筛查与逐帧读数](results.json)

为确认超差的来源，保留两条变体的原文件，额外真实导出一条关闭层，使用与变体完全相同的 RGB 中间载体和 Hypit 配置。对这条新基线复读，前景 P95 同步 **0.000121**、迟排 **0.000112**，后胎接地及顶带均为 **0**，两个关闭层文件之间的 P95 是 **0.6437、0.4083、0.2505**。这与首轮的保护误差吻合，表明该素材中的输入色彩路径足以触发误报。同输入 RGB 基线下沿用原数值阈值，复算通过，**首轮按原基线的退回记录保留**。 [补验回执](matched-baseline-receipt.json) · [补验逐帧结果](matched-baseline-results.json)

所有成片均为 **384×256、24 fps、144 帧**，逐帧时间戳一致，原音解码并统一到 48 kHz PCM 后，每声道 **288,000 样本**逐样本一致。两条首轮变体的 Hypit 构建批用 **3.790 秒**，母版构建 **3.221 秒**，合成与输入编码 **1.852 秒**。补验关闭层构建 **3.355 秒**，同批重复的原 AVC 关闭层成片文件字节一致。上述耗时是本地工序账本。

这组结果验证第二个湿路镜头上受轮位与前景约束的二维飞水时序。原图上的新增效果较淡，图内差图标出了相对同输入关闭层超过 2 个亮度码值的像素。测量范围为可见道路中的二维散射变化。

## 完整视频

[原 H3 原片](evidence/original-h3.mp4) · [同步](evidence/registered.mp4) · [迟排 26 帧](evidence/delayed.mp4) · [首轮直接 AVC 基线](evidence/unchanged.mp4) · [补验同输入 RGB 基线](evidence/unchanged-matched.mp4)

## 公开复核

在仓库根目录运行。公开复核用公开 MP4、冻结区域和结果文件，无需 H3 权重、ModelArts 或运行目录。制图可用 `RAIN_PLOT_FONT` 指定本机的 CJK 字体路径。

```sh
uv run --locked --project research/followup-papers/reproduce python -B research/followup-papers/recheck-scene/run.py verify
uv run --locked --project research/followup-papers/reproduce python -B research/followup-papers/recheck-scene/run.py matched-verify
```

[源片冻结坐标与文件指纹](frozen-inputs.json) · [冻结测区](geometry.npz) · [实际导出及复算脚本](run.py) · [成片图表](plot.py)
