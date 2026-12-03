# 让新远景连续变化

此前的真实成片用一张归档有轨电车静帧做远景。为了让画面里的远景自身也有时间变化，这轮把**三个不同的原 H3 归档视频片段**分别配准到同一条六秒海岸母版上。原视频、车身标注、ModelArts 任务标识及原 H3 checkpoint 都按回执校验。各个供体使用其不含原车的上部画面，车辆间隔的标注安全边距最小 **4.663 像素**。

| 同母版试验 | 真正使用的原 H3 供体帧 | 原 H3 供体相邻帧中光流达门槛 |
| --- | ---: | ---: |
| 有轨电车远景 | 46 | 45 / 45 |
| 玻璃廊柱远景 | 55 | 54 / 54 |
| 渡轮舷窗远景 | 71 | 70 / 70 |

逐帧用前后双向一致的光流估计供体原运镜，部分抵消水平运动，再让供体随母版的远景移动。轮廓线以下及原车保持原像素。三个引导都覆盖 **144 帧**。设备无新增推理，当前结果处于原 H3 VAE 和 Hypit 之前。

**修掉护栏顶的旧海水带。** 初版按人工保守线保留了护栏，但把紧邻护栏的部分蓝色海水一起保留。修正从母版自己的亮度与蓝色边缘重新估计切线，略留安全边距，避开车身并按画面不同阶段渐入。在渡轮样本的固定护栏邻接带内，仍近似等于原海水像素的统计从 **491,643 降到 257,266**。2.25 秒以后的同口径从 **269,825 降到 88,156**。该数值量的是**引导中近切线残留的原蓝色像素**。开头仍有残留，近道路、车窗和车漆反光仍沿用母版；远景当前也只补偿平面水平运动，真实的多层透视仍待核验。

**远景重定时**　最早直接重复相邻的原 H3 帧，会让渡轮远景有 **73/143** 对相邻帧复用同一张供体。改用受限双向光流插帧后，三种供体相邻完全重复均为 **0/143**，渡轮远景插帧前后的相邻 RGB 平均变化 P95 由 **11.34 降至 6.36**。这些读数来自配准前的供体帧序列，摄像机轨迹和实际成片时间连续性仍需在交付视频中核对。[三类光流重定时数据](evidence/retiming.json)

[护栏前后同秒图](evidence/ferry-barrier.jpg) · [残留统计](evidence/ferry-barrier.json) · [三个原 H3 供体与指纹](evidence/donors.json)

## 复跑

```sh
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/replacement-environment-batch/prepare.py --out .runtime/replacement-environment-batch
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/replacement-environment-batch/prepare.py --out .runtime/replacement-environment-batch/refined --refine-barrier
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/replacement-environment-batch/compare_barrier.py --work .runtime/replacement-environment-batch --out research/replacement-environment-batch/evidence
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/replacement-environment-batch/prepare.py --out .runtime/replacement-environment-batch/flow --refine-barrier --interpolate-donor-motion
```

可把精修的 `flow/ferry/controls.npz` 交给现有的 [VAE 与 Hypit 样片入口](../replacement-wheel/scene.py) 跑第一条多帧环境成片。三个试验使用同一母版和同一个遮挡规则。设计引导用于判别是否值得继续派生和逐条审看。

## 渡轮远景的实际交付

用插帧后的渡轮引导实际运行原 H3 VAE、隔离秩三和 Hypit。**144 帧、6 秒**，端到端本机记录 **77.404 秒**，原声逐样本精确。远景区域对引导的 RGB 均差帧中位数从 **46.40 降为 4.01**。原车、路面护栏保护区的成片 RGB 均差 P95 各为 **1.327、0.906/255**。开头可见少量旧蓝边，车窗、漆面反光仍是海岸母版。船体作为远景平面，本轮照片证据没有核实新场地的多层深度转换或新的环境光。 [完整六秒](evidence/ferry-motion.mp4) · [实际同秒图](evidence/actual-comparison.jpg) · [完整作业回执](evidence/actual-delivery.json)

## 远景颜色怎样进入车窗和车漆

实际渡轮成片保留了海岸母版的玻璃和反光。做了两种模型前引导，用原 H3 船体像素和同一帧原海岸像素估计色偏，仅写入车窗和车漆肩线里已有的蓝色反光。明确保护驾驶员、灯具、车轮及路面，继续用母版的亮暗和高频纹理。

用高处远景平均颜色时，玻璃反光核心每帧 RGB 平均变化的中位数只有 **0.825/255**。改用护栏上方、露出的低处远景取样，实际同口径 **8.652/255**，车漆核心由 **0.264 增至 3.139/255**，每帧约 **6,063** 个表面像素的颜色发生变化。源驾驶员、灯具、路面和车外各有 **0 个像素改动**。它说明把环境采样放到实际反光可能看到的高度更能解释原车遗留的海蓝色。这一步还是模型输入引导，没有恢复船窗倒影、入射能量或重建原阴影。 [实际引导同秒对照](evidence/surface-response.jpg) · [两种取样回执](evidence/surface-response.json)

**两种反光方案已实际导出。** 新表面引导也在 ModelArts 真实执行原 H3 VAE、隔离秩三，由 Hypit 导出原声 144 帧。与只换远景的实际成片相比，在新增反光目标区域，对新引导的 RGB 均差中位数从 **5.690 降到 3.226**。新版本灯具与驾驶员保护区域的成片 P95 分别 **1.557、1.300/255**，本次墙钟 **78.924 秒**。车窗及肩线的冷蓝略减，实际船窗倒影、入射方向和阴影几何仍不完整。 [实际同秒修前后](evidence/surface-actual-comparison.jpg) · [真实新成片](evidence/ferry-surface.mp4) · [实际回执](evidence/surface-actual.json)
