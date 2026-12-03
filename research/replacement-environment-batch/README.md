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
