# 跨母版轮毂运动验证

**本轮确认了哪些镜头具备独立的转动证据。** 选取九条有原 H3 捕获回执与原轮胎标注的完整六秒镜头，覆盖渡轮出口、电车站和玻璃街景。捕获回执中的检查点名称、母版视频指纹、标注和原请求逐条匹配。结果见 [预筛全表](evidence/source-observability.jpg) · [相邻帧原始结论](evidence/source-observability.json) · [四帧窗口原始记录](evidence/four-frame-observability.json)。

![九条独立候选的原轮辐与路面运动证据](evidence/source-observability.jpg)

## 怎样确认原轮辐真的转了

由两轮接地点附近的车体相对道路运动判方向，再在近侧后轮的同一环区提取方向。先用相邻帧，要求后轮可见至少 96 帧，路面有效运动至少 20 对，原轮辐有效运动至少 12 对，且两者共同可测至少 8 对、方向一致至少 75%。追加不重叠的四帧窗口试验，检查小于单帧可辨阈值的慢速变化。该试验要求两种线索分别至少 10 个窗口、共同可测至少 8 个窗口且同向至少 75%。

**九条均未达到转动前置门槛。** 最接近的电车站 23103 有 142 帧可看到后轮，但路面只有 4 对运动证据，轮辐只有 2 对，两种线索同向仅 1 对。玻璃街景 23104 有 8 对路面运动，轮辐为 0 对。切换到四帧累计后，九条共同可测窗口仍为 0。车身和背景的相对滑移可以帮助定位，运动方向仍需要原轮辐支持。

## 停车与运动的分流

保留海岸 027 和电车站 23101 作为同一规则的正反场景。海岸曾有路面约束的滚动引导，电车站原镜头只证明静止相位可对齐。复用原 H3 VAE 与隔离秩三的历史解码，所有输出由实际 Hypit 再出。测试中的故障对照沿用相同的贴合和灯光，只注入错误的轮辐时序，以区分转动核验和边界核验。海岸滚动方法实际复出 **8/8**，可辨转动的前轮 **55/55**、后轮 **33/33** 均与设计引导同向。角步长绝对误差中位数为 **0.707°、0.526°**，进入设计停车段后步长 P95 **0.470°、0.456°**。这些数值描述实际成片如何跟随引导。海岸原片前段在前后轮分别有 **27、25** 对可测的连续帧，均无达到门槛的原轮辐转动。 [海岸母版](../../../automotive-ad-offline-demo/media/wheels/master.mp4) · [海岸完整成片](evidence/coast-roll.mp4)

| 实际 Hypit 成片 | 通过情况 | 同秒可复核的变化 |
| --- | --- | --- |
| 海岸 027 滚动 | **8/8** | 前后轮可测运动方向均与设计引导一致。 |
| 海岸 027 人为停转 | **6/8** | 同向率降至前轮 **18.18%**、后轮 **0%**，两轮滚动均被拦截；遮挡、接地和停车门槛保持通过。 |
| 海岸 027 人为反转 | **6/8** | 两轮同向率均为 **0%**，两轮滚动均被拦截；其余六项通过。 |
| 电车站 23101 保持原相位 | **6/6** | **143/143 对**可判。相邻角步长 P95 **0.520°**，漂移 P95 **0.730°**。轮拱、胎壁、接地 P95 平均 RGB 误差分别为 **1.335、1.253、0.513**。 |
| 电车站 23101 人为强加转动 | **4/6** | 步长和漂移分别增至 **13.488°、35.303°**，均高于 **7°**，被拦截；其他四项通过。 |

五组输出均为 **576×384、24 fps、144 帧、6 秒**，母版 PCM 逐样本一致。累计 Hypit 构建壁钟 **160.935 秒**，按历史模型复用后本机实测登记。 [海岸负对照同秒图](evidence/coast-phase-controls.jpg) · [电车站负对照同秒图](evidence/tram-phase-controls.jpg) · [电车站母版](evidence/tram-master.mp4) · [电车站完整成片](evidence/tram-hold.mp4) · [原 H3 母版及修后同秒图](evidence/wheel-delivery-comparison.jpg) · [五组最终校验回执](evidence/hypit-motion-controls.json)

本轮新增文生视频、VAE 与 NPU 任务均为 0。继续研究跨母版滚动时，可优先选路面纹理充足、有加减速、两侧轮毂尺寸足够且原轮辐在连续帧可读的镜头。对于证据不足的输入，只接受中性相位的迁移结果，并在工作台注明其验证范围。

## 本地复跑

保留原 H3 源片归档和此前的轮毂模型、Hypit 回执，在工程根目录执行以下命令。所有复跑产物写入 `.runtime/transfer-validation/wheels/`。

```sh
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/transfer-validation/wheels/screen.py
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/transfer-validation/wheels/long_window.py
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/transfer-validation/wheels/controls.py
```
