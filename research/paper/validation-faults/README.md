# 林间换漆的技术判据故障检出试验

使用已通过十项技术检查的林间 9208 原 H3 钴蓝 Hypit 成片，冻结跟踪区域和原声。对四个副本分别注入漆色推进不足、短时色跳、玻璃与轮毂保护区偏色、漆面边界的窄带溢色。另保留原 Hypit 成片作正常对照。四个故障副本经 FFmpeg 真实 RGB 无损封装并重新解码，核对每个 RGB 样本和 PCM 哈希。制造已知故障是为了测判据的检出覆盖。新增原 H3、VAE 与 Hypit 作业均为 0 次。

| 条件 | 原十项通过数 | 原判据的响应 | 留出窄带 RGB MAE P95 |
| --- | ---: | --- | ---: |
| 实际正常片 | 10/10 | 通过 | 2.771/255 |
| 目标漆色推进不足 | 6/10 | 目标方向和色跳检查报警 | 2.771/255 |
| 短时色跳 | 8/10 | 两项色跳检查报警 | 2.771/255 |
| 玻璃和轮毂保护区偏色 | 9/10 | 保护区检查报警 | 2.771/255 |
| 漆面边界的窄带溢色 | 10/10 | 原规则放行 | 8.135/255 |

第一轮预设的窄带绝对门槛是 3 个 RGB 码值，正常片的全段窄带 P95 为 3.097，误报。第二轮把同一镜头的第 16–79 帧用于校准，取正常片这一段的窄带 P99 再加 1 个码值，门槛得到 4.677。其余第 80–143 帧统一留出，正常片的 2.771 低于门槛，窄带故障的 8.135 超过门槛。该结果补充了大范围均差会稀释小边界错误的证据，当前校准适用于同一镜头。自然出现的边缘错误、跨镜头误报率和独立人工评价另需数据。

[冻结注入协议](protocol.json) · [原判据逐项结果](results.json) · [第二轮校准协议](calibration.json) · [分时段读数](calibrated-results.json) · [曲线和同秒差图](fault-diagnostics.png)

## 复现

在根目录运行以下命令。需要 FFmpeg，素材路径及调色参考标量可从公开回执解析。

```sh
uv run --offline --python 3.12 --with numpy --with opencv-python --with pillow python -B research/paper/validation-faults/inject.py
uv run --offline --python 3.12 --with numpy --with opencv-python --with pillow python -B research/paper/validation-faults/analyze.py
```

百条归档的色闪余量使用 `python3 -B research/paper/validation-faults/cohort_margin.py` 复算。其余指标与实际文件保持固定，同时收紧门板和机盖的跨帧 P95 与峰值上限。收紧 0.10／0.50 个 8 位数字级，分别可过 93／74 条。 [余量及各档退回单](cohort-margin.json)
