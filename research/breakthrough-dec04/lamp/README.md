# 尾灯从一次点亮变为两次独立制动

同一条原 H3 六秒母版和同一套灯壳，重新安排两次制动事件。每次都同时影响灯芯、保险杠和路面，中间回到母版的位置灯亮度。

![真实 Hypit 输出的三处亮度曲线](evidence/lamp-timing-traces.jpg)

## 输入、处理与对照

1. 核对原 H3 母版、原成片、灯芯／车身／路面蒙版和交付前的已签名中间片。上一轮在 ModelArts 隔离 CPU 上用原 H3 VAE 两编两解，107 帧裁片得到 `1×24×32×12×16` 潜变量。隔离秩 3 投影限制写入，验明范围外潜变量未变，以及生产权重文件与常驻过程未变。
2. 按帧取已解码中间片减母版，得到带符号的 RGB 受光增量。以新旧制动强度之比，在已有灯光蒙版和原激活时窗内调整增量，倍率上限 1.28。中间七帧直接保留原位置灯。路面的可选纹理项由同帧母版局部明暗导出，并限制在灯芯、车身和保护区之外。新增 H3 文生视频、参考图和 VAE 任务均为 **0 次**。
3. 实际用 Hypit 导出。有两张负对照，原归档的一次点亮，以及重新导出的一次点亮，其整个时窗内的累计**指令值**与双次试验相同。另输出双次时序但无额外路面纹理的消融组。逐帧回读三处亮度、时轴、画面和母版声音。

## 实际导出结果

| 检查 | 实测 |
| --- | --- |
| 原10项门槛与新增3项时序门槛 | **10/10 与 3/3** |
| 每次全亮时三处均达门槛的帧数 | **19、23 帧** |
| 中间七帧相对原片的绝对亮度增量中位数，按灯芯、保险杠、路面排列 | 双段 **0.42、0.22、0.17**，累计指令匹配的单段对照 **13.19、6.68、6.30**，单位为 8 位亮度级 |
| 三处亮度与目标时序的相关系数 | **0.9973、0.9978、0.9930** |
| 原声、时钟与导出耗时 | 实际成片均为 **6 秒、24 fps、144 帧**，原声 PCM 逐样本一致。输入已备好时，两条双段组同一次 Hypit 构建耗时 **4.176 秒** |

本轮验证第一层原 H3 的潜空间结果可以随时序再用。后续 RGB 时序调制发生在解码之后。灯具外形、发光面积、道路反射角度和原机位沿用已验证中间件。这个实验覆盖同一车尾、同一镜头、同一灯壳和既有激活时窗。

- [母版](../../quality-round/light-lamp/evidence/taillamp/master.mp4) · [原归档一次制动](../../quality-round/light-lamp/evidence/taillamp/improved.mp4) · [双段制动成片](evidence/two-pulse.mp4)
- [累计指令匹配的单段对照](evidence/equal-command-single-pulse.mp4) · [仅调双段时序成片](evidence/timing-only.mp4) · [原片、原节奏与新节奏同刻局部放大](evidence/lamp-compare.jpg)
- [完整回执与逐帧数值](evidence/metrics.json) · [等指令对照回执](evidence/timing-control.json) · [原 ModelArts 两编两解溯源](../../quality-round/light-lamp/evidence/taillamp/summary.json)

复算需要已经归档在 `.runtime/quality-round/light-lamp/lamp-v3` 中的交付前中间片和控制张量，及本工程既有 Hypit、FFmpeg 环境。先运行 `retime.py`，再运行 `retime_ablation.py`。成片、读数和历史模型收据均可单独回看。

```sh
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/breakthrough-dec04/lamp/retime.py
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/breakthrough-dec04/lamp/retime_ablation.py
```
