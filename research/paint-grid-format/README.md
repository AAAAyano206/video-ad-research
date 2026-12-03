# 交付中间格式对换漆时序测量的影响

**在严格色度已通过 80/100 的批次上，固定原 H3 画面，只把剩下 20 条的中间文件改为无损 RGB。** 两组送入 Hypit 前都将输入转换为 24 位 RGB，逐字节核对 **2,880 帧**全部一致。每条保持该订单已经使用的 Hypit 档位，包括 015 的 CRF 1。沿用同一母版、原声音轨与严格门槛，未新增 ModelArts 作业。

| 条目 | 变化 | 固定门槛 |
| --- | --- | --- |
| 宝石红暖阳 002 | 门板峰值 **9.853 → 9.034** | **9.658** |
| 宝石红明亮薄云 005 | 门板峰值 **10.111 → 9.613** | **9.658** |
| 翡翠绿澄透日光 030 | 门板峰值 **10.432 → 9.309**，跨时点 P95 **8.996 → 8.489** | 峰值 **9.658**，P95 **8.686** |
| 海松青明亮薄云 075 | 门板峰值 **14.144 → 12.925**，P95 **10.545 → 11.022** | 峰值 **9.658**，P95 **8.760** |

**20 条里只有 3 条同时通过主技术与严格色度筛查。** 010、020、075、090 的主技术对照出现新增告警，保留原有成片。072 等其他样片也仍需下一轮排查。这个实验能证明中间格式与最终编码影响指标。车漆、几何和原始时序像素保持不变，画面修复与真实感另行判断。 [对照与逐帧校验数据](evidence/summary.json) · [实际输出的同秒对照图](evidence/same-frame-format-comparison.jpg)

## 百条复核

只选用 002、005、030 的新输出，重建受影响的 Hypit 构建组，并复用其他已经完成的构建。97 条沿用视频与上轮 80/100 的混合版本字节一致，新增三条均与已复核的单条试验字节一致。全批同门槛复核达到 **严格色度 83/100、主技术 100/100、配对差异 900/900**，原合格订单无回退，**仍有 17 条**待查。全批成片体积约增加 **0.16%**，这三个无损中间文件相对各自原中间文件增至 **8.43–8.64 倍**。 [全批复核摘要](evidence/mixed-summary.json)

## 复现

输入为原百条 H3 画面和上一轮 80/100 Hypit 批次。试验输出另存 `.runtime/paint-grid-format/`。

```sh
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/paint-grid-format/run.py
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/paint-grid-format/report.py
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/paint-grid-format/mixed.py
```
