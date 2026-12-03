# 百条车漆交付的编码复核

**固定已经交付的原 H3 VAE 画面，只改 Hypit 出片的编码档位。** 原百条批次严格色度压测为 75/100，25 条未通过。其中 015 已是 CRF 1，另有 24 条使用 CRF 8。本轮用相同的输入字节、同一条母版的解码画面、同一份 AAC 音频和冻结的验收门槛，把这 24 条实际重导为 CRF 1。三条已通过的样片用于回归对照。ModelArts 和生产权重保持原状，本轮没有新增 VAE 或文生视频作业。

## 实际对照

| 组别 | 原 CRF 8 准入 | CRF 1 准入 | 结果 |
| --- | ---: | ---: | --- |
| 先导六条失败片 | 0/6 | 3/6 | 012、014、071 通过 |
| 其余十八条失败片 | 0/18 | 2/18 | 009、081 通过 |
| 原已通过的三条对照 | 3/3 | 2/3 | 016 的门板失败 |

**24 条原 CRF 8 失败片中恢复 5 条，19 条仍需返工。** 另有原已用 CRF 1 的 015 仍需返工。被测样片 CRF 1 文件大小相对原档的中位数约 **2.08 倍**，适合按实际筛查选择。 [逐条回执与视频指纹](evidence/summary.json)

- **适合换档的例子。** 熔岩橙自然日光 081 的门板色向峰值由 **9.808 降至 8.313**，通过原门槛 **9.658**。
- **换档依然失败的例子。** 海松青明亮薄云 075 的门板峰值由 **14.144 降至 12.919**，仍高于 **9.658**，门板跨帧 P95 还小幅上升。该片值得回到运动配准与颜料时序查根因。
- **高保真档也会引出告警。** 原合格钴蓝柔和漫射 016 的门板峰值由 **9.356 升至 9.932**，超过 **9.658**。宝石红暖阳 002 的门板通过后，机盖峰值升到 **11.104**，超过 **10.920**。整批统一换档会带来损失。

[同一时刻的实际局部画面对照](evidence/recorded-crop-comparison.jpg) · [三个峰值前后相邻画面](evidence/recorded-continuity.jpg)

**指标是什么。** 在随车跟踪的门板、机盖区域，测连续三帧沿色板方向的颜色二阶变化。表中峰值是每档的全片区域最大值，可能出现在不同帧。图中左右两张显示同一帧的实际像素。自动门槛用于定位潜在颜色跳变，商业交付仍需独立整片审看。

## 百条混合档实测

只对 009、012、014、071、081 五条采用已验证的 CRF 1。保留 12 个原 Hypit 构建，受影响三个组与一个新高保真组实际重新构建。95 条沿用视频与原发布版字节一致，5 条修复视频与已核验的 CRF 1 试验输出字节一致。按同一门槛测完整 100 条，**严格色度压测从 75/100 到 80/100，原已通过的样片无回退。主技术筛查 100/100，900/900 组配对差异检查通过。** 百条 MP4 总体积增加 **5.40%**，20 条严格压测仍未通过。 [全批回执摘要](evidence/mixed-summary.json)

选择性编码保住原来的 75 条并恢复了五条。剩下 20 条的下一轮应回到随车配准或颜料随时间的稳定性，特别留意前半秒车门采样范围和三到四秒间机盖亮暗边缘。相邻帧图可用于定位，完整运动和真实感仍需独立整片审看。

## 复现

从仓库根目录执行以下命令。输入是已冻结的最终百条 H3 画面与 Hypit 交付回执。试验视频和完整验收落在 `.runtime/paint-grid-fidelity/`，现有发行包不变。

```sh
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/paint-grid-fidelity/run.py
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/paint-grid-fidelity/run.py --remaining
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/paint-grid-fidelity/run.py --controls
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/paint-grid-fidelity/report.py
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless python research/paint-grid-fidelity/mixed.py
```
