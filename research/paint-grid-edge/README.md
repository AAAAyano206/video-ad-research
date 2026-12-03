# 车漆分数边缘时序 A/B

只对 `variant-002/020/075/083` 做固定范围验证。A 组是已经发布的 CRF8
Hypit 成片；B 组保持原潜变量、原 VAE 解码和原运动，只从候选自身的相邻帧运输
色度，在冻结的门板/机盖软边缘内做保亮度修正，再以同一 CRF8 交给 Hypit。

原 H3 母版只以 `gray8` 读取来估计光流，并提供已经冻结的遮罩坐标。脚本不把母版、
灯光参考或对比组 RGB 混入 B 组。四条样片共用一组参数，不按颜色、订单或帧手调。

```bash
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless \
  python research/paint-grid-edge/run.py
```

若主臂没有正向信号，只允许再运行一个跟进臂。跟进臂把单次较强写入改成三次
稳定的 0.12 Jacobi 写入，并用无损 RGB 中间文件排除额外的 YUV420 量化：

```bash
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless \
  python research/paint-grid-edge/run.py --arm followup
```

结果放在 `.runtime/paint-grid-edge/<arm>/`；`summary.json` 记录原门槛下的严格
色彩通过数，`comparison.jpg` 为实际 Hypit 输出的同帧 A/B。

无损 RGB、零写入的本地 Hypit 对照用于分离纯转码漂移；它不是第三个调参臂：

```bash
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless \
  python research/paint-grid-edge/run.py --arm control
```
