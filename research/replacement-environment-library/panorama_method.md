# 实景全景远景引导

同一条六秒海岸母版，使用实景 360° 全景替换护栏外的远处画面。原片相邻帧测得的横向相机漂移用于投影，远景随镜头移动。天空亮度和色彩使用同一组固定增益，护栏和车辆遮罩逐帧从原母版获取。

首批 **17 个地点**用于核验可行性。独立复核确认完整引导每条 144 帧的受保护车身和道路像素均无变化，预览原声音频逐样本一致。136 对预览的同秒样本复算中，最相近一对仍有 **35.75%** 的远景采样像素达到平均 RGB 差超过 16 的标准。[首批同秒图](panorama_preview_grid.jpg) [首批回执](panorama_evidence.json)

批量扩展到 **100 个有地理坐标的实景地点和 100 条完整引导**。同一地点的不同角度只保留一条，最近的一对相距 **1.085 公里**。这 100 条都通过受保护像素和原声复核，并在 **0.33、3.00、5.58 秒**逐条看过引导的关键画面。4,950 个两两对比中有 **6 对**低于所设的 **10%** 画面差异观察线。地点来源真实且可区分，这些组的取景依然相近，需要结合可见地物或实跑对照选样。[100 个取景](panorama_bulk_preview_grid.jpg) [批量回执](panorama_bulk_evidence.json) [人工检查说明](panorama_bulk_manual.md)

另外准备 **8 条候补引导**，包含河港斜拉桥、都市天际线、古城穹顶、红瓦镇和海滨。按 **0.33、1.50、3.00 秒**分别与 6 对易混的 7 条原引导比较，三帧最小差异面积仍达 **37.55%**。候补之间最接近的早段差异面积为 **30.68%**。候补都通过 144 帧保护像素和原声独立复核，原 100 条保留各自登记的取景与源哈希。[候补同秒图](panorama_supplement_preview.jpg) [候补出处与相似性](panorama_supplement_evidence.json)

首批挑选山脉、帆船港、城市河湾、草坡与农田作为实跑候选。阴天林山湖泊在原车上仍然可见晴天高光，作为跨光照难例。此方案保留原护栏内的路面和原车光学外观，适合远处背景。需要显著近景视差的场景另行判断。

数据来自 [Poly Haven](https://polyhaven.com/our-api)。下载文件逐条核对官方 MD5，与本机 SHA-256 共同登记。公开目录本次返回 1,000 个资产，按可定位、日间、自然光和开阔天空筛选，并按 900 米地理近邻去重复后有 **149 个预筛地点**，仍要逐条筛取景和照明。[素材授权](https://polyhaven.com/license)

```sh
uv run --offline --python 3.12 --with numpy --with opencv-python --with pillow \
  python research/replacement-environment-library/panorama_controls.py \
  --prepare research/replacement-environment-library/panorama_recipes.json
uv run --offline --python 3.12 --with numpy --with opencv-python --with pillow \
  python research/replacement-environment-library/panorama_audit.py
uv run --offline --python 3.12 --with numpy --with opencv-python --with pillow \
  python research/replacement-environment-library/panorama_audit.py \
  --recipe research/replacement-environment-library/panorama_bulk_recipes.json \
  --picture research/replacement-environment-library/panorama_bulk_preview_grid.jpg \
  --result research/replacement-environment-library/panorama_bulk_evidence.json \
  --require-geographic
uv run --offline --python 3.12 --with numpy --with opencv-python --with pillow \
  python research/replacement-environment-library/panorama_compare_supplement.py
```

原素材和控制文件缓存在 `.runtime/replacement-environment-library/panoramas/`。当前报告仅登记真实来源和 CPU 引导。ModelArts 编解码、实际成片及其音轨质量按另行导出的逐条回执计数。
