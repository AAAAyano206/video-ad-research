# 静态图像供色视频开发试验

## 要回答的问题

在原生 H3-Image 服务尚不能复放的情况下，先验证一个成本较低、边界清楚的次要路径：把归档包中的蓝车图 `phase1_1_l49_s1_g15.png` **仅作为颜色供体**，是否能通过现有 R2 迁色器和冻结的源片补标蒙版生成视频结果。

本试验固定使用已揭盲的首个展厅诊断样本 `concrete-studio-12102`。它不是正式留出测试，不调用图像或视频模型，不进行视频隐藏状态注入，也不复测归档中的“96%”图像指标。

## 固定输入和方法

- 归档：工程根目录下的 `.research-archive/collaborator-inputs/h3_phase1_1_96pct_reproduction_v2.tar.gz`，SHA-256 为 `7b82d7b5990e3c1023eee8e7442635eeab5e124acc41b0579db9a337d88eb69c`。
- 图像供体：包内 `figures/phase1_1_l49_s1_g15.png`，SHA-256 为 `2c9df5da07a1a5e11ed44ea97ab7c422b218b3ba2342c7936a13f40955e66327`。
- 取色区：1024×1024 图像上的固定后侧围漆面多边形 `[(720,430),(780,420),(790,460),(750,485),(715,475)]`。该区域位于后轮上方、车内开口之后、尾灯左侧，并避开白色高光。
- 取色口径：在固定 ROI 内保留 HSV 饱和度至少 66、明度至少 24 的像素，沿用 R2 的饱和度平方加权色相直方图和 ±7 色相支持窗口。
- 视频区域：直接复用 `12102--annotated/masks.npz` 中冻结的源片补标漆面和保护蒙版；不重新检测、不扩张蒙版。
- 输出：图像供色色相与归档视频色相分别通过同一个 R2 `render` 实现、相同源视频、相同蒙版和相同编码参数生成 candidate 与 matching control。

## 实测结果

固定图像 ROI 得到的 OpenCV HSV 色相为 **108**，归档 R2 视频供色色相也是 **108**，色相差为 **0**，两者在本试验口径下完全相同。

因此，这条便宜路径在 `12102` 上不是一个新颜色变体，而是对已有色板的静态图像复现。candidate 和本轮 matching control 的覆盖、编码前改动量、解码画面及文件 SHA-256 均相同。candidate 与 11 月生成的原归档视频使用了不同版本的历史编码环境，二者不是 matching-codec 对照；直接解码比较的平均绝对通道差为 1.819/255、最大差为 36，不能把这项差异归因于图像色板。结论以本轮相同渲染器和编码参数生成的 control 为准。源片、原归档、candidate 和 control 的压缩音频载荷 SHA-256 完全相同；当前运行环境中的解码 PCM 哈希也一致。编码前没有漆面蒙版外或受保护区域内的改动。

这一结果的意义是：归档静态蓝车图可以作为现有视频迁色器的离线色板输入，且本例没有引入额外颜色漂移。它不能证明图像隐藏方向可直接注入视频模型，也不能说明图像试验的 96% 改善在视频上复现。

## 复现和产物

需要 FFmpeg，以及可安装 PyAV、OpenCV 和 NumPy 的 Python 环境。下面是一个可移植的独立环境示例；NumPy 固定在 2.0 以下，以避开部分 macOS Accelerate 版本对大批量 `float32` 矩阵乘法产生的伪警告：

```bash
python3 -m venv .image-palette-venv
.image-palette-venv/bin/python -m pip install \
  'numpy>=1.26,<2' 'opencv-python-headless==4.10.0.84' 'av>=15,<16'
.image-palette-venv/bin/python \
  lienyu-h3-ad-workbench/paint-qualification/image-palette-pilot/run.py
```

产物包括：

- `results/image-palette-video.mp4`：静态图像供色结果；
- `results/codec-matched-archived-hue-control.mp4`：归档视频色相的匹配编码对照；
- `results/triptych.jpg`：供体固定 ROI、原历史编码视频帧和图像供色结果；原归档帧用于肉眼参考，不是 matching-codec 指标对照；
- `results/receipt.json`：输入哈希、ROI、色相、覆盖、音频和逐像素对比记录。

## 证据边界和下一步

当前只有一个已揭盲历史样本，而且两种供体恰好得到相同色相，因此本轮只能证明“离线图像色板接入路径成立且本例无漂移”。若要判断图像供体是否能扩展视频配色，应预先固定多个不同图像色板，在新的开发样本上检查色相距离、材质保持和时序稳定；正式通过率仍需独立的新样本盲评。
