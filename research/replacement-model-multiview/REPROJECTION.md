# 同一辆四门轿车的 144 帧重投影

当前有一张通过局部试验的原 H3 四门轿车参考图，来自母版第 31 帧附近。它已生成 **25 帧 CPU 外观引导，覆盖第 24–48 帧**。短片保持了原近侧轮毂与轮胎接地像素，车身替换后露出的区域中，已从相邻原片找回 **60.786%** 的真实场景像素，整车边缘、阴影及补底还需要单独验收。

较早的 f134 参考裁掉车尾和后轮。将白模水平留边增到 **81 px** 后在原 H3 Ref2VA 实跑，端到端 **20.231 秒**，整车与双轮入画。但对已冻结的白模，实际近侧双轮的投影间距短 **23.501%**，轮轴偏 **6.094°**，注册后独立检查两轮接地的误差 **8.935、6.957 px**，均超过 **5 px** 门槛。新参考继续排除在整车重投影之外。[实际图与白模对照](evidence/late-neutral-actual/late-neutral-actual.jpg) · [人工测点和原 H3 回执](evidence/late-neutral-actual/late-neutral-actual.json)

同白模、同 H3 模型和种子，把整车外观参考改成侧窗、格栅、灯和漆面四个局部，同时限定提示里的图像用途。实际参考调用 **19.153 秒**。投影间距差缩至 **10.518%**，两轮接地误差 **4.433、4.759 px**，通过接地门槛。车头仍差 **37.733 px**，高于 **12 px** 门槛，且格栅和保险杠外观发生改变，整车仍未达标。下一阶段需要同时约束两轮接地、整车轮廓和可识别的前脸特征。当前差异来自图和文字用途一起调整的实跑。[两次实际参考同一白模对照](evidence/late-appearance-only/late-appearance-only-actual.jpg) · [原 H3 回执与实测](evidence/late-appearance-only/late-appearance-only-actual.json)

在 **2.25 秒**实跑原 H3，端到端 **20.173 秒**。整车入画，轮轴、轮距和前后轮接地稳定，前保险杠留出偏差 **25.613 px**。按人工标注误差做 **729** 次位置枚举，最低仍 **15.885 px**，超过 **12 px** 门槛。仅在前轮前方做 CPU 限定形变，车头与白模交集指标 **68.2%→85.0%**，其代价是局部压缩约 **35%**。独立留出的灯缘误差 **3.39→8.45 px**，下进气口一处仍差 **17.04 px**。外观需要能覆盖对应角度的真实前脸参考，当前只保留侧身诊断。未进入后续 VAE 或 Hypit。[实际 f54 同秒标注](evidence/extra-angle-f054-actual/f054-actual-review.jpg) · [前脸局部形变的负结果](evidence/extra-angle-f054-reprojection/f054-nose-reprojection.jpg)

| 参考图 | 母版时间 | 校正轨迹上的几何兼容区间 | 当前外观证据 |
| --- | ---: | ---: | --- |
| f8 | 0.333 秒 | 0–23 | 白模与外观输入已准备 |
| f31 | 1.292 秒 | 24–48 | 原 H3 真实图片和 25 帧 CPU 引导 |
| f54 | 2.250 秒 | 38–80 | 原 H3 实图双轮过关，前杠独立验收未过 |
| f134 | 5.583 秒 | 81–143 | 新实图完整入画，双轮间距与接地点未过 |

轨迹使用 24 fps、576×384 和原 6 秒母版。开场轮轴校正只影响部分早期帧，四个参考机位固定。角差 ≤5°、参考投影面积 ≥目标一半只是几何兼容条件。真实图像可能缺少部分车身纹理，即使车身入画也要核对源面可见性。

## 实际重投影怎么做

1. 在每张原 H3 返回图上标注两轮轮心、轮胎接地点、前后保险杠和真实车身轮廓，另核对格栅、前灯、四门和窗线属于同一车型。轮心配准后，接地点和保险杠作为单独检查。用真实轮廓裁出车辆，去掉相馆背景和相馆投影。独立 ModelArts 作业和图片哈希按角度入账。
2. 每张图先映到各自白模的确切相机。用轮心和车身内部稳定点对齐。保险杠端点、车宽、侧窗边线留作验证。每帧使用预检输出的已校正相机，按可见网格三角面反查源图，做源视角深度遮挡和手绘轮廓交集。每个像素保留参考帧及源图位置。原 H3 图没有看到的面、角度超限区域、映射越过源边界的像素记为缺失。单路最简版本可复用 `register.py` 的轮心和地面变形算子作诊断，留出的宽度门槛须由依靠内部点或网格的独立路线验证。
3. 合成前逐帧保住原轮胎、接地、车辆外背景和镜头。保留不同来源的车身支持区和需要补底的像素图。露出原车位置时，先用已验证的相邻帧回填同一块路面、护栏等。没有合适真实供体的位置作为缺口记录，逐帧看残车、接地和拖影。切换参考只能在实际使用的两份素材同时适用或相邻帧通过连续性核验后执行。
4. 通过 CPU 的完整外观引导、图证和质量账本后，才进入原 H3 VAE 编解码、隔离权重研究作业和 Hypit 接回音轨。复查 144 帧、时长、音轨、遮挡、窗线与灯缘。第三步的图像是整个流程的条件，交付效果看完整成片。

## 留出检查

下列阈值是准备给实际 RGB 首轮的检查口径。现在只有白模屏和单视角短段的实测。

- **同秒车身宽度。** f31 和 f54 都有角度支持的区间是第 38–48 帧。固定留下 **f39、f43、f47**，在这三帧分别单独输出两版引导。颜色匹配、平滑手段和参数选择使用其余重叠帧。按同一轮轴方向测两版不参加配准的保险杠端点之间距离，两版之间以及各版对白模的偏差都报告。初筛上限取工作尺寸 **4 px 和白模宽度 8% 中较大者**。如拿宽度参与形变，须重跑以保留宽度这个独立检验项。
- **同秒接合。** 在相同车辆可见交集内缩 5 px，避开轮胎、坏点和轮廓线。按车漆、玻璃两块分别看 ΔE76、边线对比和局部放大，建议每块颜色差中位数 ≤6、P95 ≤15。检查车身高度、窗线、保险杠对齐，先展示两份未融合结果，再看 f40–45 的融合预览，防止融合压掉错位。
- **仅相邻的接合。** f8→f31 的 f23/24、f54→f134 的 f80/81 没有同刻两份外观。把前一版用校正相机的可见面运动重投影到后一帧，分别对比 f22/23、f23/24、f24/25 和 f79/80、f80/81、f81/82。记录体宽比的突变、车窗、肩线以及漆面是否突然变色。建议保持运动补偿后的共同有效区域 ≥60%，宽度突变的门槛沿用上条，另记录前后同源步长供比较。接合过不了时补两侧都覆盖的过渡机位。
- **时间线和像素锁。** 逐帧列出选中的参考、有效外观区域、车底的补底来源，以及接地误差与原画面保护区。原轮、车底接触和范围外的静态画面在合成前像素级核对。再用整段及三处接合的同秒证据核验播放效果。

## 本地验收命令

从仓库根执行。首条命令默认只绑定现有 f31 实际短段，输出 JSON，其他帧的 `preferred_view` 为 `null`。

```sh
uv run --offline --python 3.12 --with numpy --with scipy --with opencv-python-headless --with pillow \
  python research/replacement-model-multiview/plan_reprojection.py
```

输出位于 `.runtime/replacement-model-multiview/reprojection-plan/reprojection-plan.json`。现有短段在 `.runtime/replacement-model-multiview/registered-guide-early.mp4`，用下列命令应看到 **25 帧，24 fps，576×384**。

```sh
ffprobe -v error -select_streams v:0 \
  -show_entries stream=nb_frames,width,height,r_frame_rate \
  -of json .runtime/replacement-model-multiview/registered-guide-early.mp4
```

三个新作业目录分别放原始 `reference.png`、原 H3 脚本写出的 `receipt.json`、相应 `source-f008.png`、`source-f054.png` 或 `source-f134.png`，以及人工在原始 384×256 PNG 上量取的 `reprojection-annotations.json`。标注使用对应请求的 `review.output_annotation_keys`，再附 `reference_png_sha256` 和 `silhouette_polygon_xy`。后者为按车身轮廓顺序标的二维坐标。输入请求采用的原 H3 参数、原始母版和两张参考图必须与对应白模请求完全匹配。

```sh
uv run --offline --python 3.12 --with numpy --with scipy --with opencv-python-headless --with pillow \
  python research/replacement-model-multiview/plan_reprojection.py \
  --reference-run 8=.runtime/replacement-model-multiview/h3-f008 \
  --reference-run 54=.runtime/replacement-model-multiview/h3-f054 \
  --reference-run 134=.runtime/replacement-model-multiview/h3-f134 \
  --require-complete
```

命令只有在 **144 帧都有通过输入筛查的真实外观**时返回 0，并给出每帧机位、可用参考及允许检查融合的范围。当前严格模式预期返回 2，列出缺少外观输入的 119 帧。成功只代表可以开始完整 CPU 彩色重投影。实际的重投影、三处接合检查和后续 VAE、Hypit 仍需单独跑出证据。
