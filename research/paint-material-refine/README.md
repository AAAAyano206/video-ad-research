# 同一母版的红、蓝、绿车漆精修

只处理同一银车母版上的六秒镜头。完整时序和母版原声固定。H3 独立直出参与视觉对照，车身、镜头和光线与共同母版有差别。100 条候选继续保留，等这三条整段审看。

## 完整审片

本机归档 `.research-archive/legacy-demos/automotive-ad-paint-material-demo/index.html` 收录一镜三色展示视频，红、蓝、绿各有完整四路、可跳到同一帧的工作台，以及停帧后看门板、肩线和机盖的放大图。离线包在 `.runtime/paint-material-refine/publish/final/汽车广告演示-三色车漆.zip`。

[一镜三色同秒图](evidence/showcase.jpg) · [红车对照](evidence/red-review.jpg) · [蓝车对照](evidence/blue-review.jpg) · [绿车对照](evidence/green-review.jpg)

## 路径与最新结果

从原母版在每帧估计车漆底色和清漆高光，按机盖、肩线和侧面估算强度。只有指定红、蓝、绿参考进入原 H3 VAE。对同一母版潜变量取差，沿车漆部件写回，使用正式 H3 VAE 投影的隔离秩一权重干预。把编辑和未编辑两次解码相减，再将动过的材料加回原始母版。以光流稳定同一车身表面的改变量，蓝车另针对机盖和门板做小幅时序色差修正。Hypit 同步交付三条，保持原声。

**三条均 5/5 通过预设检查。** 每色 144 帧，共 432 帧背景零位移，玻璃、轮毂达到保护门槛，原声逐样本一致。观察肩线非最亮区域的目标色覆盖，红、蓝、绿的弱色占比中位分别从 **1.18%、18.41%、4.77%** 降到 **0%、12.22%、0.75%**。门板、轮拱和前保险杠的色带更连贯，灯缘、镜壳和窗线仍有较浅的边。肩线亮面和阴影差均有所缩小，对照 H3 的反光质感仍待完整片审看。

蓝车机盖全段波动 P95 **2.34→1.96**（上限 2.47），门板 **1.82→2.12**（上限 2.67）。4.71、4.75 秒的局部峰值在固定框由 **1.58→1.09**，在随车框由 **0.77→2.24**。按原母版运动进一步对齐，4.75 秒亮部波动 **2.23→2.71**。各读数反映不同取样口径，需要在完整片里复看。结果仅覆盖同一个开发镜头。

[简明核验](evidence/summary.json) · [全帧审查](evidence/audit.json) · [实际 H3 VAE 溯源](evidence/lineage.json) · [Hypit](evidence/delivery.json) · [工作台回执](evidence/presentation.json)

## 复跑

本机需要已有母版、共同母版的 VAE 中性编码、结构与部件遮罩，以及三个对照的完整文件。工具依赖 NumPy、Pillow、OpenCV、FFmpeg，原 H3 VAE 作业发到 ModelArts 研究工位。流水线复跑使用新输出目录。

```sh
W=.runtime/paint-material-refine
python research/paint-material-refine/recolor.py --stabilize --balance-blue-panels --repair-blue-glint --stabilize-blue-door
C="$W/clearcoat-registered-balanced-focal-door"
python research/paint-material-refine/deliver.py --candidates "$C" --work "$W/replay"
python research/paint-material-refine/audit.py --candidates "$W/replay/delivery" --lineage "$C/lineage.json" --out "$W/replay-audit" --motion-diagnostic
```

车漆参考的做法借鉴了[区分表面高光和漫反射的原始研究](https://urresearch.rochester.edu/institutionalPublicationPublicView.action?institutionalItemId=2464&versionNumber=1)。本工程用像素局部对比与位置估计高光，缺少真实环境反射或 3D 光传输观测，结论以同一镜头实测为限。
