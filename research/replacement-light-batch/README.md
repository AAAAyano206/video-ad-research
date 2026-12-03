# 同母版车身补光验证

这一轮测试把软光放到车尾一侧、门边低处、车头一侧和车身上方时，同一辆银车的发亮位置是否会随光源变化。保留了原片的环境光、地面投影和轮胎接地。当前证据是 **4 条 144 帧的编解码前引导**。这轮新增 ModelArts 编解码、Hypit 成片均为 **0**。

## 输入和做法

- 沿用六秒原 H3 海岸母版及其 Hypit 同画幅基准。已归档的原 H3 Ref2VA 补光图用于测量门板亮度，原图和参考的对应小块亮度中位数分别为 **73.00 / 255** 和 **165.39 / 255**。反光板和参考图像素没有复制进引导。
- 两个轮位和接地点提供朝向、相对尺寸和高度。车门沿用同母版已有留出核验的 2.5D 曲面，肩线和机盖用相邻曲面的方向近似。对每个引导位置计算照射方向、模拟距离和软光的发散，再在原片保留反光纹理的前提下添加亮度。模拟距离以轴距为单位，亮度是相对强度。
- 灯缘、玻璃与轮面使用原来的跟踪保护。轮拱和接地点另有独立保护。实测核对约 **417 万**个接地附近的路面像素位置，四组在这些位置均为 **0 改动像素**。亮度测试只涉及原来的车漆区域，不支持改变太阳投影方向或让全景从白昼变成夜景。

[四组同秒对照](evidence/same-time-light-guides.jpg) · [新增亮度位置示意](evidence/direction-audit.jpg) · [逐帧保护及运动核验](evidence/motion-and-protection.json)

## 实测读法

在 **5.58 秒**，低位侧光的门板亮度中位增量为 **17.35 / 255**。车头侧更集中的补光在肩线的中位增量为 **23.07 / 255**，机盖影响可见但范围和时间有限。四组在 **143 个**相邻帧间隔上跟踪新增亮度。运动补偿后的差异量，从相邻帧变化的第 90 百分位再取全段的第 95 百分位，分别为 **6.33、2.22、6.09、3.17 / 255**。这项量测提示两个侧向强光角还有薄层亮带抖动，需先核验整段。

对两种时序差异较大的输入引导，用原片光流把前后帧的补光变化对齐到当前车身。只在相邻帧都能看到同一表面的地方做有限平均。车尾侧和车头侧的时序差异分别从 **6.33 降到 3.52**、**6.09 降到 4.34**。补光像素改变量的第 95 百分位分别为 **1.00、1.93 / 255**，保护区仍为零变化，原本最低的低位侧光继续作为第一条模型验收样片。[时序试验回执](evidence/stability-ablation.json)

另外，计算了 **448 种**相对灯位、灯高、功率、距离和柔度的组合。用 8 个真实时间点的遮罩内采样，**436 组**在至少 5 个时间点上符合单组可见标准。按亮度从强到弱逐组挑选，得到 **122 个**两两达到下列像素差条件的灯光配方。

- 单组可见标准要求在至少 **5 / 8** 个时点上，有至少 **13%** 的采样点亮度增加 **6 / 255**。
- 两组比较标准要求在至少 **5 / 8** 个时点上，有至少 **10%** 的采样点亮度差达到 **5 / 255**。

这批配置覆盖同一车身的中性补光，统计只衡量引导位置是否分得开。设备上解码后仍需复查这些差异是否保留，以及独立观看时车漆、亮带和时序是否自然。全景改光要有可核验的车辆与地面几何、主光方向、阴影和玻璃反射输入。

[配置统计及 122 个候选](evidence/catalog-audit.json) · [留出时刻读数](evidence/pilot-summary.json)

## 复跑与交付入口

从工程根目录执行。第一、二条命令只用本机算力。

```sh
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/replacement-light-batch/prepare.py
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/replacement-light-batch/review_lighting.py
```

复查时序对照可运行 `temporal_ablation.py`，输出仍为引导。

`prepare.py --orders side-soft` 生成指定的 144 帧目标。也可以传入 `catalog-audit.json` 登记的候选 ID。每个目标目录包含同母版尺寸的引导、遮罩和素材哈希。已有原 H3 解码及隔离秩三的验收入口可以直接读取该包。在有通过 ModelArts 预算预检的研究工位时，先跑一条清楚的低位侧光，并比较原片、结构引导及 Hypit 实际交付。

```sh
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/replacement-wheel/scene.py \
  --work .runtime/replacement-light-batch/actual-side-soft \
  --controls .runtime/replacement-light-batch/side-soft/controls.npz \
  --name side-soft --strength 1.04 --detail 0 --frames 36 64 104 134 \
  --crop 29 120 555 322
```

先比较实际成片的亮度方向、参数差别、全帧亮带、光学保护、接地和音轨。保留两个原有对照，即同一银车母版和已通过模型交付的单门板柔光。模型与 Hypit 各阶段按实际回执记录。

[已有单门板柔光研究](../replacement-light/README.md)

## 低位侧光实际成片

已用本页低位侧光入口实际跑完原 H3 VAE、隔离秩三与 Hypit。成片 **144 帧、6 秒**、原声逐样本一致。墙钟 **77.215 秒**，目标区域对引导的逐帧 RGB 均差中位数由 **11.805 降为 2.747**。光学件及轮胎、接地区的成片 RGB 均差 P95 分别 **1.370、1.320/255**。放大能看到门板偏暗处提亮和肩线的过渡，太阳方向及路面投影仍沿用母版。 [低位侧光成片](evidence/side-soft.mp4) · [同秒对照](evidence/actual-comparison.jpg) · [实际回执](evidence/actual-delivery.json)
