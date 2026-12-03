# 同一座舱的近正脸与侧脸参考

同一条原 H3 `25201-empty` 空副驾母版，已有三位虚拟副驾 **A、B、D** 的实际技术样片。新增候选先从真实原 H3 归档做 144 帧引导，保住原司机、玻璃边框、仪表台和原声，再把侧脸 D 走到真实成片。近正脸 C 因源画遮挡和反光退回。

## 归档来源

- 对同一座舱的八个原 H3 文件逐条核对了视频 SHA-256、原模型和生成作业回执。旧文本直生档仅用作参考。首帧条件档里的副驾源自同一批人物，按 A 和 B 两人登记。母版司机与同种子占座档中的司机保持同一来源，排除重复身份。
- 近正脸 C 取原 H3 `25202-occupied` 直生归档的司机，只取头颈，保留 B 原已经对齐的肩部、坐姿和外套。供体实际面部方向在四个抽查帧为 **5.6–16.5°**。取自 **6 秒原帧**，未循环拼帧。旧 FL2VA 档同一角色的面部覆盖和镜框遮挡见 [前一轮局部脸试验](evidence/face-probe.jpg)。
- 侧脸 D 取四段原 H3 拼接广告母版从 **20.00 到 25.96 秒**的 144 个连续原帧。对照确认是另一位虚拟角色，方向在四个抽查帧为 **58.9–66.1°**。记录了整个原文件指纹、原分镜生成记录和取样帧号。拼接作品的单一生成回执不可用。稍早镜头中另一张被车窗遮挡的脸，身份和连续性缺乏证据，未登记。D 保持向车内右侧看。
- 另对 **50 条**有原 H3 作业链和文件指纹的汽车外景原片，在 **0.50、2.00、3.50、5.00 秒**抽查了 200 帧。用本机 Apple Vision 进行脸框初筛，要求最短边至少 **35 个工作像素**、检测置信度至少 **0.72**。没有发现合格的新增外景供体。C、D 两条阳性对照在同一条件下均 **4/4** 检出。抽查不覆盖其他时刻。归档均按内部虚构角色研究输入登记，外部投放审核另行记录。 [逐条筛查](evidence/head-archive-scan.json) · [来源及指纹](evidence/head-retarget.json)

## 同秒验证

第一轮同时复制源头颈与人工边界，C 有灰白领口缝和原镜框遮挡，D 的眼前夹进部分供体车窗。第二轮用本机人物轮廓剔除窗边，在两张脸底下只移走 B 的原头颈，保留衣领和肩袖，再把供体头部跟踪到同一座位。D 在深色车顶附近的逐帧分割常丢掉原本可见的头发。将原供体画面沿同一颗头对齐再取多数帧可见的范围，并限制在独立标注的头部边界内。D 头颈中权重大于 0.8 的像素最少从 **3,253 增至 5,496**，达到预先登记的 **3,800** 门槛。两条全段在原司机、仪表台、玻璃边框以及改动范围外的 RGB 数据**逐像素一致**。同画幅 CPU 预览复制母版的原始音轨并确认 PCM 逐样本相同。

| 本机试验 | 全段头颈面积 | 同秒图审看结论 |
| --- | --- | --- |
| C，近正脸 | 4,312–5,462 像素 | 原镜框遮掉发顶，3.50 秒源片的红耀斑和领口拼缝可见。完整头颈候选退回。 |
| D，右侧脸 | 5,496–7,275 像素 | 主轮廓、鼻尖、耳、发型持续可见，足以进入一次原 H3 VAE 确认。领口在放大时仍能见到轻微接缝。躯干和衣服延续 B。 |

[修前同秒局部](evidence/head-retarget-before.jpg) · [修正后同秒局部](evidence/head-retarget.jpg) · [逐帧跟踪及像素回执](evidence/head-retarget.json)

## 侧脸 D 的真实成片与混合潜变量对照

D 沿用原母版和已有身体姿势。由 ModelArts 原 H3 VAE 编码经跟踪的侧脸引导，做隔离秩三边界干预，解码后少量带回参考细节，再用 Hypit 导出 **6 秒、144 帧**。原司机、仪表台、玻璃边框逐帧 RGB 均差 P95 分别 **0.789、0.505、0.808/255**，原声逐样本一致。整段实跑 **95.421 秒**、变体新增文生视频 **0 次**。侧脸可辨且保持同一坐姿；后半段发边偏软，领口放大仍可看出组合痕迹。[D 完整视频](evidence/passenger-d.mp4) · [D 同秒对照](evidence/passenger-d-actual.jpg) · [真实完整回执](evidence/passenger-d-actual.json)

另外把 A/B 已有的隔离潜变量各取一半，同一原 H3 VAE 实际解码并过 Hypit。对照共 **30.869 秒**，新增一次 VAE 解码，原声一致。四个同秒都可见肤色重叠和面部轮廓发虚，按身份拒收。可牵引的脸朝向、轮廓与实际人物外观要一起绑到稳定参考。[实际中点成片抽帧](evidence/identity-midpoint-actual.jpg) · [真实回执](evidence/identity-midpoint-actual.json)

扩大人物批量所需的输入是不同虚拟身份的稳定参考，带脸朝向、坐姿和照明变化。按真实角色和机位去重，逐条检查眼鼻边缘、遮挡、服装衔接和原驾驶员。参考复用成立后再计每套参考的平均任务秒与返工率。

在 macOS 上使用本机 Swift、Vision 与 FFmpeg 复跑。完整预览、控制文件和输入指纹写到 `.runtime/replacement-cabin-transfer/head-retarget/`。

```sh
mkdir -p .runtime/replacement-cabin-transfer/donor-inventory
swiftc -O research/replacement-cabin-transfer/person_silhouette.swift \
  -o .runtime/replacement-cabin-transfer/donor-inventory/person-silhouette
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/replacement-cabin-transfer/donor_head_guides.py \
  --mask-runner .runtime/replacement-cabin-transfer/donor-inventory/person-silhouette
```
