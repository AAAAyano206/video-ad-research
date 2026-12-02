# 视频广告研究

从一条 15–60 秒汽车广告母版出发，批量生成指定变体，保住原剧情、机位、非目标部件和跨镜头连续性，并压低每条**合格成片**的成本。

本仓库是研究过程的归档，包含大量负结果和未达标结论。数字口径以 [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md) 为准，各工程的细节和证据在对应目录的 README 里。

## 汽车广告双路线工作台

打开[双路线演示](汽车广告演示/index.html)，在同一个页面切换两版，分别看同组的母版和变体。两组均使用原 H3 实际生成的车镜和 Hypit 组片。

**一键下载双路线离线整包。** 完整解压后，双击 `汽车广告双路线工作台/index.html`。两版各含 1 条母版和 50 条有声成片，素材与各自的独立 ZIP 一致。 [下载双路线 ZIP](https://github.com/AAAAyano206/video-ad-research/releases/download/demo-dual-20261202/automotive-ad-dual-demo.zip) · [发布页](https://github.com/AAAAyano206/video-ad-research/releases/tag/demo-dual-20261202)

- **中间段是提示语生成的。** 母版由三段提示语生成，50 个订单各用中间车镜参考视频与独立提示语生成新车镜。 [单独打开](汽车广告演示-中间段是提示语生成的/index.html) · [离线 ZIP](汽车广告演示-中间段是提示语生成的.zip) · [实测回执](h3-live-studio/evidence/native-delivery/README.md)
- **中间段是潜空间生成的。** 同一海岸母版与 18 条已生成的原 H3 供体经 VAE 编码。按车型、车漆和环境组合，编辑、解码 50 个不同的 latent，再用 Hypit 组成 18 秒变体。 [单独打开](汽车广告演示-中间段是潜空间生成的/index.html) · [离线 ZIP](汽车广告演示-中间段是潜空间生成的.zip) · [批量实测](汽车广告演示-中间段是潜空间生成的/batch-evidence.json) · [早期逐步写回样本](汽车广告演示-中间段是潜空间生成的/research.html)

**两组都是 51/51 个文件通过技术验收。** 提示语组有 49/50 条通过三时点目视筛查。潜空间组按同样三时点抽看，20 条标为画面需修改，其余 30 条待独立全片验收。Word 第 11 页有逐步写回小样，第 12 页有这次 50 条批量证据。 [Word 手册](汽车视频广告技术验证报告.docx) · [下一阶段工作单及 16 项台账](PROJECT_PROGRESS.md#下一阶段工作单)

**同 50 单的资源核算。** 中段执行中位从约 22.0 秒到 3.7 秒，新增订单文字从 10,775 个 token 到 0。Word 第 13–14 页给出 Hypit、供体重做和画面返工的不同口径。 [逐单核算](h3-live-studio/evidence/latent-cost-audit/metrics.json) · [成本情景图](h3-live-studio/evidence/latent-cost-audit/cost-scenarios.jpg)

## 早期三维批量样片

这一轮有 **1 条由提示词生成的原 H3 带声母版、50 条同剧情三维样片**，全部导出为 15 秒有声 MP4。三维画面按五种车身、五种车漆和两个环境组合，用 FFmpeg 合上 H3 母版的声音。Hypit 的实测在单镜头替换和多镜头合成章节。工作台可双窗同步看、筛选变体和下载整包。[本机交付工作台](http://127.0.0.1:8765/delivery/) · [下载说明、同刻抽帧和核验](h3-live-studio/evidence/delivery50/README.md)

## 真车光影的修前与修后

同屏看真车实拍、修前和修后。沿实拍标记修车的朝向、轮胎位置和路面阴影，再调整车漆、车窗和座舱。跳到第 10 秒看玻璃，第 12.5 秒看车头入光与接地。本轮只修一个镜头。[打开工作台对照](http://127.0.0.1:8765/realcar/) · [本轮视频、放大图和实验记录](h3-live-studio/evidence/realcar-refine/README.md) · [上轮包含原 H3 的对照](h3-live-studio/evidence/realcar-pilot/README.md)

## 早期停车绕拍的 50 条演示

双击 [打开实时工作台.command](h3-live-studio/打开实时工作台.command)。ModelArts 原 H3 从提示词生成一条 15 秒母版。车辆停驻，摄影机由尾部斜侧绕到侧面。工作台使用同一组镜头轨迹和母版原声，派生 **5 种车身 × 5 种车漆 × 2 个环境**。50 条实际成片可按属性筛选，与母版同秒播放。[实时工作台](h3-live-studio/README.md) · [母版、50 条离线包及逐条回执](h3-live-studio/evidence/story50/README.md)

本机变体使用细节车身、反射车漆、玻璃与内饰、棚拍灯光和实拍港湾环境渲染。另做了 [两条原 H3 实物对照](h3-live-studio/evidence/story-h3-pilot/README.md)，验证同一段真实参考能否同时引导车型、车色、环境和镜头轨迹。旧单镜头替换从工作台的对应入口进入。

[图文研究手册](汽车视频广告技术验证报告.docx)从流程图开始，第 3 页可按原 16 个研究方向查证据。[研究学习路线](研究学习路线.md)按车型、座舱、声音与质量评估整理了论文、官方工程和练习。

## 本地演示与研究文件

- [早期停车绕拍、整批 ZIP 和光照对照](h3-live-studio/evidence/story50/README.md)集中在同一个目录。从[工作台历史样批](http://127.0.0.1:8765/?sample=1)或 ZIP 内的 index.html 打开。
- 研究查看 [Word 手册](汽车视频广告技术验证报告.docx)和 [研究方向](PROJECT_PROGRESS.md)。原 H3 两条参考编辑记录在[原生 H3 对照](h3-live-studio/evidence/story-h3-pilot/README.md)。
- 根目录的《汽车广告演示》是双路线入口。两个独立 ZIP 解压后分别双击 `index.html`，可离线看同刻对照。[历史四版工作台](汽车广告演示-中间段是提示语生成的/历史四版对照.html)
- 本地验证完成后的渲染缓存和候选灯光按轮次归档于 h3-live-studio/.runtime/archive/。

## 结论速览

更新于 2026-12-02。按 16 个原始方向整理的证据、停做条件和后续实验见[研究手册](汽车视频广告技术验证报告.docx)与[研究总览](PROJECT_PROGRESS.md)。

| 能力 | 状态 |
| --- | --- |
| H3 条件包跨进程精确重放 | ✅ 36/36 组解码音画一致（视频 RGB、音频 PCM 分别比对 SHA-256） |
| 按镜头替换 + Hypit 时间线合成 | ✅ 30 秒接缝样片、36 秒整片对照均已完成 |
| 车漆定向换色 | ⚠️ 目标命中 9/9，严格通过 0–1/9 |
| 粗粒度换车型 | ⚠️ 目标命中 9/9，严格通过 0/9，原车色或机位会漂移 |
| 轮毂、后侧窗等细部件 | ❌ 目标命中 2–3/9，未通过 |
| 固定三镜母版批量成片 | [800 个实际 MP4](batch-pipeline/master-800/README.md)，8 种基础剪辑各配 100 组文案，316,800 帧及全部完整音轨匹配订单 |
| 主角车型跨镜保持 | [旧片独立抽查 16 条](batch-pipeline/master-800/review/README.md)，同车外形贯穿项 0/16。新增[年款与配置准入](lienyu-h3-ad-workbench/vehicle-identity-gate/README.md)，13 组预设案例分成 4 组放行、4 组拒绝、5 组待审 |
| 原 H3 座舱乘员 | [文字对照](lienyu-h3-ad-workbench/cabin-passenger-pilot/README.md)要求四处都已坐好，0/2 条达到；加入[同底图已就座首帧](lienyu-h3-ad-workbench/cabin-reference-pilot/README.md)后 2/2 条达到，陌生演员与手势另验 |
| 指定商品的参考片 | 已审实拍前侧、尾标、后侧组成六秒样片，144 帧均与所选素材匹配；新生成镜头和最终投放另审 |
| 订单与声音核验 | [九种控制](h3-live-studio/order_quality/evidence/order-controls.json)中七项被拦、两项待审；[新批分层抽查](h3-live-studio/order_quality/evidence/batch50-review.json)10 单，90 个读字字段相符、16 个跟镜音窗最低相关 0.99992 |
| 单条合格成片成本 | ⏳ 未测，缺合格样本作分母 |

**车漆分支的整片准入线**为 9 条留出样本中至少 8 条严格通过。严格通过 = 目标命中 + 时间稳定 + 车身、场景、相对机位和受保护部件全部保住。只算目标属性叫「命中」，两条口径经常同时成立（9/9 命中、0/9 严格通过），不要混读。

## 核心链路

```
母版生成 ── 录制条件包 / 图像 latent / 实际音视频初始噪声 / 生成配置
   │
   ▼
变体生成（独立进程，只读条件包与噪声；工作流无原 prompt、无文本编码节点）
   │
   ▼
按镜头替换 ── 只重跑受影响的镜头
   │
   ▼
Hypit 合成 ── 同一时间线绑定新旧镜头，保留各段音轨
```

关键点是**回放录制下来的噪声张量**，而不是靠 seed 在另一个环境重建——这是 36/36 精确重放成立的前提。

36 秒对照的实测收益：复用 6 秒无车插镜后，H3 调用 **3 → 2** 次，串行耗时 **147.7 s → 124.0 s**，两路成片解码音画完全相同。该片未过质量门槛，所以这组数字只反映一次工程运行成本，不是合格成片成本。

## 工程地图

| 工程 | 作用 | 关键结论 |
| --- | --- | --- |
| [batch-pipeline](batch-pipeline/README.md) | ModelArts 独立进程回注，条件压缩、单条件行干预、最终 latent 复用负对照 | 36/36 组音画一致；FP16 压到约 50%，INT8 约 28–29% |
| [lienyu_h3_nodes](lienyu_h3_nodes/README.md) | ComfyUI 节点：条件包、初始噪声、最终 latent 的导出与回注 | 上述重放能力的底层工具，6 个节点 |
| [remote-audit](remote-audit/README.md) | 远端节点源码审计快照，含独有的 DiT 跳层节点 | 5 组层消融中 4 组严重坍缩，跳层不可安全复用 |
| [h3-auto-ad-vector-edit](h3-auto-ad-vector-edit/README.md) | 条件向量方向编辑、30/60 秒分镜、单行与层组归因、内容缓存 | 红转蓝与跑车转 SUV 命中 9/9；找不到可独立编辑的条件槽 |
| [h3-ad-template-extraction](h3-ad-template-extraction/README.md) | 从有溯源母版或纯 MP4 提取可编辑模板 | 纯 MP4 切镜召回 0/3，车辆蒙版不完整，人物未定位 |
| [h3-hypit-vehicle-edit-lab](h3-hypit-vehicle-edit-lab/README.md) | 四类车辆属性对照 + 首帧同步接缝 + Hypit 合成 | 162/162 计划任务完成；四类属性严格通过均为 0/9 |
| [lienyu-h3-localized-edit](lienyu-h3-localized-edit/README.md) | 逐帧车辆区域约束、每步回注原镜头潜变量、像素级色相迁移 | 稳定命中提升到 6–9/9，严格通过仍 0/9；几何与机位是瓶颈 |
| [lienyu-h3-ad-workbench](lienyu-h3-ad-workbench/README.md) | 部件约束换色工作台、36 秒复用插镜成本对照 | 部件约束把稳定命中从 1/9 提到 6/9，未过线；成本对照成立 |
| [hypit-upstream-main](hypit-upstream-main/README.md) | Hypit 0.3.3 上游源码快照 | 提供语义时间线、运行绑定和媒体合成边界 |

## 目录结构

```
video-ad-research/
├── PROJECT_PROGRESS.md          研究总览，数字口径来源
├── AGENTS.md                    每轮汇报与入稿约定
├── 汽车视频广告技术验证报告.docx   用于理解实验并制作 PPT 的图文研究手册
├── batch-pipeline/              条件包重放、压缩、编辑与 latent 复用
├── lienyu_h3_nodes/             ComfyUI 条件/噪声/latent 节点
├── remote-audit/                远端节点审计快照（DiT 跳层）
├── h3-auto-ad-vector-edit/      条件向量编辑、分镜、归因、缓存
├── h3-ad-template-extraction/   母版与 MP4 的模板提取
├── h3-hypit-vehicle-edit-lab/   H3 × Hypit 车辆属性与接缝实验
├── lienyu-h3-localized-edit/    区域约束与原镜头潜变量回注
├── lienyu-h3-ad-workbench/      部件换色工作台与成本对照
├── h3-live-studio/              实时广告工作台（ModelArts 生成 + Hypit 导出）
├── 汽车广告演示/                 提示语与潜空间共用的离线入口
├── 汽车广告演示-中间段是提示语生成的/ 1 条母版与 50 条变体
├── 汽车广告演示-中间段是潜空间生成的/ 1 条母版与 50 条 H3 视频 VAE latent 变体
└── hypit-upstream-main/         Hypit 上游快照（见下方合规说明）
```

## 快速开始

### 唯一能开箱即跑的部分

纯 MP4 像素基线，只依赖 OpenCV 与 NumPy：

```bash
python3 -m pip install opencv-python numpy
python3 h3-ad-template-extraction/extract_pixel_template.py source.mp4 --output out/
```

输出镜头时码、红车包围框和抽帧。

### 其余部分需要外部环境

这些脚本是为当时的 ModelArts + ComfyUI + Hypit 部署写的，**不能开箱复现**：

| 依赖 | 用途 |
| --- | --- |
| ModelArts H3 worker（含 `lienyu_h3_nodes`） | 母版生成、条件包录制、变体重放 |
| 录制好的条件包与对应模型配置 | 所有对照实验的输入 |
| Hypit 0.3.3 运行时 + ffmpeg | 多镜头时间线合成与成片校验 |

脚本里保留的是当时的远端目录结构，复跑前需要按各工程 README 调整路径。每条实验的通过与否都记录在对应目录的 `results/`、`*.json` 评估文件里。

## 仓库内容与入库规则

入库以「可追溯、可复核、体积可控」为准，取舍规则写在这里，避免每轮重新判断：

| 内容 | 是否入库 | 说明 |
| --- | --- | --- |
| 代码、脚本、配置、文档 | ✅ | 全部入库 |
| `results/`、`r2/` 下的文本记录（`*.json`、`*.jsonl`、`*.csv`、`*.md`、`*.txt`、`*.py`） | ✅ | 指标、评估清单、标注与回执，约 15 MB |
| 文档中链接的证据媒体（`*.mp4`、对比图 `*.jpg`、`*.png`） | ✅ | 用 `git add -f <path>` 显式入库，保证 README / 进度表里的链接可点 |
| 汽车广告演示 ZIP | ✅ | 两个独立 ZIP 在仓库文件中，双路线整包在 Releases。两组各有 51 份成片。 |
| `results/`、`r2/` 下其余音视频、`*.npz`、`*.pngstream`、`*.wav` 等实验产物 | ❌ | 体积大且可再生，以本地归档为准 |
| 模型权重（`*.safetensors` / `*.pt` / `*.bin` 等） | ❌ | 不入库 |
| 打包产物（`*.tar.gz` / `*.zip`）、虚拟环境、`node_modules/`、`__pycache__/`、`.runtime/` | ❌ | 不入库 |

新增证据文件时，先在文档里引用，再 `git add -f` 对应文件；不要在未引用的情况下批量放开 `results/` 目录。

## 合规说明

`hypit-upstream-main/` 是 Hypit 上游源码快照，遵循其自带的 [LICENSE](hypit-upstream-main/LICENSE)：修改版 Apache 2.0，附带商业使用条件。**该目录不得对外再分发**，本仓库也不因此获得任何再授权。其余本工程内容为内部研究资料。

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md) | 总览、工程地图、已验证链路、待验证清单 |
| [汽车视频广告技术验证报告.docx](汽车视频广告技术验证报告.docx) | 用于理解实验并制作 PPT 的图文研究手册 |
| [h3-live-studio/README.md](h3-live-studio/README.md) | 实时工作台：ModelArts 生成 + Hypit 导出 |
| [汽车广告演示/index.html](汽车广告演示/index.html) | 在提示语组和真实潜空间组间切换 |
| [h3-ad-template-extraction/TEMPLATE_SCHEMA.md](h3-ad-template-extraction/TEMPLATE_SCHEMA.md) | 可编辑模板的数据结构 |
| [h3-hypit-vehicle-edit-lab/docs/experiment-protocol.md](h3-hypit-vehicle-edit-lab/docs/experiment-protocol.md) | 车辆实验协议与组别定义 |
| [h3-hypit-vehicle-edit-lab/docs/hypit-integration.md](h3-hypit-vehicle-edit-lab/docs/hypit-integration.md) | Hypit 接入设计 |
| [batch-pipeline/reports/H3_AUTO_AD_RESEARCH_REPORT.md](batch-pipeline/reports/H3_AUTO_AD_RESEARCH_REPORT.md) | 汽车广告研究报告 |

## 尚待验证

1. 车漆边界已有正式负结果。得到能区分漆面与非漆部件的新材料标注或时序方法后，才进入独立留出复验。
2. 同机位同路线换指定车型：显式约束车头朝向、轮胎落点、遮挡与相机轨迹。
3. 已验证固定模板批量封装。后续核验不同车型、座舱乘员、当地素材与跟镜声音的准入关系。
4. 合格成片成本：同一批任务比较整片重生成与按镜头替换的质量、调用数、耗时与返工。
