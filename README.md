# 汽车广告潜空间编辑与 Hypit

用同一条广告母版派生不同车型、人物、时间和环境的样片，同时保留剧情、运镜、未编辑镜头与相关声音。目标是减少高耗时的视频模型调用，用更少的时间和 token 支持**每天 5 条精细广告样片和 800 条流水线变体**。统计交付量时，分别记录实际导出、技术校验、整片审片和业务签收。

## 当前交付

**百条新一轮严格色度压测从 75/100 经 80/100 提升到 83/100。** 原通过片无回退，主技术筛查和 900 组配对差异继续通过。改善来自实测选择性编码，剩余 17 条待处理。 [车漆编码档位复核](research/paint-grid-fidelity/README.md) · [中间像素格式复核](research/paint-grid-format/README.md)

**新增完整研究样片。** 车型用真实 H3 参考替换后段的后侧窗和车顶，车标用 H3 特写更换盾牌内图。另已导出第二母版后轮、远景电车站、薄海雾、坐稳副驾及门板柔光试样。各试样的覆盖范围和后续缺口在研究进展中逐项标记。 [车型局部派生](research/replacement-model-registered/README.md) · [车标特写](research/replacement-badge-closeup/README.md) · [研究进展](PROJECT_PROGRESS.md)

**换漆演示默认展示同一光色下的十种车漆。** 在本地用浏览器打开 `research/paint-showcase-demo/index.html` 即可离线播放。还有百条成片同秒总览、逐条解码时长和 Hypit 交付明细。轮毂试样与 H3 参考设计可从补充入口查看。[换漆演示入口](research/paint-showcase-demo/index.html) · [换漆离线演示说明](research/paint-showcase-demo/README.md) · [实测耗时与成本口径](research/cost-audit/README.md)

早期汽车广告入口在 [automotive-ad-demo](automotive-ad-demo/index.html)。独立分享潜空间样片时，复制整个 [automotive-ad-latent-demo](automotive-ad-latent-demo/index.html) 目录。

**盾形车标 1 条母版加 100 条变体已实际导出。** 十种珐琅底色与十款原创银纹，固定同一外框、运镜和原声，自动技术筛查 100/100。ZIP 内包括全部 101 条视频、同秒总览和逐条文件回执。[下载车标百条 ZIP](https://github.com/AAAAyano206/video-ad-research/releases/download/badge-grid-20261203/automotive-badge-100.zip) · [车标复现与验收](research/replacement-badge-batch/README.md)

**轮毂 1 条母版加 100 条变体已实测。** 十种轮辐与十种材质，八项运动及保护技术筛查 100/100。离线包内可播放全部视频、定位相同时刻并查看每条作业回执。[下载轮毂百条 ZIP](https://github.com/AAAAyano206/video-ad-research/releases/download/wheel-grid-20261203/automotive-wheel-100.zip) · [轮毂结果与失败修复](research/replacement-wheel-batch/README.md)

**同母版换轮毂已完成一条实片验证。** 前后轮都改为五组分叉轮辐，使用原 H3 潜变量、隔离权重和 Hypit 交付。实际成片通过八项检查，保留轮拱、接地区域和原声。滚动参考含图像估计与减速曲线的假设。

[原片、换轮毂成片和同秒图](research/replacement-wheel/README.md)

**同母版换车标完成一条小区域实片。** 跟踪机盖标记后放大进入原 H3 潜空间，在 ModelArts 用隔离权重解码，再由 Hypit 交付。原标记近景约 **5 × 3 像素**，成片验证了位置、轮廓提示和颜色，品牌字样需要更清楚的近景母版。

[换车标成片和同秒放大图](research/replacement-badge/README.md)

**车型先导试验验证了车顶和后侧窗可随同一运镜变形。** 实际导出保住前车身、轮位、路面和原声，后立柱和侧窗仍有局部折痕。下一步用 H3 同机位参考图约束目标车身，分开验收轮距、灯具、门线和接地。

[车型先导的同秒对照与实测](research/replacement-body/README.md)

**用原 H3 在 ModelArts 生成了两张真实车型参考图。** 一版因裁掉车尾留作对照。用原场景构图生成的一版得到完整的银色快背造型，后轮仍须配准才能写回同一母版。 [实际参考图与回执](research/h3-reference-stills/README.md)

**同一条 6 秒母版派生的 100 条实际 Hypit 成片已全部通过研究演示验收。** 这批覆盖十种车漆和十种光色处理，保留车身、司机、海岸、运镜和原声。100 条独立潜变量在 ModelArts 上用原 H3 VAE 解码，使用同一套隔离权重干预与批量验收方法。新增文生视频调用为 **0 次**。

逐帧主检查通过 **100/100**，检查 **900** 组同漆不同光、同光不同漆的成片差异，全部通过。每条查看八个时刻，并复看额外颜色压测标出的连续帧。以红车校准的跨漆色色度压测通过 **75/100**，保留在报告中。实际车型、人物、天气和光照方向的替换属于后续验证。

[本轮方法、图片和实测回执](research/paint-grid/README.md) · [Word 研究报告](automotive-ad-research-report.docx) · [100 条离线工作台](https://github.com/AAAAyano206/video-ad-research/releases/tag/paint-grid-20261203)

## 同母版车漆预演

提供同母版潜变量编辑、隔离秩三、原 H3 连续参考和全景曲面反光的六秒红车成片，以及独立 H3 材质对照和蓝色备选。样片已用 Hypit 完整导出并核验原声。独立 H3 的倒影与暗面仍有差别。

[实测、预演片和离线包入口](research/paint-showcase/README.md)

## B 门板窄亮带连续性

固定底色，验证沿银灰运动平滑、只调亮度、潜变量对齐三路。分别检查窄亮带的编码前和实际 Hypit 成片波动，保留 5.58 秒同框对照。

[本轮试片、测量和下一轮方向](research/paint-b-band/README.md)

## B 门板底色与反光分别写入

锁同一份红漆参考，分别验证门板大面红色和窄反光的两种潜变量改动。各单项和合用均以实际 Hypit 成片核验，提供 5.58 秒放大和六秒完整片。

[本轮完整片、放大图与试验回执](research/paint-b-door-directions/README.md)

## B 方案门板写入强度

固定上一版红漆参考，只调整门板潜变量写入。0.85 倍在六秒成片上暗部和波动略有改善，编码前波动没有同向改善。另测三个暗亮分档，5.58 秒均未通过。

[三路完整片和 5.58 秒放大](research/paint-b-door/README.md)

## B 方案红漆分层

同一红车逐段复核物理参考、原 H3 编解码、潜变量混合和 Hypit 成片。新版机盖和肩线偏紫减轻，亮暗层次回升，门板层次和跨帧波动待修。提供同秒图与四路完整六秒视频。

[本轮成片、原因和复跑方式](research/paint-b-refinement/README.md)

## 同镜头车漆反射 A/B

在当前红车镜头上实际验证原 H3 遮罩去噪与物理差分反射，提供四路完整片、留出校准图和实际交付回执。100 条等三色观感通过。

[本轮试片和复跑方式](research/paint-physics-ab/README.md)

## 三色质感复核

正常观感验收未通过后，重新对照肩线、门板和机盖。用同一母版做一条红车材质试片，完整四路和同秒放大留给审片。100 条等三色观感确认。

[本轮结果与本机审片入口](research/paint-realism-review/README.md)

## 三色车漆细节精修

当前母版红、蓝、绿三条同时修反光、灯缘、后视镜壳和窗线。完整片同步显示同一母版、修前、修后和独立 H3 直出。逐色四处放大图用完全相同的帧和裁切位置。100 条等三色整段审片确认。

[最新过程、图证与本机入口](research/paint-detail-finish/README.md)

## 三色车漆材质精修

同一个银车镜头生成红、蓝、绿三条，重点修掉门板、肩线和轮拱发灰，保留当前车形、玻璃、轮毂、运镜和母版音轨。显示一镜三色的干净演示，各色另有修前、修后、原母版和独立 H3 的完整四路对照。100 条等待整段审片。

[最新结果和本机审片入口](research/paint-material-refine/README.md)

## 蓝车机盖反光精修

只修同一母版派生的蓝车，提供完整六秒四路对照和五个同秒局部。第 4.71–4.75 秒局部反光波动收敛，预设五项逐帧检查通过。另一固定框的整段诊断上升，仍等待完整审片才返工 100 条。原实验电脑打开「automotive-ad-blue-hood-demo」可看实际交付。

[最新结果和本机入口](research/blue-hood-fix/README.md)

## 红蓝绿三色精修

只对红、蓝、绿三条做局部返工。修前、修后和独立 H3 直生都有六秒全片与同秒图，原实验电脑打开「automotive-ad-paint-retake-demo」即可查看。此次的 100 条仍等待整段确认。H3 可补可复用的参考图或短段。车型、轮毂、车标、环境和人物按素材约束分流。

[三色试验与入口](research/paint-retake/README.md) · [参考资产与成本口径](research/paint-retake/reference-routing.md)

## 前一批 100 条的研究归档

新批次用原 H3 生成 1 条六秒母版和红、蓝、绿 3 条独立评估对照。100 条派生沿用这一条新母版，覆盖 10 种车漆处理和 10 种光照处理。流程包括结构约束、潜变量修改、隔离 VAE 投影干预以及 Hypit 交付。旧 50 条没有进入本轮输入、供体或验收。

[本轮生成与核验入口](research/fresh100/README.md) · [新母版与 100 单同秒图](research/fresh100/evidence/catalog-overview.jpg) · [独立直生与潜空间对照](research/fresh100/review-evidence/direct-vs-latent.jpg)

这一批归档了首次完成 100 条潜变量和音画交付的结果，以及当时发现的门板色块、银灰漏色和深浅色板问题。完整早期审片包在原实验电脑的「automotive-ad-early100-demo」。

## 看实验和证据

| 研究问题 | 入口 |
| --- | --- |
| 潜空间怎样控制车身、漆色和环境 | [批量编辑实现](h3-live-studio/engine/latent_ad_batch.py) · [本轮车漆、天空及墙沿实测](research/latent-paint/) · [原 H3 VAE 画面解码](h3-live-studio/engine/latent_vae_remote.py) · [历史条件编辑与逐步去噪轨迹锁定对照](automotive-ad-latent-demo/research.html) |
| Hypit 怎样定位受影响的时间段与声音 | [Hypit 时间线试验](research/hypit-native/) · [半秒叠化的逐帧对照](lienyu-h3-ad-workbench/research-cards/README.md) · [旧母版的在线改单镜](h3-live-studio/README.md) |
| 白模、骨架与面朝向怎样提供结构条件 | [结构控制实验](research/structure-controls/) · [ControlNet 分支实测](research/controlnet/) |
| 哪些模型内部干预可复用 | [原 H3 VAE 权重探针](research/weight-probe/) · [H3 条件包跨进程重放](batch-pipeline/README.md) · [注意力探针与真实写回](lienyu-h3-ad-workbench/attention-pilot/writeback/README.md) |
| 如何定位当前证据、通过条件与下一轮实验 | [图文研究手册](automotive-ad-research-report.docx) · [研究方向和首页索引](PROJECT_PROGRESS.md) · [研究学习路线](RESEARCH_LEARNING_ROADMAP.md) |

## 本机运行与研究归档

新批的候选工作台可离线回看。旧工作台保留在历史目录。跑新实验时，潜空间解码沿用原 H3 视频 VAE 和 ModelArts 研究工作位，Hypit 在本地读取素材、计划、构建并验片。运行代码及回执说明在 [H3 工作台](h3-live-studio/README.md) 和各研究目录。Hypit 快照随附[上游许可](hypit-upstream-main/LICENSE)，用于本项目的内部研究。

旧提示语成片及演示整包留在本机 `.research-archive/`。历史脚本保留，原始条件包、模型权重和运行时文件也各留在指定归档。发布内容聚焦支持潜空间编辑、结构控制及 Hypit 结论的代码、指标、并排图和回执。
