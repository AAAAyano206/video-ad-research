# 实验与证据目录

[研究论文](../汽车广告车漆的参考引导潜空间编辑与批量验证.docx)汇集方法推导、实验结果、对照与适用边界。[统一技术验证报告](../automotive-ad-research-and-validation.docx)和[原四份分卷](report-archive/README.md)保留各方向的详细证据及各版本页码。

[三篇论文与复现索引](followup-papers/README.md) 汇总车漆、结构、场景及光照三条技术路线的新增验证、实际成片、图和量测脚本。论文均附可编辑的 Word 公式和同编号 LaTeX 源式。

[三项跨母版复验](cross-master-followup/README.md) 收录行驶车型、变速遮挡轮毂和窗光座舱。[三项连续镜头复验](three-case-followup/README.md) 收录同一真车多角度、原 H3 双轮母版和第二座舱的基线。[完整成片与边界复测](production-proof/README.md) 收录真实车标、人物连续性、动态小雨、中近景和运动准入的实片及反例。[四项技术试点依据](funding-pilot/README.md) 汇总湿路尾灯、高架桥补光、副驾迁移和授权实拍轮毂的实验。[双段尾灯和海岸日出](breakthrough-dec04/README.md) 提供上一轮的实片与对照。[跨母版与同单组合验证](transfer-validation/README.md) 记录迁移和同单实验。[进展账本](../PROJECT_PROGRESS.md) 按研究轮次登记结果。旧实验的数字按当时的母版和验收条件解读。

## 按方向查证据

| 方向 | 本轮复验 | 历史实验与批次 |
| --- | --- | --- |
| 车漆 | [百条严格复验](quality-round/body-paint/README.md) | [首批百条](fresh100/README.md) · [漆色和光色组合](paint-grid/README.md) · [同母版材质预演](paint-showcase/README.md) |
| 人物 | [第二座舱新坐姿与两侧窗光](cross-master-followup/person/README.md) | [身体覆盖与接触基线](three-case-followup/person/README.md) · [车内百条与遮挡](replacement-cabin-transfer/README.md) |
| 轮毂 | [不同速度和真实树干遮挡](cross-master-followup/wheel/README.md) | [原 H3 双轮母版](three-case-followup/wheel/README.md) · [同母版百条](replacement-wheel-batch/README.md) · [第二母版](replacement-wheel-transfer/README.md) |
| 车标 | [真实 Porsche 车标与反光](production-proof/badge/README.md) | [盾形车标百条](replacement-badge-batch/README.md) · [近景跟踪](replacement-badge-closeup/README.md) |
| 车型 | [草坡行驶镜头的真实车身迁移](cross-master-followup/model/README.md) | [同一真车的室内绕拍](three-case-followup/model/README.md) · [历史多视角实验](replacement-model-multiview/REPROJECTION.md) |
| 环境 | [中近景遮挡与车窗联动](production-proof/environment/README.md) | [实景远景素材库](replacement-environment-library/README.md) |
| 天气 | [真实动态雨与飞水错时对照](production-proof/weather/README.md) | [海岸远雾百条](replacement-weather-batch/README.md) |
| 光照 | [黄昏和定向路影](quality-round/light-lamp/README.md) | [车身补光百条](replacement-light-batch/README.md) |
| 车灯 | [尾灯编解码及落地溢光](quality-round/light-lamp/README.md) | [隔离 CPU 编解码回执](quality-round/cpu-vae/README.md) |

## 按技术问题查复现

| 研究问题 | 入口 |
| --- | --- |
| 如何接入自产视频和无附带信息的外部 MP4 | [双入口换漆实测](dual-video-intake/README.md) |
| 如何编辑原 H3 潜变量及隔离权重 | [局部潜变量](latent-paint/README.md) · [潜变量迁移](latent-transport/README.md) · [权重探针](weight-probe/README.md) |
| 如何让模型读取白模、骨架、面部朝向和其他结构条件 | [结构控制](structure-controls/README.md) · [ControlNet 实验](controlnet/README.md) |
| Hypit 如何处理时间线和原声 | [原生 Hypit](hypit-native/README.md) · [转场与局部构建](../lienyu-h3-ad-workbench/research-cards/README.md) |
| 如何核算真实调用、时间和费用 | [用量和成本](cost-audit/README.md) · [混合订单先导验证](mixed-order-pilot/index.html) |
| 怎么组织历史的三色返工试验 | [首轮三色返工](paint-retake/README.md) · [蓝车机盖](blue-hood-fix/README.md) · [漆面材质](paint-material-refine/README.md) · [部件细节](paint-detail-finish/README.md) |
| 怎么诊断门板上的亮带和色块 | [反射 A/B](paint-physics-ab/README.md) · [B 方案分层](paint-b-refinement/README.md) · [门板强度](paint-b-door/README.md) · [分别写入底色和反光](paint-b-door-directions/README.md) · [窄亮带连续性](paint-b-band/README.md) |
| 如何对照图像分支的协作者实验 | [图像调色复现](../lienyu-h3-ad-workbench/paint-qualification/image-palette-pilot/README.md) |

## 演示与本机归档

- [2026 年 12 月 3 日离线发布包](https://github.com/AAAAyano206/video-ad-research/releases) 保留历史发版样片。查看最新车漆百条请使用 [离线工作台](../automotive-ad-offline-demo/index.html)。
- [早期 50 条潜空间工作台](../automotive-ad-latent-demo/index.html) 保留了当时的成片、质检问题和批量回执。
- 原实验电脑的早期百条、三色返工、蓝车机盖、车漆材质和部件细节演示在 `.research-archive/legacy-demos/`。协作者输入在 `.research-archive/collaborator-inputs/`。这两个本机目录用于重放和取证。
- `.runtime/` 保存运行产物、模型回执和实验输入。各复现脚本会声明所需的本机素材。
