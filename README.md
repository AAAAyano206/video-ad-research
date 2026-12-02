# 汽车广告潜空间编辑与 Hypit

用同一条广告母版派生不同车型、人物、时间和环境的样片，同时保留剧情、运镜、未编辑镜头与相关声音。目标是减少高耗时的视频模型调用，用更少的时间和 token 支持**每天 5 条精细广告样片和 800 条流水线变体**。统计交付量时，分别记录实际导出、技术校验、整片审片和业务签收。

## 打开潜空间工作台

[打开 1 条母版和 50 条变体](汽车广告演示/index.html)。也可以下载[潜空间离线 ZIP](汽车广告演示-中间段是潜空间生成的.zip)，解压后打开 `index.html`，按车型、车漆和环境筛选，与同一母版同步播放。

这批实测在原 H3 的视频 VAE 潜空间里组合车身、车漆和环境，再用 Hypit 拼回 18 秒广告。50 条变体的开场及收尾共 **14,400 帧**与母版逐帧一致，整条解码音轨均一致。**51 份文件通过技术核验**。三时点抽查发现 **20 条画面需修**，其余 **30 条待独立整片审查**。人物替换、独立时段替换和日吞吐目标仍需要实测。[同秒对比](汽车广告演示-中间段是潜空间生成的/batch-comparison.jpg) · [逐条回执](汽车广告演示-中间段是潜空间生成的/batch-evidence.json) · [问题分组](h3-live-studio/evidence/latent-cost-audit/routing-diagnostic.json)

和历史的同订单对照相比，六秒车镜的计算耗时中位数从 **21.985 秒降到 3.717 秒**，50 个派生订单的新输入文本从 **10,775 个 token 降到 0**。旧母版和 18 条已有供体的制作、编码、组片、返工和审片分别记账。[耗时与 token 核算](h3-live-studio/evidence/latent-cost-audit/metrics.json) · [成本情景](h3-live-studio/evidence/latent-cost-audit/cost-scenarios.jpg)

## 看实验和证据

| 研究问题 | 入口 |
| --- | --- |
| 潜变量怎样控制车身、漆色和环境 | [批量编辑实现](h3-live-studio/engine/latent_ad_batch.py) · [本轮车漆、天空及墙沿实测](research/latent-paint/) · [原 H3 VAE 画面解码](h3-live-studio/engine/latent_vae_remote.py) · [逐步潜变量写回对照](汽车广告演示-中间段是潜空间生成的/research.html) |
| Hypit 怎样定位受影响的时间段与声音 | [Hypit 时间线试验](research/hypit-native/) · [半秒叠化的逐帧对照](lienyu-h3-ad-workbench/research-cards/README.md) · [旧母版的在线改单镜](h3-live-studio/README.md) |
| 白模、骨架与面朝向怎样提供结构条件 | [结构控制实验](research/structure-controls/) · [ControlNet 分支实测](research/controlnet/) |
| 哪些模型内部干预可复用 | [原 H3 VAE 权重探针](research/weight-probe/) · [H3 条件包跨进程重放](batch-pipeline/README.md) · [注意力探针与真实写回](lienyu-h3-ad-workbench/attention-pilot/writeback/README.md) |
| 如何定位当前证据、通过条件与下一轮实验 | [图文研究手册](汽车视频广告技术验证报告.docx) · [研究方向和首页索引](PROJECT_PROGRESS.md) |

## 本机运行与研究归档

潜空间工作台可以离线回看。跑新实验时，潜空间解码沿用原 H3 视频 VAE 和 ModelArts 研究工作位，Hypit 在本地读取素材、计划、构建并验片。运行代码及回执说明在 [H3 工作台](h3-live-studio/README.md) 和各研究目录。Hypit 快照随附[上游许可](hypit-upstream-main/LICENSE)，用于本项目的内部研究。

旧提示语成片及演示整包留在本机 `.research-archive/`。历史脚本保留，原始条件包、模型权重和运行时文件也各留在指定归档。发布内容聚焦支持潜空间编辑、结构控制及 Hypit 结论的代码、指标、并排图和回执。
