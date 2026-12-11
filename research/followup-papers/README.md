# 汽车广告视频的三篇研究论文

作者李恩雨。三篇论文各以中文题名命名，含方法流程图、实际成片的同刻比较、原生 Word 公式、LaTeX 源式及可复算资料。

## 奔驰实拍在论文正文中的位置

三篇论文引用同一条奔驰 380 SL 侧后实拍，共 6 秒、144 帧。车漆论文在第 2 节登记素材和分母，在第 3–4 节说明单点门控、交付补偿及覆盖率口径，在第 6.2 节比较四版出片，并把漏色归因接到编码对照。后半段非高光窗沿覆盖率 P10 从 88.9% 提到 91.4%。结构论文把固定车身的换漆纳入第 3.1 节的保护方法与第 4.6 节的成片回读，检查末帧黑边和全段尾灯。环境、天气与光照论文在第 3 节说明反光保持的量测，在第 4.1 节将原片树影和亮带对照放在博物馆的新背景反光实验旁边。各篇讨论沿用同一素材分母和已发布的作业回执。 [固定版本的实片、放大图与逐帧回执](https://github.com/AAAAyano206/video-ad-research/blob/c58197a93a8306d0ea65e039bf7204774778d760/research/dual-video-intake/README.md#奔驰窗沿覆盖目标复验)

## 既有复审修订

四角色复审后，实际补做了[双母版首轮换漆](recheck-paint/README.md)、[动态真车标三臂](recheck-badge/README.md)、[第二条湿路母版的同步与迟排](recheck-scene/README.md)、[匿名抽帧模型评阅](recheck-blind/MODEL-PILOT.md)与[专属池计费核验](recheck-cost/README.md)。车漆预登记的 4 单均通过技术首轮；蓝绿色样片的窗沿、轮拱和侧裙仍可见原色。新飞水保留首轮保护退回及匹配基线复验。三个评分者的完整视频播放次数和真人评分人数均为 0。实际付款字段按费用中心无明细返回登记。

| 论文 | 评审修订的主要结果 | 阅读与复现 |
| --- | --- | --- |
| 汽车广告车漆的参考引导潜空间编辑与批量验证 | 海岸同一母版首轮 83/100，17 单筛选返工后终版 100/100；900 个预定配对用于组内可辨性；增加宝石红 001 的参考来源图和亮光残差复算 | [Word](../../汽车广告车漆的参考引导潜空间编辑与批量验证.docx) · [LaTeX](../paper/equations.tex) · [亮光与入口补偿复算](../paper/peer-review/README.md) · [既有隔离秩成片](../paper/closure/README.md) |
| 汽车广告视频的跨母版结构替换与时序保真 | 轮辐方向按共同端点分别比较原 VAE 往返和实拍辅助最终交付；复算真车标三臂；补齐 23 张车型留出照片的公开操作 | [Word](../../汽车广告视频的跨母版结构替换与时序保真.docx) · [LaTeX](structure-equations.tex) · [固定帧对、车标和车型复算](../followup-structure/peer-review/README.md) · [各方向既有成片](../followup-structure/closure/README.md) |
| 汽车广告环境、天气与光照的时序一致编辑 | 固定湿路和雨层，比较二维引导、加原 H3 VAE、再加秩三；飞水按可见路面和迟排窗重算 | [Word](../../汽车广告环境、天气与光照的时序一致编辑.docx) · [LaTeX](scene-equations.tex) · [实测三臂成片、图与回执](../paper/module-attribution/README.md) · [飞水复算](../followup-scene/peer-review/README.md) |

本轮评审修订新增 **1 次原 H3 隔离 CPU VAE 解码**，实际重建 **3 条 Hypit 对照**，其中 2 条与各自历史输出逐字节一致。完整 H3 主模型视频采样和生产 NPU 新作业均为 **0 次**。上一轮论文补充实验累计 12 条 Hypit 对照和 3 次隔离 VAE 解码，分别在对应章节留档。绝对色号、独立人评、大角度与跨姿态样本、持续多母版端到端交付和实付成本仍需对应实验。

[四角色复审记录](rereview-notes.md) · [公开复核与环境锁](reproduce/README.md) · [证据指纹](reproduce/evidence-manifest.json) · [三篇 Word 指纹](reproduce/manuscript-manifest.json)

[统一技术验证报告](../../automotive-ad-research-and-validation.docx) · [项目进展](../../PROJECT_PROGRESS.md)
