# 两篇专题研究论文

作者李恩雨。两篇论文按研究问题独立成文，分别附成片、同秒图、可编辑 Word 公式和同编号 LaTeX 源式。两篇的共用主线是固定母版的镜头和声音，按真实参考或原 H3 参考建立局部引导，通过原 H3 视频 VAE 差分和有回执的隔离等效补偿处理，再用 Hypit 输出或读取实际交付视频。

| 论文 | 研究问题 | 本轮证据 | 阅读与复现 |
| --- | --- | --- | --- |
| 跨母版汽车广告的结构约束替换 | 车型、轮毂、真实车标和副驾的结构能否保持相应轨迹、遮挡与配光 | 复核四类归档病例，新增同几何、同原声的三条 Hypit 车标相位对照。同步相关 0.9868，错时 0.8662 和 0.7706 | [Word](../../automotive-ad-cross-master-structural-editing.docx) · [LaTeX 源式](structure-equations.tex) · [实验和成片](../followup-structure/README.md) |
| 保持镜头时钟的汽车广告场景、天气与光照编辑 | 近远景视差、车轮水花、定向落影和灯光脉冲在最后成片中如何随源运动和目标指令变化 | 实际解码 13 条归档成片，完成四组配对复算。雨的首段近轮信号弱，位置诊断看到更外侧尾迹。海雾百片实测省去 23 次逐单编码，补光强弱 50 对复算均未达到共享容差 | [Word](../../automotive-ad-scene-weather-lighting-editing.docx) · [LaTeX 源式](scene-equations.tex) · [协议、图和逐帧数据](../followup-scene/README.md) |

本轮新增原 H3 主模型和视频 VAE 作业均为 0 次。结构篇的车标对照由 Hypit 新导出，场景篇按冻结设置读取既有 Hypit 输出并新增像素复算。项目归档中的编解码、配对和批次耗时维持各自原有口径。试验范围是有原始素材、对照和可检验信号的登记镜头。

[车漆论文](../../automotive-ad-reference-guided-latent-editing-paper.docx) · [统一技术验证报告](../../automotive-ad-research-and-validation.docx) · [项目进展](../../PROJECT_PROGRESS.md)
