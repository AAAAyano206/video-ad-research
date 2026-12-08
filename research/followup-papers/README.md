# 汽车广告视频的三篇研究论文

作者李恩雨。三篇论文各以中文题名命名，含方法流程图、实际成片的同刻比较、原生 Word 公式、LaTeX 源式及可复算资料。

| 论文 | 本轮新增实验与主要结果 | 阅读与复现 |
| --- | --- | --- |
| 汽车广告车漆的参考引导潜空间编辑与批量验证 | 百条终版的色闪阈值余量；两母版的编码控制；林间 0、1、3、6 秩的四条实际 Hypit 成片；四类已知检测故障和校准后的窄边读数 | [Word](../../汽车广告车漆的参考引导潜空间编辑与批量验证.docx) · [LaTeX](../paper/equations.tex) · [编码与隔离秩成片](../paper/closure/README.md) · [故障与百条余量复算](../paper/validation-faults/README.md) |
| 汽车广告视频的跨母版结构替换与时序保真 | 两条 Hypit 前轮遮挡次序成片；固定帧对的双轮角步；两母版与两虚构供体的既有四格；真实车标像素尺寸与 23 张车型留出照片 | [Word](../../汽车广告视频的跨母版结构替换与时序保真.docx) · [LaTeX](structure-equations.tex) · [新增样片与各方向数据](../followup-structure/closure/README.md) |
| 汽车广告环境、天气与光照的时序一致编辑 | 两轮六条 Hypit 飞水成片，区分旧窄窗的遮挡和新的可见地面；四条归档湿路尾灯的强弱和暗段复算 | [Word](../../汽车广告环境、天气与光照的时序一致编辑.docx) · [LaTeX](scene-equations.tex) · [新增成片、协议和逐帧数据](../followup-scene/closure/README.md) |

本轮实际生成 **12 条 Hypit 对照**，复用已登记母版与模型产物。车漆新执行 **3 次隔离 ModelArts CPU 原 H3 视频 VAE 解码**。完整 H3 主模型视频采样和生产 NPU 新作业均为 **0 次**。正文按各案标明新导出、归档复算、定量负对照及留出照片。实物色号、独立人评、大角度与跨姿态样本、持续多母版端到端交付和实付成本仍需对应实测。

[统一技术验证报告](../../automotive-ad-research-and-validation.docx) · [项目进展](../../PROJECT_PROGRESS.md)
