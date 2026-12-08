# 跨母版与同单组合验证

这一轮从[九项质量复验](../quality-round/README.md)继续。把相似机位上的第二条人物母版、不同场景母版、轮毂可观测性与同一订单中的两项变更分开验证。报告逐条登记真实输出、源素材、冻结条件和失败原因。

- [离线原片与实际输出](index.html)
- [独立媒体与回执核验](verified.json) · [Chrome 本地实播](browser-playback.json)
- [统一技术验证报告](../report-archive/automotive-ad-technical-validation-report.docx) · [研究论文](../../automotive-ad-research-and-validation.docx)

| 试验 | 方法和回执 |
| --- | --- |
| 换车漆 | [第二母版与形状保护](paint/README.md) |
| 换副驾 | [第二座舱、遮挡、衣领与短时口形](person/README.md) |
| 林间光照 | [晚间外景、建筑灯和路影](scene/README.md) |
| 轮毂 | [跨母版可观测性与运动反例](wheels/README.md) |
| 同单处理两属性 | [轮毂 × 雨后路面或花田](composition/README.md) |

## 口径

原 H3 视频 VAE 产物、隔离权重和 Hypit 成片分别绑定指纹。用已有模型产物制作的片，记录为复用。额外的原 H3 编解码、Hypit 构建、局部像素处理和人工看片分别登记。自动技术过筛、媒体时轴和商业验收作为不同结果记录。

    python3 research/transfer-validation/build_review.py --verify-only

复核需要完整仓库、Python 3.11+、FFmpeg 和 FFprobe。它对照回执确认母版、对照和最终视频的指纹，检查音画时钟、原声和已登记的门槛结果。播放页可用 Chrome 从本地文件打开。实验内重新生成成片和中文同秒图使用原实验 Mac 上的 Hypit、归档和字体，ModelArts 运行原 H3 编解码。
