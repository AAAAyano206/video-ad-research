# 汽车广告潜空间编辑与 Hypit

从同一条广告母版派生车漆、车型、人物和环境等变体，保留原剧情、运镜与未修改镜头。项目使用原 H3、ModelArts、隔离权重和 Hypit，目标是减少文生视频调用，支持**每天精细制作 5 条母版、流水线交付 800 条变体**。研究样片的技术筛查、整段审片与业务签收分别登记。

## 当前入口

| 场景 | 入口 |
| --- | --- |
| 阅读论文的方法推导、实验设计和结果 | [面向汽车广告批量派生的参考引导视频潜空间编辑](automotive-ad-reference-guided-latent-editing-paper.docx) |
| 阅读车型、轮毂、真实车标和乘员的结构替换论文 | [跨母版汽车广告的结构约束替换](automotive-ad-cross-master-structural-editing.docx) |
| 阅读环境、天气、受光和车灯的时序编辑论文 | [保持镜头时钟的汽车广告场景、天气与光照编辑](automotive-ad-scene-weather-lighting-editing.docx) |
| 展示核心技术与实片结果 | [8 页技术与结果 PowerPoint](automotive-ad-research-highlights.pptx) |
| 查九个方向的详细实验与原页码 | [统一技术验证报告](automotive-ad-research-and-validation.docx) |
| 看最近三项跨母版实片和回执 | [行驶车型、遮挡轮毂与窗光座舱](research/cross-master-followup/README.md) |
| 看九项已有完整样片、同秒图和校验回执 | [九项质量复验](research/quality-round/index.html) |
| 浏览各类别的实际成片 | [汽车广告离线工作台](automotive-ad-offline-demo/index.html) |
| 查历史实验、复现和原有分卷 | [进展账本](PROJECT_PROGRESS.md) · [研究目录](research/README.md) · [Word 归档](research/report-archive/README.md) |

**已验证基线**　九个方向各有整段代表样片通过相应技术校验。车漆在同一条六秒母版上完成 **100/100** 全量严格校验，返工 **17** 条，原 **83** 条文件保持一致。人物的新方法已验证同一机位下的两个身份。各例的验证边界见 [九项质量复验记录](research/quality-round/README.md)。

## Word 字体

论文和统一技术验证报告内嵌了 **Noto Sans SC** 的常规和粗体。若另一台电脑的 Word 仍提示缺失字体，请先退出 Word，安装仓库提供的同版字体，再重新打开文档。macOS 双击字体文件后点「安装字体」。Windows 右键字体文件后点「安装」。[常规字体](research/report-fonts/NotoSansSC-Regular.ttf) · [粗体字体](research/report-fonts/NotoSansSC-Bold.ttf) · [开源许可](research/report-fonts/OFL.txt)

## 离线播放

从 GitHub 的 `main` 下载后，双击 `automotive-ad-offline-demo/index.html`。离线工作台内有 **8 个分类母版入口、702 条变体**，母版文件按指纹去重为 **5 个**，包含页面、视频和海报。只需使用该工作台时，可以单独复制整个 `automotive-ad-offline-demo` 文件夹。九项质量复验页会引用仓库内的母版，使用它时请保留整个仓库的目录结构。

```sh
git clone --depth 1 --single-branch --branch main https://github.com/AAAAyano206/video-ad-research.git
```

## 代码与归档

- [H3 研究工作台](h3-live-studio/README.md) 记录潜变量编辑与实时改单镜的运行方式。[Hypit 上游快照与许可](hypit-upstream-main/LICENSE) 随仓库提供。
- [成本核算](research/cost-audit/README.md) 记录文字 Token、模型图执行时间、对照预算和实付对账口径。
- [研究目录](research/README.md) 按方向索引历史样片、试验回执、旧离线包与本机归档。[工程与论文阅读路线](RESEARCH_LEARNING_ROADMAP.md) 汇集学习材料。
