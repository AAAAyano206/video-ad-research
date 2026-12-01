# 在新转场模板上检验知识卡

任务是只更换广告末镜的红车或蓝车，并在渲染前预测哪几帧画面要更新。研究采用胡斌推荐的 [audiospeed 能力演进规则](../../../h3-research-references/audiospeed/skills/cards/capability_evolution.md)，保存历史卡、限定当前卡的适用范围，并让执行者只读取处理此任务所需的材料。上游工程版本为 `95540d8`。

[旧版卡](library/tail-visual-range-v1.json) 记录硬切规则。[当前卡](library/tail-visual-range-v2.json) 来自[一秒叠化实验](../hypit-transition-pilot/isolated-encode/results/score.json)。新模板把叠化改成了 12 帧，视觉素材仍取自原 H3。独立 AI 执行者用当前卡和[冻结的模板](half-second/template/ad.svml)给出预测，同时程序独立计算，在运行 Hypit 之前[封存两份预测](results/before-build.json)。

| 帧数口径 | 选中真实变化帧 | 漏算 | 多算 |
| --- | ---: | ---: | ---: |
| 程序读取当前卡及模板 | 144 | 0 | 0 |
| 独立执行者读取当前卡及模板 | 144 | 0 | 0 |
| 套用历史硬切规则 | 132 | 12 | 0 |
| 照抄一秒叠化的起始帧 | 144 | 0 | 12 |

[正式原生构建](half-second/README.md)用 Hypit 0.3.3 合成两次。对比 420 对编码前图像，第 276–419 帧发生变化，全片 PCM 一致。以上两种错误规则按实测像素评分。新版本、改声音、来源摘要变化的适用范围检查采用三个模拟输入。端到端时间和人员复核工作量仍待测量。

[逐帧结果](results/score.json) · [红蓝对照图](results/comparison.jpg) · [独立读卡原始回答](results/fresh-executor.json) · [素材与来源摘要](results/source-lock.json)
