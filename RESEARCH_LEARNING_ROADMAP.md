# 潜空间编辑与 Hypit 的工程和论文阅读路线

这份书单围绕三个能亲眼检查的问题：开场与片尾是不是同一辆车，乘客是否从第一秒就已经坐好，以及导出的声音和画面是否兑现了订单。先用仓库内的正反例建立直觉，再看论文的方法和对照。外部论文的指标保留在其原始评测条件内。

## 先沿一条真实订单理解工程

| 想弄懂什么 | 工程入口 | 动手读什么 |
| --- | --- | --- |
| 用同一母版派生新车镜 | [九项复验工作台](research/quality-round/index.html) · [VAE 局部实验](research/latent-paint/) | 对照同一母版、供体和解码回执。分别登记去噪、VAE 解码和 Hypit 时间，检查车漆、车型及环境实际变动的部分。 |
| Hypit 怎样描述时间线和组件 | [Hypit 上游](https://github.com/hypit-ai/hypit) · [叠化、跨镜图层与局部构建](research/hypit-native/) | 从选择开场／收尾的两项参数出发，手绘三个镜头及时间点。重点查什么变化要回到 H3、什么变化只需重新绑定现成素材。 |
| 两个流的时钟怎么单独验证 | [FFmpeg 官方滤镜文档](https://ffmpeg.org/ffmpeg-filters.html) · [本工程有声音错位的原片与修正版](batch-pipeline/master-800/review/README.md) | 在文档查 trim、atrim、setpts、asetpts、concat。先猜短版第 9 秒应对应母版哪一秒，再看波形对照。只有剧本要求跟镜原声时，才使用这样的拼接规则。 |
| 怎么用证据驳回一条技术上正确的片 | [本工程 16 份成片的分层抽查](batch-pipeline/master-800/review/README.md) | 在同一行截帧上圈出尾翼、侧窗和尾灯。分别记录“看得出不同”“没有拍到该部件”“能够确认相同”。看不见车标时保留未知。 |

## 给三个研究问题各配一篇论文

**车在不同镜头里还是同一辆吗？** 读 CityFlow 的数据构成、车辆重识别任务和跨摄像头实验。它把观察到的车辆和身份关联起来，适合学习视角变化下怎样构造同车与近似车型的反例。城市道路追踪和汽车广告验明指定年款使用不同的业务真值。动手时先给一条开场、一条收尾、一位长得像的候选分别编号，写出哪些特征在两个视角均可见。[CityFlow 原文](https://arxiv.org/abs/1903.09254)

**怎样告诉生成器乘客的位置和姿势？** 读 ControlNet 中空间条件的输入、对照图及失效例。再看 VACE 官方工程接受的参考图、视频、掩码如何组织。练习时将驾驶位和副驾分别画出，注明哪些区域必须保留、哪些时点允许变化，再看原 H3 的真实对照。前一篇来自图像控制，后一篇提供另一种视频编辑实现，移植到本工程需要独立验证。[ControlNet 原文](https://arxiv.org/abs/2302.05543) · [VACE 原文](https://arxiv.org/abs/2503.07598) · [VACE 官方代码](https://github.com/ali-vilab/VACE)

**生产验收怎样拆成几个能回答的问题？** VBench 将视频生成质量拆为 16 个维度，含主体一致性、运动平滑度和时序闪烁。阅读各维度的定义与评测代码，为一条候选片分别填写目标、主体、运动、镜头变化和时间稳定性。项目仍要另外检查车标、内饰承诺、声音来源及真实地点。[VBench 原文](https://arxiv.org/abs/2311.17982) · [VBench 官方代码](https://github.com/Vchitect/VBench)

## 需要更深入时

- **追踪部件。** SAM 2 的视频预测示例可以为选定对象传播掩码。用它了解点、框和跨帧修正的关系。追踪到一块红色表面，还需要材料标注来区分玻璃反光和真实车漆。[SAM 2 论文](https://arxiv.org/abs/2408.00714) · [官方工程](https://github.com/facebookresearch/sam2)
- **省推理时间。** TimeRipple 研究视频扩散模型潜空间里的时空相关性。先看地址与相邻时空位置的对应，再问减少的是哪一段算子。与本工程“先完整算、再把局部值写回”的实验对读，才知道真正省算还差哪一步。工程计时需包含排队、数据搬运、成片与返工。[TimeRipple 原文](https://arxiv.org/abs/2511.12035) · [本工程局部写回](lienyu-h3-ad-workbench/attention-pilot/writeback/README.md)

## 原讨论里的三个 Gitee 工程

这三个工程均已有本地 Git 副本并核读过相应版本。对照时要区分协作者的训练小样与本工程在 ModelArts 原 H3 上生成的广告样片。

| 工程和核读版本 | 建议从哪里读 | 对我们的用途 |
| --- | --- | --- |
| [aigc-h3-latent · a32389c](https://gitee.com/hubinix/aigc-h3-latent/tree/a32389c3683a10682ee169751b92b2e4aa33da02) | 打开 [骨架运动对照](https://gitee.com/hubinix/aigc-h3-latent/blob/a32389c3683a10682ee169751b92b2e4aa33da02/docs/skeleton-motion-experiment.md)，比较直接输入骨架与从中间层搬运动作。 | 区分“给生成器看见一个姿势”和“让模型内部的差值代表那个动作”。 |
| [h3-image-controlnet · f5ca67f](https://gitee.com/hubinix/h3-image-controlnet/tree/f5ca67ffa757473022b3e24ed40a5a4d24fce3cb) | 比较 [训练日志](https://gitee.com/hubinix/h3-image-controlnet/blob/f5ca67ffa757473022b3e24ed40a5a4d24fce3cb/docs/training-diary.md)和[本地桥接实测](research/controlnet/)。 | 对照只调输出投影和完整分支训练，实际检查控制旁路，并核对与 H3 视频版本的权重形状。 |
| [audiospeed · 95540d8](https://gitee.com/hubinix/audiospeed/tree/95540d8f7d0049cbc5f02f7004650118d0acd7ae) | 比较[经验卡演进](https://gitee.com/hubinix/audiospeed/blob/95540d8f7d0049cbc5f02f7004650118d0acd7ae/skills/cards/capability_evolution.md)与本项目的转场交接实验。 | 学习把一次审片失败写成下一批可复用、能追溯版本的制作规则。 |
