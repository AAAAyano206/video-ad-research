# 同母版天气研究

使用六秒海岸母版和 ModelArts 原 H3 Ref2VA 的海雾参考，验证不同位置、厚度和变化速度的雾能否跟随原运镜。远海雾批已有 **1 条母版＋100 条真实变体**，另单独验证雨后浅湿路、近处接地和阴影。

## 百条海雾实际交付

**实片独立复读 100/100，技术筛查 100/100，4,950/4,950 对实际成片达到冻结的差异门槛。** 每条六秒、每秒 24 帧、共 144 帧，原母版音轨逐样本一致。最接近的一对可辨面积 **5.056%**，略高于冻结的 **5%** 门槛。实际配对检查使用每帧上部固定远景带，与下文的引导对照采用同一采样口径。[百条成片同秒图](evidence/weather-100-same-second.jpg) · [最终回执](evidence/weather-100-summary.json)

离线包解压后打开 `index.html`，可切换一条原 H3 母版与 100 条实际 Hypit 变体，双片定位到 **5.58 秒**。 [海雾百条离线样片 ZIP](https://github.com/AAAAyano206/video-ad-research/releases/download/far-fog-grid-20261203/automotive-far-fog-100.zip)

先为 **35 条**在校准范围内的订单试跑共享雾参考潜变量。10 条未通过当批质量或差异门槛，走原 H3 VAE 独立编码。第一遍百片导出后，技术筛查已全过，还有两对实片太接近。两对中的早先共享成片退回同一条独立编码规则，保持其余 **98 条**文件逐字节一致，再做全批复核。两条返工从取回母版到 Hypit 出片墙钟 **86.719 秒**，重新逐文件验证并完成 4,950 对差异检查另用 **19.338 秒**。

最终保留 **23 条**共享潜变量，等价地少提交了 23 次逐单引导编码。全批实际 **77 次逐单编码**，共 **542.244 模型任务秒**。包括退回的候选在内实际进行了 **112 次解码**，共 **980.655 任务秒**，其中 100 次结果进入最终选中版本。Hypit 所有实测构建共 **286.728 秒**。从最初开始到最后复核约 **97 分钟**，含两次中断和研究工位恢复，按本次完整墙钟登记。派生新增文生视频 **0 次**。这些数字覆盖同一海岸的不同海雾，实际雨、雪、车身水迹和玻璃雨滴仍需独立验证。

## 海雾可辨性

雾的颜色和基础光学响应来自原 H3 参考图。参照图的亮度由实际六秒母版的海平线、护栏和车身遮挡重新定位。在线性光空间按透射量叠加雾光。雾层跟随海平线估计的位置，有地平线雾带、贴海面雾、高起雾、厚层雾和断续雾五种分布。雾气在护栏以外，车身、路面和原阴影保持在保护区。

第一轮按五种空间形态、五个雾团中心与四档峰值各取组合，在七个相同时点核验 **4,950 对**。有 **4,760 对**达到既定可辨标准，**190 对**太接近。标准是远景图中平均每通道差达到 4/255 的像素面积，在至少半数测量时点覆盖 5%。从形态、位置和浓度组合直接展开会把部分肉眼很像的输出算成不同方案。[五种引导同秒图](evidence/fog-guide-comparison.jpg) · [第一轮量测](evidence/guide-audit.json)

第二轮从 **300 组**候选按同一标准选出 **100 组**。同一母版归一尺度共有 **35 组稳定、34 组消散、31 组靠近**的雾量曲线。七时点最小可辨面积中位数 **5.222%**。将每条扩成完整 **144 帧**连续引导后，逐帧复测发现一对只有 **4.806%**，换一组较厚的滚雾候选，再测全量，**4,950/4,950 对**通过。最接近的一对可辨面积 **5.028%**。区域统一为原画面上方 200 行，衡量前缩放为 **72×25**。当前数字记录引导图差异。实际成片需要检查雾层是否连续、画面及声音是否稳定，并复测 VAE 和 Hypit 之后的区别。[入选订单](evidence/candidate-pool.json) · [全帧筛选与失败例](evidence/initial-full-guide-audit.json) · [复核](evidence/full-guide-audit.json) · [最终最接近三对同秒图](evidence/weakest-pair-comparison.jpg)

## 雨后湿路与原轮胎接地

核对原 H3 归档 12107、12108、12109 的视频与作业历史。三条来自不同机位与车辆，都能见到湿路光泽和车体反射。只量取可见路面颜色，母版使用自己的天空、轮胎接地点和路面纹理推导潮湿后的漫反射压低和浅镜面。第一版把接地区过度提亮，车看起来浮起。第二版保护轮胎接地区和底盘暗带，保留了接地，路面只有较浅光泽，与供体的镜面反射仍有差距。本次未获得可对齐的雨滴、积水、水花或车身水迹供体。[原 H3 湿路供体图](evidence/wet-road-donors.jpg) · [第一版失败图](evidence/wet-initial-rejected.jpg) · [修正同秒图](evidence/wet-guide-comparison.jpg) · [实际控制回执](evidence/wet-control.json)

一条方向光反射备选将母版天空按路面视角投影，暗部保留车接地。道路白线的初稿出现亮晕，第二次用局部中值估计白线下面的路面亮度，并减弱白线上的补光。备选仅生成 CPU 引导，暂用浅湿路版本进入原 H3 VAE 两条试样。[方向光备选同秒图](evidence/wet-directional-guide.jpg) · [备选回执](evidence/wet-directional-control.json)

## 两条实际成片

在 ModelArts 原 H3 VAE 上分别编码母版与两条引导。对匹配的潜空间差值做隔离秩三补偿，之后各解码完整画面，再由 Hypit 生成带原声 MP4。两条各 **144 帧**、24 fps、6 秒，实际原 PCM 音频逐样本一致。五个技术检查均通过，业务整片验收待确认。待测试的百条引导不会计入此处的交付数。[同画幅原 H3 母版](evidence/comparison-master.mp4) · [实际作业回执](evidence/pilot-result.json)

| 实际样片 | 目标区 RGB 均差 · 原片→成片 | 保护区逐帧 RGB 均差 P95 | 目视结果 |
| --- | --- | --- | --- |
| [厚海雾成片](evidence/mist-072.mp4) | 19.052→2.141 | 车身 1.316，护栏 0.909 | 雾带沿海平线保留，开头岩壁细看有细颗粒；[同秒图](evidence/mist-072-comparison.jpg) |
| [浅湿路成片](evidence/wet-001.mp4) | 11.195→1.996 | 车身 1.300，接地 1.268 | 车轮贴地、车道线保住，路面只有微湿反光；[同秒图](evidence/wet-001-comparison.jpg) |

单工位实测 **84.072 秒**，复用事先由 Hypit 生成的母版对照。母版共用 VAE 编码和解码 **18.064 任务秒**，厚海雾和浅湿路分别 **15.083、15.072 任务秒**，两条实际 Hypit 同批构建 **4.684 秒**。派生阶段新增文生视频 **0 次**。该读数是本次单镜头两条实测，不用于推算正式天气端到端产能或计费。

**厚雾岩壁颗粒对照。** 保留同一次原 H3 解码和隔离秩三，取经配准雾目标提供的细纹理，限制修正量，只作用于浓雾中被明显提亮的区域。把同一订单交给 Hypit 再导出一次。开头 24 帧的雾化岩壁高频 RGB 残差 **2.768→1.890，减少 31.7%**，车身保护 P95 **1.316→1.310**，全部 144 帧的原声和自动门槛再次通过。本次新增 Hypit **4.168 秒**、新增 ModelArts **0 次**。放大图仍能看到比目标雾带更粗的少量颗粒。该修正版属于同一厚雾订单。[局部 A/B](evidence/fog-ridge-comparison.jpg) · [最终修正版完整片](evidence/mist-072-refined.mp4) · [真实回执](evidence/fog-detail-ablation.json)

## 复跑

命令从仓库根目录执行，运行产物存放在 `.runtime/replacement-weather-batch/`。

```sh
uv run --offline --python 3.12 --with numpy --with opencv-python --with Pillow python research/replacement-weather-batch/prepare.py
uv run --offline --python 3.12 --with numpy --with opencv-python --with Pillow python research/replacement-weather-batch/select_pool.py
uv run --offline --python 3.12 --with numpy --with opencv-python --with Pillow python research/replacement-weather-batch/select_pool.py --build-top 100
uv run --offline --python 3.12 --with numpy --with opencv-python --with Pillow python research/replacement-weather-batch/wet.py
uv run --offline --python 3.12 --with numpy --with opencv-python --with Pillow python research/replacement-weather-batch/verify_guides.py
uv run --offline --python 3.12 --with numpy --with opencv-python --with Pillow python research/replacement-weather-batch/replace_close_recipe.py --replace mist-041-approaching
uv run --offline --python 3.12 --with numpy --with opencv-python --with Pillow python research/replacement-weather-batch/verify_guides.py
```

已协调且空闲的研究工位满足原 H3 VAE 平铺内存，并保持原进程和权重时，执行实际 VAE 编解码、隔离秩三与 Hypit。

```sh
uv run --offline --python 3.12 --with numpy --with opencv-python --with Pillow python research/replacement-weather-batch/deliver_batch.py --name pilot --orders mist-072 wet-001 --workers 4
```

正式百条可使用同一入口的 `--all-fog` 选项，按已筛选的 100 条引导实跑。按此前同尺寸模型作业估算，独立参考逐单编码及解码需要 **101 次编码、101 次解码**，合计约 **25–31 分钟模型机时**。实际端到端还包括本地写盘、ModelArts 传输、Hypit 输出和坐标时序验收。

## 减少天气引导编码的实测和待验方案

**同一原 H3 VAE 的独立留出对照。** 厚海雾和历史薄海雾使用了字节完全相同的中性视频和 VAE 潜变量。只从母版和厚海雾的原始编码相减得到一个潜空间变化，再从可见的雾量、背景亮度与位置计算每格放大倍数。计算完成后读取历史薄海雾独立原 H3 编码，比较预测差值与真实差值。两边的光学字段对比各自冻结引导，与 VAE 的 47 个时间槽对齐的像素差为 **0**。[数组和模型回执](evidence/shared-fog-plan.json)

| 用同一厚雾潜变量方向估计独立薄雾 | 浓雾核心相对误差 | 整个编辑支持区相对误差 |
| --- | ---: | ---: |
| 全局同一倍数 | 44.76% | 48.50% |
| 逐网格按光学雾量缩放 | 36.52% | 45.89% |
| 逐网格按雾量和背景对比缩放 | 36.16% | 45.68% |
| 先看留出真值，并为每格求最接近的倍率（0–1.45） | 32.84% | 36.90% |

相对误差是残留的潜变量距离除以独立编码距离。连事后知道真值的倍率都留下约三分之一核心差异，说明同一个变化方向难以完整描述两种雾形。为解释为什么截图可能让人误判，另在**已出片的视频画面**做了颜色诊断，在浓雾区与实际独立薄海雾成片的逐帧平均 RGB 差中位数 **17.47→1.98**。这张诊断图解释外观有机会接近。它没有送去做 VAE 派生，也没有计入 Hypit 成片。[代理诊断同秒图](evidence/one-anchor-rgb-proxy.jpg) · [诊断数据](evidence/one-anchor-rgb-proxy.json)

**两条低调用待验订单。** 将刚才作留出真值的薄海雾纳入第二个实际编码参考，按每格光学需求在中性、较浅和较强响应间插值，再按原来边界施加隔离秩三。目标为 **mist-071**（同位置减浓度）、**mist-075-clearing**（偏右且逐渐消退），两条 144 帧引导的中位可辨面积 **16.25%**。两份计算出的潜变量已写盘，待在原 H3 上实际解码。雾量超过两个参考覆盖范围的目标亮度变化分别约 **0% 和 5.17%**。本轮编码、解码新调用均为 **0**。[两个目标的同秒引导](evidence/two-registered-fog-guides.jpg) · [候选哈希与边界回执](evidence/shared-fog-plan.json)

**百条中的覆盖边界。** 将同一对真实参考的覆盖范围逐条对比，按 8% 外推预警线，现有 **58/100** 条落在预警线以下。其余 **42 条**需要额外参考或逐条编码。只用 CPU 选出的四个补充参考，在其光学字段实际可用的假设下，把范围推算到 **71、80、89、96 条**；四份参考尚未进行 H3 VAE 编码，范围筛查之后还要过真解码和成片验收。

下列三条命令分别生成本地候选、跑两个独立编码对照、验证共享参考后真实解码的两条成片。后两条须使用已分配的空闲研究工位。比较冻结同一母版、VAE、画幅、隔离秩三、Hypit 编码档和原声。两路都须通过既有保护及时间筛查。共享成片的目标 RGB 均差较独立对照最多增加 0.75，目标区共享与独立成片的逐帧 RGB 均差 P95 须在 3 以内，两条共享成片还须保有至少 5% 的差异面积。随后审看原速完整片。两条都过关才值得扩大到覆盖稳定的一组。

```sh
uv run --offline --python 3.12 --with numpy --with opencv-python --with Pillow python research/replacement-weather-batch/shared_fog.py
uv run --offline --python 3.12 --with numpy --with opencv-python --with Pillow python research/replacement-weather-batch/deliver_batch.py --name fog-bank-direct --orders mist-071 mist-075-clearing --workers 4
uv run --offline --python 3.12 --with numpy --with opencv-python --with Pillow python research/replacement-weather-batch/verify_shared_fog.py --direct-run fog-bank-direct --workers 4
```

## 两条共享编码的实际 A/B

对 `mist-071` 和 `mist-075-clearing` 分别真跑独立编码、解码与 Hypit，再用已经准备的共享潜变量实际调用原 H3 VAE 解码和 Hypit。**2/2** 通过固定的匹配质量门槛，原声逐样本一致。共享与独立成片差异的全帧 P95 分别 **1.950、2.940/255**，对各自引导的误差增加 **0.070、0.155/255**。两条共享版的实际可辨面积中位 **17.08%**。

独立路线不计共用中性输入，新模型任务为 **2 编码＋2 解码，30.145 秒**。复用两份已验证编码参考的新任务为 **0 编码＋2 解码，16.056 秒**。其中两份编辑潜变量用共享母版压缩差值实传到 ModelArts，组上传、解码和回取 **21.597 秒**，服务器重建输入后哈希逐份一致，原 H3 常驻进程未动。共用参考复用范围仍需检验，每批先按逐单真实输出登记。 [两路完整回执](evidence/shared-actual-pilot.json) · [同位置变化图](evidence/mist-071-bank-side-by-side.jpg) · [消退变化图](evidence/mist-075-clearing-bank-side-by-side.jpg)
