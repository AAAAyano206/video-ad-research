# 同母版天气研究

使用六秒海岸母版和 ModelArts 原 H3 Ref2VA 的海雾参考，验证不同位置、厚度和变化速度的雾能否跟随原运镜。独立检查原 H3 归档里的三个雨后湿路供体，验证保住接地和阴影的近路面编辑。当前输出为编辑引导和核验回执。Hypit 正式成片须等研究工位实际运行后登记。

## 海雾可辨性

雾的颜色和基础光学响应来自原 H3 参考图。参照图的亮度由实际六秒母版的海平线、护栏和车身遮挡重新定位。在线性光空间按透射量叠加雾光。雾层跟随海平线估计的位置，有地平线雾带、贴海面雾、高起雾、厚层雾和断续雾五种分布。雾气在护栏以外，车身、路面和原阴影保持在保护区。

第一轮按五种空间形态、五个雾团中心与四档峰值各取组合，在七个相同时点核验 **4,950 对**。有 **4,760 对**达到既定可辨标准，**190 对**太接近。标准是远景图中平均每通道差达到 4/255 的像素面积，在至少半数测量时点覆盖 5%。从形态、位置和浓度组合直接展开会把部分肉眼很像的输出算成不同方案。[五种引导同秒图](evidence/fog-guide-comparison.jpg) · [第一轮量测](evidence/guide-audit.json)

第二轮从 **300 组**候选按同一标准选出 **100 组**。同一母版归一尺度共有 **35 组稳定、34 组消散、31 组靠近**的雾量曲线。七时点最小可辨面积中位数 **5.222%**。将每条扩成完整 **144 帧**连续引导后，逐帧复测发现一对只有 **4.806%**，换一组较厚的滚雾候选，再测全量，**4,950/4,950 对**通过。最接近的一对可辨面积 **5.028%**。区域统一为原画面上方 200 行，衡量前缩放为 **72×25**。当前数字记录引导图差异。实际成片需要检查雾层是否连续、画面及声音是否稳定，并复测 VAE 和 Hypit 之后的区别。[入选订单](evidence/candidate-pool.json) · [全帧筛选与失败例](evidence/initial-full-guide-audit.json) · [复核](evidence/full-guide-audit.json) · [最终最接近三对同秒图](evidence/weakest-pair-comparison.jpg)

## 雨后湿路与原轮胎接地

核对原 H3 归档 12107、12108、12109 的视频与作业历史。三条来自不同机位与车辆，都能见到湿路光泽和车体反射。只量取可见路面颜色，母版使用自己的天空、轮胎接地点和路面纹理推导潮湿后的漫反射压低和浅镜面。第一版把接地区过度提亮，车看起来浮起。第二版保护轮胎接地区和底盘暗带，保留了接地，路面只有较浅光泽，与供体的镜面反射仍有差距。本次未获得可对齐的雨滴、积水、水花或车身水迹供体。[原 H3 湿路供体图](evidence/wet-road-donors.jpg) · [第一版失败图](evidence/wet-initial-rejected.jpg) · [修正同秒图](evidence/wet-guide-comparison.jpg) · [实际控制回执](evidence/wet-control.json)

一条方向光反射备选将母版天空按路面视角投影，暗部保留车接地。道路白线的初稿出现亮晕，第二次用局部中值估计白线下面的路面亮度，并减弱白线上的补光。备选仅生成 CPU 引导，暂用浅湿路版本进入原 H3 VAE 两条试样。[方向光备选同秒图](evidence/wet-directional-guide.jpg) · [备选回执](evidence/wet-directional-control.json)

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

先审看两条实际成片的整段反射和雾，逐时刻检查车窗、轮毂、护栏、原声与保护区。正式百条可使用同一入口的 `--all-fog` 选项，按已筛选的 100 条引导实跑。按此前同尺寸模型作业估算，独立参考逐单编码及解码需要 **101 次编码、101 次解码**，合计约 **25–31 分钟模型机时**。实际端到端还包括本地写盘、ModelArts 传输、Hypit 输出和坐标时序验收。
