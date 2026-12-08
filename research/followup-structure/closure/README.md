# 局部结构替换的对照补验

本轮增加一组**实际 Hypit 双臂出片**，另复算已交付的双轮、两母版座舱与真实车标。新增 **2 条 Hypit 成片**，原 H3 主模型和 VAE 均 **0 次**。实验继续使用归档中已通过指纹核对的原 H3 模型产物。

## 近侧前轮的前后景次序

固定一个原 H3 车身、已注册的近侧前轮、同一路面推得的轮角、原 VAE 执行后已有的画面和原音。保护组保持原前景。错序组只在归档前景与轮面相交的区域叠上轮辐材质，模拟把轮面错误地画到树干或路牌前。编码前两臂在受限区域以外的节目像素相同。新两臂用同一 CRF 12，经 Hypit 实际输出 **144 帧、24 fps、576×384**，重解码核对原声。两条组建时间 **5.66 秒**，含 **6 个本地操作**，不包含前置生成、VAE 或历史准备耗时。

| 重叠区实测，8 位 RGB MAE | 核心帧数 | 保护顺序 P50／P95 | 错误顺序 P50／P95 |
| --- | ---: | ---: | ---: |
| 所有原协议登记的前景核心帧 | 15 | 2.65／3.27 | 36.10／64.26 |
| 主遮挡段内 | 8 | 1.94／2.59 | 32.70／66.31 |

15 个时点均有至少 20 个核心像素，合计 27,518 个像素帧。比较基准为同一母版既有的实际 Hypit 出片。受干预帧的核心之外，两新臂的全画幅背景逐帧均差 P95 为 1.89/255。另有 129 帧编码前完全一样，整帧均差 P95 为 2.01/255。两个读数保留了编码传播的实际差异。检验支持正常前后景次序对本镜头的重要性，遮挡中的绝对物理相位仍没有直接画面标注。错序组是故意构造的负对照。

[实际正片](evidence/occlusion-protected.mp4) · [实际错序片](evidence/occlusion-wrong-order.mp4) · [同秒放大](wheel-occlusion-comparison.jpg) · [冻结协议](wheel-occlusion-protocol.json) · [实际出片与测量回执](wheel-occlusion-results.json)

## 独立原 H3 双轮的固定帧对复算

读取另一条独立原 H3 母版的已交付比较。母版分辨率为 576×384，以真实参考潜变量和 Ref2VA 生成，原成片没有再贴实拍轮面。对均摊角步和按原路面变化分配角步的两条实际 Hypit 变体重新解码。帧号取两条原回执共同合格的固定集合，按冻结几何和第五角谐波回读，保持各轮固定分母；方向和角步参考是母版自己通过路面校验的独立轮辐读数。两种输出和母版同一原声。

| 轮位 | 同一批可测帧对，均同向 | 中位角步误差 | P95 角步误差 |
| --- | ---: | ---: | ---: |
| 近侧前轮 | 49 | 7.75° → 1.77° | 10.32° → 4.61° |
| 近侧后轮 | 66 | 7.48° → 1.41° | 9.29° → 4.29° |

同一批帧对上方向均保持，误差改善来自角步大小和节奏分配。该证据不覆盖远侧轮、完全遮挡或未知结构，也不将已经登记的角步参照解释成真正标定的物理绝对相位。

## 两母版座舱交付读回

回读 **两条不同原 H3 母版 × 两个虚构供体**的四条已归档 Hypit 变体。分别核对全部 144 个显示时点和完整声音。每条变体的 48 kHz 立体声 PCM 指纹与对应母版相同，两母版指纹不同。四格的第 63 帧来自实际成片。现有 2×2 证据覆盖相近的固定右驾机位和两个已登记身份。各组合的可见器官、画幅和指标略有差异，座垫接触、换坐姿和下半身不足的范围继续逐例登记，未把四次使用当作四次独立寻找镜头或身份的实验。

[双轮和座舱读回图](archival-transfer-comparison.jpg) · [冻结协议](transfer-audit-protocol.json) · [逐对角步误差与媒体指纹](archival-transfer-results.json) · [双轮原并排视频](../../three-case-followup/wheel/dual-wheel-native-comparison.mp4)

## 真实车标的尺寸诊断

从同一真实 Porsche 车标最终成片重读 144 帧，按固定倍率缩小整个画面。已知配准位置下，以原分辨率成片的字标、跃马和条纹作对应参照，测量局部高频相关。它衡量空间采样衰减，不做品牌识别评分。

| 在画面上的车标宽度中位（像素） | 字标相关 P10 | 跃马相关 P10 | 条纹相关 P10 |
| ---: | ---: | ---: | ---: |
| 120.62 | 1.000 | 1.000 | 1.000 |
| 60.31 | 0.547 | 0.601 | 0.527 |
| 40.21 | 0.311 | 0.358 | 0.362 |
| 30.15 | 0.176 | 0.305 | 0.226 |
| 15.08 | 0.074 | 0.144 | 0.140 |

用既有 0.36/0.30/0.43 作为工程内对照检查时，60 像素档的三项均达线。约 40 像素档先失去字标和条纹的已登记证据。约 15 像素档三项均未达线。现有结果可据以筛选镜头，真实远摄变焦、跟踪误差、另一枚车标和曲面透视类型仍需独立试样。照片由 Tony from Wellington 摄影，Diego HC 裁切。[原照片与许可](https://commons.wikimedia.org/wiki/File:Porsche_emblem.jpg)

[同秒降采样放大图](badge-scale-comparison.jpg) · [冻结协议](badge-scale-protocol.json) · [各帧结构保真结果](badge-scale-results.json)

## 同车型两侧实拍的视角密度

锁定同一 CFV 白色 Golf 的两侧照片，分别留出 **20 张左后侧与 3 张右后侧的中间照**。每张中间照从插补中排除，以标签间隔 2°、4°、6° 的两端照片比较直接平均与双向配准。对同一张真实中间照，所有间隔共用同一个内部评价区。每个间隔内，双向配准在对应的 23 张照片上均优于平均。随两端照片间隔增加，双向配准自身的结果变弱。

| 同一批真实留出照片 | 2° 中位 RGB MAE | 4° 中位 RGB MAE | 6° 中位 RGB MAE |
| --- | ---: | ---: | ---: |
| 左后侧，20 张 | 9.56/255 | 16.46/255 | 20.32/255 |
| 右后侧，3 张 | 13.55/255 | 20.45/255 | 24.75/255 |

表中为双向配准。此检查限定同一辆实车、左右后侧照片与资料内部角度标签。6° 示例可见车尾局部重影；不能把该组解释成大视角变化的连续视频表现。 [对照图](model-photo-comparison.jpg) · [冻结协议](model-photo-protocol.json) · [逐张照片与指标](model-photo-results.json)

## 复跑

各命令在仓库根目录执行。核对证据及完整音视频原样回读使用本机历史中间件和 Hypit，缺少中间件时，公开成片与逐帧回执可独立核对。本轮没有新增模型产物或写原权重。Hypit 清理只针对本轮启动的工作目录。

    uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow python -B research/followup-structure/closure/wheel_occlusion.py
    uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow python -B research/followup-structure/closure/transfer_audit.py
    uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow python -B research/followup-structure/closure/badge_scale.py
    uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow python -B research/followup-structure/closure/model_photo_audit.py
