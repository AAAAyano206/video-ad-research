# 车漆与整车在实际成片上的质量返工

本轮复用两条已核验的原 H3 母版和本工程留存的 ModelArts 原 VAE 隔离秩三输出。**新增 ModelArts 图和主模型调用均为 0**。这里实跑的是对已生成画面的局部修复和全新 Hypit 交付。图像曲线、整段自动检验和单人取样观感分开记。

车漆最终 **100/100** 条通过同一条 6 秒母版的既有严筛，起点为 **83/100**。17 条新过筛、0 条回归，**900/900** 个近邻均可区分。83 条已过视频完整保留原字节，新增 17 条保留同一母版的原声与 144 帧时间线。变体视频总大小 **284.37→341.26 MB**，增加约 **20%**。这次全量结果覆盖本镜头的色漆与照明组合，人工商审与新母版仍需分别验证。 [最终整批证据](cohort-final.json)

离线台更新了 17 条新成片与相应海报。旧母版和 100 条变体按最终 Hypit 回执核对了 SHA-256，随后都逐条完整解码画面与音频。Chrome 直接打开本地 HTML 后，010、075、082、083 均实播通过，四条都使用过页面的定位与母版同步播放。 [离线文件核验](offline-paint-audit.json) · [浏览器实播记录](offline-paint-browser-smoke.json)

## 海松青 075 和宝石红 003

| 试验 | 完整成片表现 |
| --- | --- |
| 仅沿车身运动平滑偏色 | 075 门板尖峰 **14.144→11.933**。早期色向有改善，仍超过原门槛 9.658。 |
| 加漆面内空间平滑或拟合亮度响应 | 某些帧偏色下降。075 仍未达到原门槛，拟合响应法也造成 001 回归告警。 |
| 同漆中性隔离解码给出相对颜色量，以目标订单的光色底和实际反光亮度复合 | Hypit CRF 1 真实出片。075 和 003 通过全部原严筛，001 回归通过。020 色向恢复，随后另加运动对齐的微幅反光亮度修复才通过门板时序严筛。 |

第三路先根据原曲线验证 H3 色漆参考和每条原生解码完整性。同漆同机位的中性光版本提供已经随运动变化的漆色残差。按目标订单用原照明基底对照，把**颜色方向内的残差**限制到有权重的漆面，保留目标解码的亮度、清漆细节和镜面反射。颜色调整引入的亮度误差最多约 0.45 RGB，来自 8 位像素四舍五入。中间 RGB 封装可逐像素复读。复用完全相同的修复后画面再回到旧 Hypit 档位，075 仍通过，003 在旧档位的机盖色闪又被挡下，说明解码前的材料修复和压缩档位两者值得分别验证。

075 **0.5 秒附近**原峰 14.144，修后全片峰 **8.393**，门板跨帧 P95 **10.545→7.707**，原冻结阈值 **9.658／8.760**。图里早段车头和门板色度更接近同一漆材，尾段亮带仍随镜头变化。003 也通过同一原门槛。新输出以实际 MP4 的 144 帧和母版 PCM 校验。过筛结论限于当前镜头，俯仰反光与新母版仍需单独看。

![075 最早色向尖峰的同帧对照](paint-075-early.jpg)
![075 中后段清漆与受保护零件](paint-075-late.jpg)
![075 中性漆解码、本单解码、无损中间帧与真实 Hypit 输出](paint-075-lineage.jpg)

[海松青 075 全片](videos/paint-075-refined.mp4) · [宝石红 003 全片](videos/paint-003-refined.mp4) · [各次完整严筛摘要及指纹](evidence.json)

### 首次全量回归

历史 17 条未通过订单统一复验。保留已过订单原视频，将新增通过者放回同一套 **1 母版 + 100 条真实 Hypit 样片**。旧版严筛 **83/100**，本轮全量复审 **97/100**，新增通过 **14 条**、回归 **0 条**。未换的 **86 条**与旧版视频字节完全一致。分组内的 **900 对**区分测试均通过，全部统一回执检查和原声检查成立。仍挡下 010（门板与机盖色闪）、082（门板色闪）、083（门板与机盖色闪）。候选批次和全量复审回执均可按指纹核验。 [全量回归摘要](cohort-quality-wide.json)

### 最后三单的同一套返工方法

- **083 冷光橙漆。** 沿母版在机盖上定位前后帧的同一批漆面点。只压掉随运动跳动的颜色分量，保留反光亮度和运镜。机盖色峰 **11.026→10.284**，过原门槛 **10.344**。
- **082 暖光橙漆。** 前一轮已经稳住门板。机盖对着同光参考底，在实际 HD 母版上配准邻帧，削掉尤为短促的多余色信号，机盖色峰 **10.261 / 10.344** 通过。
- **010 宝石红。** 第一轮颜色过筛后仍缺一点门板明暗跨度。以移动跟踪区的亮度中点为轴轻微恢复两侧，再压掉中点突然跳亮的量。只在现有车漆权重内动，没有补画车窗和轮毂。完全相同的修复后 RGB 片试了 4 个 Hypit 档位，本轮选定 CRF 2。实际成片门板亮度峰 **1.997 / 3.115**，明暗跨度 **0.876 / 0.830**，机盖色峰 **10.444 / 10.920**，原严筛均通过。

![最后三项车漆反光返工用真实成片同刻放大](paint-tail-reflection.jpg)

[可独立验真的代表样片回执](representative-receipts.json)

## 旅行车换型的树冠和车顶

从同一原 H3 侧视母版、原 ModelArts 旅行车隔离解码、已有 Hypit 成片开始。原车顶改为较高外形后，消闪处理中背景树冠被邻帧抹软。第一次只回补同一母版时点的高频亮度，过保护门槛，仍能看到晚段树冠的亮环。第二次广铺前后锚点，在 5.50 秒留下直线接缝，未通过。随后按晚段真实污染的时间和空间性质区分处理，并回顾整段。

- 车体、轮毂、地面和原接地影子由独立几何轨迹继续保护。距旧蒙版不足 6 像素的范围不可改。
- 正常树冠用当前同秒母版的细节恢复。明显暖色光斑的局部再调同片第 140 帧素材，利用无干扰树纹特征做时空配准，只有在确实有改变且有几何支撑时回写。原色斑较大的左侧早段采用保守恢复，避免重现第二次的拼接线。
- 新 Hypit 成片通过 **7/7** 局部技术门槛，仍为 **576×384、24 fps、144 帧**，解码原声 PCM 逐字节一致。144 帧中有 59 帧的上方背景进入细节修复评价，实际编码视频的误差 **4.036→3.204，下降 20.62%**，高于预先固定的 **20%**。5.583 秒局部误差 **5.236→1.484**。遮罩外和轮毂、接地区域在编码前均为 **0 像素帧**变化，成片保护区域平均 RGB 变动 **0.908**。沿用的轮心偏差中位数／最大值为 **2.327／4.782 像素**。
- 观察放大图的 5.583 秒，原先亮色树影大部分消退，树冠边还可见浅色残影。结论覆盖同一条侧视镜头的修复与保护，车型跨角度和独立素材仍待验证。

![整车实际成片的同秒三路图](wagon-comparison.jpg)
![5.58 秒树冠和新车顶的局部变化](wagon-backdrop-crops.jpg)

[旅行车修后全片](videos/wagon-refined.mp4) · [完整过程校验与落选版本](evidence.json)

## 复跑

从工程根目录运行，输入为本地研究归档。车型脚本依赖前一轮车辆的 outputs-v3 原遮罩和 actual-residual-flare-final 的真实原生与 Hypit 回执。车漆脚本依赖最终 83/100 批次完整原生输出、照明基底和冻结检查。脚本不会向 ModelArts 提交作业。

```bash
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless \
  python research/quality-round/body-paint/paint_temporal.py --mode delta --crf 1 \
  variant-075 variant-020 variant-003 variant-001
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless \
  python research/quality-round/body-paint/body_backdrop.py --mode selective-detail4
uv run --offline --python 3.12 --with pillow \
  python research/quality-round/body-paint/review.py body
uv run --offline --python 3.12 --with pillow \
  python research/quality-round/body-paint/review.py paint
uv run --offline --python 3.12 --with pillow \
  python research/quality-round/body-paint/review.py paint-tail
python3 research/quality-round/body-paint/evidence_summary.py
```

前述返工试验归档齐全后，可复验最终整批和更新只用浏览器的离线台。

```bash
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless \
  python research/quality-round/body-paint/paint_cohort.py --label final \
  paint-delta3-crf1-holdouts paint-balanced3-crf1-panel-luma paint-delta3-crf1 \
  paint-panel3-crf1 paint-panel-rescue-v1 paint-panel-rescue-v2-crf2
python3 research/quality-round/body-paint/sync_offline_paint.py --decode
```

最终 Hypit 回执与原始严格检查分别见 [实际交付回执](final-hypit-delivery.json.gz) 和 [100 条与 900 对的逐项审计](final-strict-audit.json.gz)。解压后的原始 JSON 字节与 cohort-final.json 的两个 SHA-256 相同。
