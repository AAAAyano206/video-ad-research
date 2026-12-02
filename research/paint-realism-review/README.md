# 三色质感复核和红车材质试片

当前三色的技术检查通过，用户在成片观感验收中退回。主问题集中在大面积车漆。独立 H3 直出的肩线有窄的暖反射，门板有较深的冷暗层，机盖反光沿曲面弯折。上一轮的三个派生结果仍接近同一颜色铺在车身表面。对照中车灯、局部车身、光照和背景也有不同，独立直出用于材质观感比较，几何与运镜以共同母版为准。

[4.33 秒三色观感对照](evidence/gap.jpg)

## 同一母版的单色实验

用银灰母版视频与第 104 帧作为条件，在 ModelArts 运行 **1 次原 H3 Ref2VA**，取得 6 秒红车材质参考，实测 **27.57 秒**。这次参考图像是原视频模型输出的帧。第 64 帧的前灯与车鼻相对母版仍左移约 37.5 像素。用九个时点、每个六个手核点把参考与母版对齐，再限于现有车漆区域制作参考场。车灯、窗口、车轮及背景始终以母版为几何基准。[H3 参考回执](evidence/native-reference.json) · [九组对齐点](red-anchors.json)

把光色参考送进原 H3 VAE，计算与既有红车的潜空间差值。对真实投影做隔离的秩一干预，实际解码后只将指定车漆区域的增量叠入同一母版，最后用 Hypit 输出。用过两种材料提取方式，分别是参考整体明暗和扣除宽尺度底色后的局部反射。两种试验共享同一个 H3 参考，未新增独立文生视频。成片中使用的是原 H3 VAE 解码差值，H3 参考完整视频仅作为额外对照。

第一种把参考的整体明暗带进来，门板形成暗斑，灯和轮拱旁出现底色断层，留作负结果。第二种维持统一红色底漆，只用对齐后扣除基底的局部反射，机盖亮带更清楚，门板从亮到暗更有区分。肩线仍缺少 H3 参考那么连续的暖色倒影，视觉仍待确认。实际 Hypit 输出六秒、144 帧，背景零位移 144/144，玻璃和轮毂都达到保护口径，PCM 原声逐样本一致。机盖跨帧色彩波动 P95 **2.09→2.35**，门板 **1.55→1.47**，两处目标色覆盖率中位数均为 100%。这些是交付件上的局部指标。

[送审研究试片同秒图](evidence/pilot.jpg) · [最新技术核验](evidence/audit.json) · [原 H3 VAE 来源](evidence/lineage.json) · [Hypit 实际交付](evidence/delivery.json)

新结果是同一个开发镜头的一条红车。当前三色观感仍未获用户确认，100 条继续暂停，等三色满意后再做批量，100 条验收后再讨论换母版和车型。

## 本机复跑

使用生成于同一母版的 H3 Ref2VA 参考、本机上一轮 VAE 与 Hypit 交付、冻结遮罩和当前 ModelArts 研究工位。完整对照片在本机 `.runtime/paint-realism-review/final/red-comparison.mp4`。

```sh
W=.runtime/paint-realism-review
python research/paint-realism-review/material_transfer.py --out "$W/replay-transfer" --reflect-only
python research/paint-realism-review/present.py --candidate "$W/replay-transfer" --out "$W/replay-publish"
python research/paint-realism-review/audit.py --lineage "$W/replay-transfer/lineage.json" --publish "$W/replay-publish" --out "$W/replay-audit"
```
