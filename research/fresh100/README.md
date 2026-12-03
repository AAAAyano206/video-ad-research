# 同一新母版的 100 个潜空间编辑候选

本轮使用一条新 H3 有声车镜。另生成红、蓝、绿三条 H3 直接对照，供评估使用。旧 50 条未参与生成、供体制备或验收。

100 个订单为同一车型、驾驶员和地点的 10 种车漆处理及 10 种光照风格。顺序为新母版制备参考、车体结构约束潜变量、隔离 VAE 权重补偿、原 H3 视频 VAE 解码、Hypit 交付。候选都经历这条顺序，全部出片仍需按画质和用途审查。

## 实验与复现

| 环节 | 入口 |
| --- | --- |
| 原 H3 新母版及三条独立对照 | [输入方案、执行回执与原视频约束](inputs/README.md) |
| 车辆轮廓与原 H3 VAE 的骨架和正负脸朝向保护 | [结构说明](structure-evidence/README.md) · [结构掩膜生成器](structural.py) |
| 100 条新潜空间编辑 | [批量脚本](edit_batch.py) · [逐单溯源与变化范围](evidence/lineage.json) |
| 画面问题和补救 | [独立审片程序](review.py) · [四个先导观察](review-evidence/pilot-observations.json) · [连续漆面、漫反射及反射分层试验](material_refine.py) |
| 交付和声音对照 | [Hypit 实现](delivery-readme.md) · [100 条交付回执](delivery-evidence.json) |
| 800 条 ControlNet 路由 | [实测说明](controlnet/README.md) · [路由指标](controlnet/route-receipt.json) |

已有新母版和实际结构输入后，可在仓库根目录执行以下命令。生产服务和模型文件保持原样，媒体、缓存和权重切片不进入 Git。

```sh
WORK=.runtime/fresh100
python research/fresh100/edit_batch.py prepare --masks "$WORK/structure/structure-masks.npz" --workers 2 3 4
python research/fresh100/edit_batch.py pilot --masks "$WORK/structure/structure-masks.npz" --workers 2 3
python research/fresh100/edit_batch.py full --masks "$WORK/structure/structure-masks.npz" --workers 2 3
python research/fresh100/delivery.py --master "$WORK/sources/master.mp4" --decoded "$WORK/decoded" --output "$WORK/delivery" --work "$WORK/hypit-work" --count 100
python research/fresh100/review.py delivery --out "$WORK/review-delivery"
python research/fresh100/package.py "$WORK" .research-archive/legacy-demos/automotive-ad-early100-demo --quality "$WORK/review-delivery/review.json"
```

结构脚本为未能辨识的骨架或脸向留空。四单消融评估同一潜变量修改在加入结构与隔离权重后的变化。合成座舱的真实 VAE 对照用于测保护能力。原 H3 ControlNet 的真实视频画质及换人效果各需独立检验。

对外说明时把可播放、画面独立和完整商业过审分开。本轮报告中的代表性对比保留了红色覆盖碎裂、侧面反光不连续等问题。
