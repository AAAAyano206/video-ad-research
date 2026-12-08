# 结构替换论文的公开资料复算

本补充从已归档的公开回执和真实 Hypit 成片重新读数。输入视频、几何和时间轴保持归档版本，复算无需原 H3 检查点、ModelArts 访问权限或新的 Hypit 构建。

## 两套轮毂帧对

| 问题 | 可复算结果 | 证据 |
| --- | --- | --- |
| 原 VAE 往返会不会改变细轮辐的方向读数？ | 在原条件臂与 VAE 臂有同样两个时序端点的 32 对中，方向与独立路面位移相同的数量从 **31/32 降至 5/32**。32 对的路面方向判定一致。各臂单独可测的计数为 72/77、7/45。 | [原 VAE 往返逐对回执](../../cross-master-followup/wheel/native-vae-loss-attribution.json) |
| 另一条实拍辅助母版的替换成片保住了多少可见轮相？ | 固定原母版可测的 58 对，成片能读 55 对且这 55 对始终同向。起始帧 74、78、114 在辅助母版中为异向，成片不可读。按缺失计未通过，保守覆盖为 **55/58**，缺失对的实际方向未知。 | [辅助母版和变体交付回执](../../cross-master-followup/wheel/front-wheel-cross-master-delivery.json) |

帧从 0 起算。“同方向”是轮辐估计方向与独立路面位移的一致性。两组使用不同母版和可测条件。源路面方向核对和遮挡范围见原回执。

## 真车标同镜三臂成片

使用最初一次机盖近景的三条实际 Hypit 成片：[完整动态（配对原 VAE 和秩三入口响应）](../../production-proof/badge/evidence/photo-real-badge.mp4)、[动态引导（无 VAE 差）](../../production-proof/badge/evidence/without-native-delta.mp4)、[固定引导（无 VAE 差）](../../production-proof/badge/evidence/fixed-light-control.mp4)。它们共用图案、跟踪和初版背景补底，均为 576×384、144 帧、24 fps；媒体 SHA 与[当次回执](../../production-proof/badge/evidence/review.json)一致，复算 PCM 指纹相同。

[几何文件](badge-roi-geometry.json)来自母版画面的原跟踪与投影函数，保存源母版指纹、参考裁切指纹、每帧投影角点、原跟踪和投影脚本的指纹。用[公开车标透明裁切](../../production-proof/badge/evidence/crest-photo-cutout.png)取得同一透明度投影。核心是 α>0.66 的像素；机盖环带由 α>0.02 区域经 21×21 像素椭圆膨胀后，再保留 α≤0.02 的像素。亮度使用 Rec.709 加权的数字码值，色阶以 8 位级表示。RGB 绝对均差及亮度有符号均差均先按每帧空间像素取均值，随后跨 144 帧取 P50、P95。

| 交付成片之差 | 核心 RGB 绝对均差 P50／P95 | 核心有符号亮度均差 P50／P95 | 周边 RGB 绝对均差 P50／P95 |
| --- | ---: | ---: | ---: |
| 完整动态 − 动态无 VAE | 5.97／6.31 | +2.09／+2.73 | 0.86／1.06 |
| 动态无 VAE − 固定无 VAE | 9.19／40.68 | +6.52／+41.53 | 0.90／1.10 |

第一行包含成对原 VAE 解码和隔离秩三等效输入的共同变化。第二行在关闭该修正时改变参考高光。两项都包括成片压缩的可能影响。没有同配置秩零 VAE 臂、独立感知评分及第二品牌样本。更晚的贴边补底成片，以及三臂都保留原 VAE 差的 [±12 帧配光时钟实验](../badge-clock-results.json)，各有独立谱系。

## 重算

准备 Python 3.12、NumPy、opencv-python-headless、Pillow，以及 PATH 中的 ffmpeg 与 ffprobe。在仓库根目录运行：

```sh
uv run --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python -B research/followup-structure/peer-review/readback.py
```

[复算结果](readback.json)含轮毂公共端点、三条成片 SHA 与音轨指纹、144 帧分区读数和汇总。原投影几何生成函数见 [control.track](../../replacement-badge-closeup/control.py) 与 [genuine_crest.prepare_planes](../../production-proof/badge/genuine_crest.py)；公开复算直接使用归档投影角点。真车标照片及授权信息见[素材出处与预处理](../../production-proof/badge/README.md)。

## 车型照片的留出复算

从 [固定版本的 CFV Dataset](https://huggingface.co/datasets/fort-cyber/CFV-Dataset/tree/e17aaeb4860b33757c582a57e5a05e70ec40b10e/data) 取得 `data/test.zip`，也可使用解压后的原始 JPEG 目录。准备脚本按 [35 张原图指纹](cfv-inputs.json) 定位所需图片，并恢复本实验发布的人工标注蒙版。论文的独立评价使用 23 张留出照片，照片清单中的其他原图用于登记和基准构建。

```sh
uv run --locked --project research/followup-papers/reproduce python -B \
  research/followup-structure/peer-review/prepare_cfv.py /path/to/test.zip /path/to/new-cfv-audit
uv run --locked --project research/followup-papers/reproduce python -B \
  research/followup-structure/closure/model_photo_audit.py --assets /path/to/new-cfv-audit --check
```

第二条命令与[已归档车型照片结果](../closure/model-photo-results.json)比较。这里复核登记视点的静态照片留出重建误差，视频跨角度迁移单独评估。
