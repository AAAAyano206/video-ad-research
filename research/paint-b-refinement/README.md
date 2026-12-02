# B 方案红漆分层与 H3 直出观感差距

同一银灰母版和同一红车。新版 B 经原 H3 VAE 潜变量差、隔离秩一权重干预和 Hypit 实际导出。机盖和肩线观感改善，门板仍偏平，跨帧波动上升。供六秒试片审阅，三色完整片通过后再做 100 条。

本机四路完整片位于 `.runtime/paint-b-refinement/publish/red-b-comparison.mp4`，新版单片位于同目录 `delivery/variants/variant-001.mp4`。四路包括银灰母版、旧 B、新 B 和已有的独立 H3 直出。直出只用于看材质，其车形、光照和运动各自生成，不用于逐像素比较或派生。

[同秒成片图](evidence/finished-comparison.jpg) · [分阶段定位图](evidence/stage-comparison.jpg) · [银灰留出帧图](evidence/silver-holdout.jpg) · [成片核验](evidence/summary.json)

## 质感从哪一步变差

将同一母版对应的漆面范围用于 144 帧。原红车机盖亮暗跨度 40.79，旧 B 物理参考已经降到 21.23。这是面内较亮和较暗的差，跨度小意味着亮带更难从底色上分出来。旧参考的机盖蓝减绿中位为 2，只走原 H3 VAE 往返后为 3，按旧方案混合潜变量后解码为 8，经 Hypit 交付为 8.5。普通往返包含解码视频的编码，混合路线还包含潜变量差的幅度、遮罩、隔离投影和最后的回填。实验区分了这两条路线，尚未拆出写回内每项影响。

旧参考使用近似曲面和环境光把清漆反射铺到了大块漆面。改动潜变量时，参考色先经压缩，两份潜变量相减后的增量再叠到已有红车，解码后的亮带、底色和暗面难以维持参考中的比例。独立 H3 直出画面可见较窄的暖色肩线、随着曲面变化的机盖高光和更深的门板暗面。纸面原理可对照 [Filament 的底色与清漆模型](https://google.github.io/filament/main/materials.html) 和 [潜扩散的编码与去噪分工](https://arxiv.org/abs/2112.10752)。本轮测值只来自这个镜头。

## 这轮如何调 B

1. 35 帧银灰画面用于拟合曲面亮度差，排除第 64、104、134 帧及各自前后 5 帧。最亮 15% 的中心误差，机盖从 23.89 到 4.80 像素，肩线从 18.61 到 3.05，门板从 37.86 到 3.24。相邻帧位置变化误差，机盖从 2.07 到 1.54，肩线从 1.19 到 2.04，门板从 0.87 到 1.51。证明同镜头的留出位置更准，运动指标有升有降。
2. 红漆由带阴影的红色底层和窄清漆反光组成。用银灰母版的局部亮暗确定高光带，照明拟合只给亮带的置信度。分层参考和加入银灰校准的参考都在本机生成，机盖亮暗跨度分别为 40.94、41.76。只有后者实际走了这轮的潜空间和 Hypit 成片链，无银灰校准分层参考只比到输入。
3. 使用同一原 H3 VAE 路径真实编码、潜变量差写回、隔离秩一权重干预、解码和 Hypit 交付。新增完整 H3 生成、视频主模型去噪各 0 次。原模型编码 2.241 秒、解码 3.019 秒，Hypit 7.673 秒，分层出参考含编码 3.129 秒。这些是当前素材和工位的各段实测。

## 审片结论与下一步

| 同一漆面指标 | 旧 B | 新 B |
| --- | ---: | ---: |
| 机盖强偏蓝的红漆像素 | 11.47% | 0.00% |
| 肩线强偏蓝的红漆像素 | 20.90% | 1.67% |
| 机盖亮暗跨度 | 19.12 | 38.12 |
| 肩线亮暗跨度 | 36.91 | 63.44 |
| 门板亮暗跨度 | 23.57 | 14.65 |
| 机盖／门板跨帧波动 P95 | 2.17／2.13 | 2.68／2.27 |

强偏蓝占比指同一漆面中红色仍占优且蓝比绿高 12 个 8 位值以上的像素比例，以逐帧中位汇总。亮暗跨度为面内亮度第 90 百分位减第 10 百分位。144 帧背景零位移，玻璃和轮毂达到保护标准，解码原声逐样本一致。5.58 秒下缘还有少量冷色，门板和暖色肩线仍弱于直出的观感。

后续固定分层参考，单独检查门板的潜变量写入强度和运动补偿，保住暗面起伏，避免亮带闪动。新母版与车型等 100 条验收后再讨论。

## 本机复现

准备同一母版和前一轮 B 的模型输入、回执与本机媒体，使用 Python 3.12、NumPy、Pillow、OpenCV 和 FFmpeg。ModelArts 操作用原 H3 研究工位，已有缓存按输入和输出指纹匹配才复用。

```sh
W=.runtime/paint-b-refinement
R=research/paint-b-refinement
python "$R/geometry.py" --out "$W/geometry"
python "$R/material.py" --out "$W/layers-only"
python "$R/material.py" --geometry "$W/geometry/fields.npz" --out "$W/reference"
python research/paint-physics-ab/apply_physical.py --source "$W/reference" --out "$W/vae"
python "$R/deliver.py" --candidate "$W/vae" --out "$W/replay-publish"
python - <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, 'research/paint-physics-ab')
from base import OUT, ref

old = OUT / 'vae-physics'
encoded = old / 'code.latent'
receipt = json.loads((old / 'encode.json').read_bytes())
assert ref.digest(encoded) == receipt['output_sha256']
ref.vae_job('decode', encoded, Path('.runtime/paint-b-refinement/old-roundtrip'), 4)
PY
python "$R/compare.py" --out "$W/replay-diagnostics" \
  --old-roundtrip "$W/old-roundtrip/hero.mp4" \
  --layers-only "$W/layers-only/red-reference.mp4" \
  --new-reference "$W/reference/red-reference.mp4" --new-decode "$W/vae/hero.mp4" \
  --new-finished "$W/replay-publish/delivery/variants/variant-001.mp4"
```
