# 同一母版的三色车漆细节精修

本轮只优化当前六秒镜头的红、蓝、绿。100 条等三色整段审片通过再处理，100 条满意后再讨论换母版和换车型。

## 审片入口

本机归档 `.research-archive/legacy-demos/automotive-ad-paint-detail-demo/index.html` 可同步播放共同母版、修前、修后和独立 H3 直出。逐色有反光、近侧灯缘、近侧镜壳、窗线的同秒放大图，也有一镜三色展示。离线 ZIP 位于 `.runtime/paint-detail-finish/publish/final/automotive-ad-paint-material-demo细节精修.zip`。

[红车四处放大](evidence/red-four-details.jpg) · [蓝车四处放大](evidence/blue-four-details.jpg) · [绿车四处放大](evidence/green-four-details.jpg) · [母版描边示意](evidence/masks.jpg)

## 怎么修

1. **反光**　把机盖、肩线和门板分开。从原母版读宽亮带、窄高光与阴影，用同一块车身表面的相邻帧稳定调整。没有把独立 H3 直出的反射贴进原片。
2. **灯缘、窗线和镜壳**　灯缘、窗线用 10 个母版关键帧描边，沿车体位置推到 144 帧。灯玻璃和灯芯保留，修灯外侧的喷漆面。窗线两侧的喷漆带只绕开真实镜座，玻璃胶条继续由母版保护。近侧镜壳另外描 17 个关键轮廓，逐渐进入可信的轮廓修复区域。遮挡难辨的开头留原样。
3. **潜空间和像素细边**　按母版反光和跟踪遮罩制作三份色彩参考，用原 H3 VAE 编码，和上一轮同色参考在潜空间取差，写回对应的漆面范围。原 VAE 投影只在隔离内存做秩一干预。解码后用新旧 H3 结果的差值更新大面。小到容易被 VAE 抹掉的外壳、灯缘、窗线，通过跟踪后的细边遮罩承接附近的真实解码漆色，原灯芯、玻璃和镜座保留母版纹理。这部分是解码后的局部合成。
4. **Hypit 交付**　交付每条六秒、24 帧每秒，沿用母版原声。全片逐帧测量与声音核对以实际送出的 MP4 为准。

**红、蓝、绿各通过 5/5 项预设检查。** 背景零位移 432/432 帧，玻璃与轮毂达到保护门槛，三条原声逐样本一致。机盖、肩线、门板三处的亮暗差在三种颜色上均提升。以母版上确认属于车漆且排除最亮像素后的取样计算，三处边缘的弱色占比都下降。蓝车灯缘 **53.7%→24.6%**，窗线 **81.4%→52.3%**，镜壳 **100%→39.1%**。读数衡量选定区域的换色，不等同于照片级观感。

蓝车全段机盖波动 P95 **1.96→2.22**（上限 2.47），门板 **2.12→2.15**（上限 2.67）。按母版运动对齐后，4.71 和 4.75 秒机盖亮部波动分别 **2.13→0.70**、**2.71→1.04**。两个时间点的固定框及随车框色彩峰值升高，分别 **1.09→1.81**、**2.24→4.09**。三色镜壳相对母版的采样色度波动增加。窗线还有浅色带，灯缘外端仍有浅弧。最终看整段正常播放，100 条按当前审片顺序暂缓。

[简明数据](evidence/summary.json) · [逐帧复核](evidence/audit.json) · [原 H3 VAE 与隔离权重](evidence/lineage.json) · [Hypit 实际交付](evidence/delivery.json) · [媒体回执](evidence/presentation.json)

## 本机复跑

需要原母版、上一轮本机 VAE 参考及 Hypit 交付、车身部件跟踪、可用的 ModelArts 研究工位。FFmpeg、NumPy、Pillow、OpenCV 负责本机检查和合成。

```sh
W=.runtime/paint-detail-finish/replay
python research/paint-detail-finish/mirror.py --out "$W/mirror"
python research/paint-detail-finish/lamp_window.py --out "$W/lamp-window" --mirror "$W/mirror/mirror-masks.npz"
python research/paint-detail-finish/refine.py --out "$W/candidate" --mattes "$W/lamp-window/lamp-window.npz" "$W/mirror/mirror-masks.npz"
python research/paint-detail-finish/deliver.py --candidates "$W/candidate" --work "$W/publish" --mattes "$W/lamp-window/lamp-window.npz" "$W/mirror/mirror-masks.npz"
python research/paint-detail-finish/audit.py --candidates "$W/publish/delivery" --lineage "$W/candidate/lineage.json" --mattes "$W/lamp-window/lamp-window.npz" "$W/mirror/mirror-masks.npz" --out "$W/audit"
```
