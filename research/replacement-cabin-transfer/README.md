# 同一座舱母版的第二位虚拟副驾

同一个空座镜头接入不同的虚拟乘客，先验证人的脸、肩和上身能否一起进入原座位，并检查主驾驶、窗框和仪表台的遮挡。这里用的是两对**同种子**、带实跑回执的归档原 H3 FL2VA 首帧条件片。25201 的空座片是同一母版，已坐稳片是已有副驾 A 的素材。25202 的空座和已坐稳片用于分离第二位副驾 B。四段原片运行期间服务进程未换。没有为这轮新调文本生成视频。

## 配准结果

副驾 B 从相近机位的 H3 空座和坐人画面对照提取上身，使用同一组平移和轻微缩放对到 25201 的座位。坐姿及脸部的小幅运动来自供体视频本身。根据原片校准的仪表台顶边保留遮挡，主驾驶、镜框、窗沿和蒙版外的画面直接保持原图。对源与引导的 **144 帧**做逐像素核验，四项保护区改动均为 **0**。编辑权重大于 0.6 的像素在每帧为 **36,728–37,018 个**，脸部核心区域连续存在。

初次按颜色学到的轮廓截平了头发，因为供体顶棚和头发灰度接近。复验用可见的供体发际线校准轮廓，使用眼鼻附近的纹理跟踪小幅头部运动。黄衣女乘客 A 和黄衣男乘客 B 来自两条不同的原 H3 人物片。B 目前仍是**进入原 H3 VAE 前的对齐引导**。A 来自既有的实片，完整成片和 B 的引导分栏显示。[四时刻实际图证](evidence/comparison.jpg) · [发际线修前修后](evidence/hairline-fix.jpg) · [源片、对齐及逐帧像素核对](evidence/guide-proof.json)

当前输入支持两位归档的虚拟乘客、同一个固定机位和开场已经坐稳的状态。跨车型座舱、侧脸或大幅动作、人脸跨镜头一致性需要符合姿态布局的真实参考。

## 复跑入口

在仓库根目录构造引导。使用原 Hypit 统一到 576×384 的母版；源 SHA-256 需与报告中同一底材一致。

```bash
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/replacement-cabin-transfer/prepare.py
```

空闲研究卡资源满足后，从同一母版和引导真实执行成对 H3 VAE 编解码、局部潜变量、隔离秩三和 Hypit。只有产出文件且核验回执后才登记副驾 B 为完整样片。

```bash
uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow \
  python research/replacement-wheel/scene.py \
  --work .runtime/replacement-cabin-transfer/h3-hypit \
  --controls .runtime/replacement-cabin-transfer/controls.npz \
  --master lienyu-h3-ad-workbench/cabin-reference-pilot/results/25201-empty/video.mp4 \
  --master-receipt .runtime/replacement-cabin-transfer/master-receipt.json \
  --name passenger-b --frames 12 48 84 120 --crop 48 40 322 325 --strength 1.07 --detail .32
```

## 同一座舱的第二位副驾实际出片

原 H3 VAE 在 ModelArts 编解码，配合隔离秩三，Hypit 实际交付 **144 帧、6 秒**。端到端 **64.882 秒**，原声逐样本一致。主驾、仪表台和玻璃边框保护区逐帧 RGB 均差 P95 分别 **0.810、0.505、0.843/255**。副驾 B 的脸和衣服可见，放大仍有 H3 呈现的轻微面部纹理偏差。这条和已有的副驾 A 共用同一空座母版，两位均为虚构角色、开场已坐稳。行走、大动作、身份跨镜使用仍需单独试验。 [副驾 B 完整成片](evidence/passenger-b.mp4) · [同秒成片图](evidence/actual-comparison.jpg) · [交付回执](evidence/actual-delivery.json)
