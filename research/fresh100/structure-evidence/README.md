# 新母版结构输入与实际写回

这批以一条新生成的原 H3 母版为基础。使用 Apple Vision 的前景、人体关节和面部观测处理同一视频，再把验收过的区域变成 H3 视频 VAE 潜变量的数值门控。[前景分割](https://developer.apple.com/documentation/vision/vngenerateforegroundinstancemaskrequest) · [人体关键点](https://developer.apple.com/documentation/vision/detecting-human-body-poses-in-images)

## 真母版中的分支

- **车体**　49 个采样帧由前景实例跟踪选中同一辆车，向相邻帧的框位置和轮廓插值。逐帧得到 144 个车体掩膜。按上缘、舱窗带与轮位把它简化成 2.5D 曲面区域代理，用于计算漆面候选和保护范围。
- **车漆**　收缩车体轮廓，留出玻璃、轮胎、前灯、格栅、亮斑和较深区域，范围中位 6,141 像素。写回项来自同一母版的已编码候选，空间和时间池化后的掩膜乘入真实潜变量差，门控为零的潜变量精确保持母版值。VAE 解码仍会在相邻区域产生响应，因此最终按视频区域量化。
- **人物**　人体强制要求双肩和至少五个高置信区域内关节，面向要求脸宽 14 像素、高 16 像素以及关键点、偏航估计与车窗位置同时成立。采样时只有一帧出现未经确认的人体候选，无面部候选，通过数均为零。人物骨架和脸朝向通道留空。该镜头只能说明车内不可可靠判定身份，人物替换进入待补参考阶段。

[同刻结构图](master-structure.jpg) · [逐帧结构记录](master-structure.json)

以下命令生成运行期掩膜，与验证报告中的样片使用同一条母版。如果等距采样覆盖不了急转弯或遮挡，须升为逐帧观测并复核置信度。

```bash
mkdir -p .runtime/fresh100/structure/frames
ffmpeg -v error -y -i .runtime/fresh100/sources/master.mp4 -an -start_number 0 .runtime/fresh100/structure/frames/%03d.png
swiftc -O research/fresh100/structure-evidence/probe_vision.swift -o .runtime/fresh100/structure/vision
.runtime/fresh100/structure/vision .runtime/fresh100/structure/frames .runtime/fresh100/structure/detections 3
python3 research/fresh100/structural.py .runtime/fresh100/sources/master.mp4 .runtime/fresh100/structure
```

## 人体骨架与面向的原 H3 VAE 对照

定制座舱夹具给出已知的骨架与脸向坐标。源与候选使用同一相机和构图，候选额外改变服色、头部朝向、手臂轨迹及远处背景色。两段分别用原 H3 视频 VAE 编码。同一个候选潜变量直接解码一次，再乘入骨架和有方向的脸部保护条件解码一次。最终画面来自两次模型解码。

原 H3 视频 VAE 基线、无保护候选、加保护候选各检查 **144 帧**。相比原 H3 VAE 基线，骨架区的平均 RGB 绝对差由 **35.7046 降至 3.9858**，有朝向的脸部区域由 **8.3407 降至 4.5017**，其他区域为 **4.4729 降至 4.4562**。只反转输入的脸向方向就能改变 **3,593 个潜变量数值**。实验完成 **2 次 VAE 编码、3 路 VAE 解码、0 次文字或去噪模型调用**。这反映合成夹具上保留已有结构的效果，真实新母版的换人或定向转头仍须有清晰参考和独立审片。

[同刻 VAE 消融图](synthetic-stock-vae-ablation.jpg) · [原始运行回执](synthetic-stock-vae-ablation.json)

```bash
python3 research/fresh100/structure-evidence/vae_ablation.py .runtime/fresh100/structure/synthetic --prepare
python3 research/fresh100/structure-evidence/vae_ablation.py .runtime/fresh100/structure/synthetic --worker 4
```

运行第二条命令需要项目已有的 ModelArts 研究环境和空闲的研究执行位。
