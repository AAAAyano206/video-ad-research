# 尾灯点亮与整镜联动光的质量试验

两条母版和两组对照均为真实视频，144 帧、24 fps、6 秒。每项都保留同秒整画面、局部放大、流程输入指纹、全段阈值和 Hypit 回执。三个实际输出的原声音轨逐样本一致。第一版与改进版沿用相同阈值，结果按各自实际制作路线登记。

## 海岸镜头的整镜联动光

固定相机和原车材质。对照 A 只改全景的色温和曝光。候选 B 把原 H3 静帧可追溯的亮度标尺、原车面的法向近似和轮胎接地点一起用起来。天空保留云形，玻璃、车身亮带和路面分别响应。地面阴影在原片两轮接地点附近做软投影，并保留路面的划线、纹理和最紧的接触暗部。车身局部复用海岸同母版第 116 单的原 H3 VAE、隔离秩三真实解码差。纹理补偿和环境、投影层在本地计算，之后由 Hypit 重新交付。没有新增主模型、VAE 或权重更新作业。

| 全段检查 | 初版 | 修订版 |
| --- | ---: | ---: |
| 原路面高频纹理相关中位数，门槛 0.9500 | 0.9492 | **0.9526** |
| 投影通过强度门槛的帧数 | 144/144 | **144/144** |
| 投影中位降亮，8 位亮度级 | 4.96 | **5.71** |
| 车窗暖度变化，R−B 数字级 | 8.86 | **8.82** |
| 车漆超出整体调色的暖度变化，R−B 数字级 | 22.85 | **22.83** |
| 叠加后与本单目标参考的区域误差 | 1.91 | **1.91**，全景调色对照为 10.25 |
| 严格门槛 | 8/9 | **9/9** |

初版按像素做亮度衰减，路面高频相关略低于阈值。修订版把阴影作为铺在道路上的低频亮度差，再用原轮胎和路缘保护区限制范围。天色和材质仍沿用上面的同一方向。当前结论限于海岸六秒镜头中同一天空、场景与车型的光照重组。阴影是由同镜头车轮投影得到的屏幕空间近似，真实太阳角度、外部标定及跨母版审片另验。

[母版](evidence/twilight/master.mp4) · [仅调色 A](evidence/twilight/ab.mp4) · [实际 Hypit B](evidence/twilight/improved.mp4) · [重点区域](evidence/twilight/details.jpg) · [全画面对照](evidence/twilight/comparison.jpg) · [初版负结果](evidence/twilight-before.json) · [九项门槛及交付](evidence/twilight/summary.json)

## 同灯壳的点亮与受光

使用原 H3 的暗场尾视母版。留住四个原镜头灯罩跟踪，通过原图灯芯的强度推算光源变化轮廓。在 **1.16–1.78 秒**渐亮，**3.92–4.51 秒**回到原照明。A 只改灯芯亮度，B 把亮度投到附近已跟踪的保险杠漆面和磨光地面。只在灯附近添加光线，并按实片遮挡控制覆盖位置。按原声 PCM 的哈希验证 A、B 与母版。

| 全亮阶段的逐帧区域亮度中位值，8 位亮度级 | A 只改灯芯 | B 增加漆面与地面受光 |
| --- | ---: | ---: |
| 原灯芯 | +18.28 | **+16.97** |
| 保险杠漆面 | −0.22 | **+8.63** |
| 地面反射 | −0.17 | **+8.35** |

早期版只读到了灯壳外形标注。它缺少车身漆面掩码，保险杠区域没有可测受光，严格门槛为 **8/10**。修订版逐帧使用与母版指纹相符的车辆前景及漆面，再对保险杠亮带减量并柔化。最终 **57 帧**的全亮区同时测到灯芯和两处受光，亮度与操作曲线相关 **0.9968**，越出批准区域的合成前写入为 **0**，画面严格门槛 **10/10**。

B 的完整技术链使用 **ModelArts 隔离 CPU 上的生产同版本原 H3 VAE**。把原片与光学参考各裁成 107 帧、256×192 的叠对区域，原模型分别编码成 **1×24×32×12×16**。对齐灯芯、保险杠和地面区域后写入潜变量差。隔离秩三的边缘拟合使用 1,357 个训练格和 456 个留出格，留出激活 RMSE **0.007032→0.006742**，权重等效前向误差约 1.97×10⁻⁸。未授权区域的潜变量写入为 0。两次真实解码取差，把它与对位光学引导的高频细节和原片合回，再导出完整 **144 帧 Hypit 成片**。

原 H3 量化矩阵在单独 CPU 进程中反量化到浮点计算。四次原 VAE 作业累计执行墙钟 **487.559 秒**，本轮 Hypit 两个对照合计构建 **23.09 秒**，新增 **视频主模型和 NPU 队列作业均为 0**。保留每次的原始输入和输出指纹、原模型文件与生产常驻进程保持一致的证据。此结果覆盖同一原尾灯壳的位置灯与制动点亮状态。灯壳造型、新车灯走线、实车标定和独立内容审片需单独验证。

[母版](evidence/taillamp/master.mp4) · [只改灯芯 A](evidence/taillamp/ab.mp4) · [三处光响应 B](evidence/taillamp/improved.mp4) · [近景](evidence/taillamp/details.jpg) · [全画面对照](evidence/taillamp/comparison.jpg) · [实际潜变量和解码图](evidence/taillamp/latent-details.jpg) · [母版 VAE 裁片](evidence/taillamp/vae-neutral-crop.mp4) · [编辑后 VAE 裁片](evidence/taillamp/vae-edited-crop.mp4) · [初版负结果](evidence/lamp-before.json) · [仅本地光学参考试验](evidence/lamp-local-only.json) · [十项门槛及交付](evidence/taillamp/summary.json)

## 复核与重放

归档回执包含每条最终 MP4 的 SHA-256，以及画面和音轨指纹。重放需具有项目现有已登记的原母版与海岸同母版第 116 单原 H3 VAE 解码缓存。下列命令会在 `.runtime/quality-round/light-lamp` 建立新 Hypit 实验工程，既有生产服务保持原样。模型暂存目录路径与任务原始标识只在原本的研究回执中。

```sh
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless \
  python research/quality-round/light-lamp/experiment.py scene --revision 2
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless \
  python research/quality-round/light-lamp/experiment.py lamp --revision 3
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless \
  python research/quality-round/light-lamp/lamp_crop.py --matrix dequant
```

第三条命令使用经过资源预检的单独 ModelArts CPU 进程，同一时刻只允许一个 CPU 任务。现有合格回执可直接用于本地复核。
