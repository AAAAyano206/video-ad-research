# ControlNet 在结构控制和权重修改中的作用

本轮把 Gitee 协作工程从 `4b574b7` 更新到 **`f5ca67ffa757473022b3e24ed40a5a4d24fce3cb`**。本地用座舱结构试验的第 0 和第 23 帧做了**零文字结构信号对照**，并把更新范围限制在控制分支，实测主干参数保持不变。这里能回答结构图是否进入实际桥接代码、控制分支能否独立更新。汽车视频的姿态、人物一致性和交付效果需要在匹配的训练权重上量。 [Gitee 固定版本](https://gitee.com/hubinix/h3-image-controlnet/tree/f5ca67ffa757473022b3e24ed40a5a4d24fce3cb)

## 本工程实测 · 同一初始噪声换骨架

![两帧座舱骨架和三组输出张量对照](bridge-comparison.png)

输入是[合成座舱结构试验](../structure-controls/README.md)用上游程序输出的 OpenPose 两幅骨架图。测试加载固定提交的 `attach_control_branch`、`separate_control_projections`、`wrap_forward_with_control` 与 `build_control_rows` 函数。运行实际的官方 Diffusers H3-Image Transformer 和 VAE 类，配合小尺寸、随机初始化模块及自制 safetensors 测试夹具。主干仍有 50 块，控制分支仍在第 0、5、…、45 块插入；图像经过 VAE 和打包得到 16 行 × 196 列控制张量。实验用 CPU，文字编码调用为 **0**，生成视频数为 **0**。热图展示输出张量的变化量。 [逐项数值](bridge-result.json) · [桥接源码](https://gitee.com/hubinix/h3-image-controlnet/blob/f5ca67ffa757473022b3e24ed40a5a4d24fce3cb/experiments/h3-image-controlnet/controlnet_bridge.py)

| 对照 | 实测结果 | 对流水线的含义 |
| --- | --- | --- |
| 不传控制张量 | 逐元素等同基准，实走 0 个控制块 | 已经复用的镜头可直接跳过控制分支 |
| 传入骨架 A，强度 0 | 输出逐元素等同基准，仍实走 10 个控制块 | 把强度设为零不能替代旁路，调度要省下的是实际计算 |
| 骨架 A，强度从 0.5 到 1.0 | 对基准的张量平均绝对差从 0.14652 到 0.27268 | 有非零结构残差进入输出，数值幅度用于核对通断 |
| 固定强度 1.0 只换成骨架 B | 两幅骨架的输出张量平均绝对差为 0.01298 | 已看到输入变化贯穿控制链路，视觉姿态准确性仍需随训练模型实测 |
| 控制张量少一行 | 桥接抛出明确的行数不匹配错误 | 可以在作业入口按镜头检查结构张量与图像 token 布局 |

两种更新范围从相同权重、相同合成目标起跑，各走一个 AdamW 步骤。只训练输出投影时更新 **6,000** 个参数，只有输出投影发生变化。解冻全部控制分支时更新 **177,648** 个参数，输入投影、10 个控制块、首块前置投影和输出投影均发生变化。两组的主干权重哈希和梯度计数均保持原值，主干梯度数是零。本小样的参数量和损失只用于确认更新范围，训练模型的画质要另设测试。

## 协作者归档复算 · 全分支微调的收益和边界

![两条室内样例在 100 至 800 步的画质代理指标](upstream-quality.png)

协作者旧方案只训练 10 个输出投影，记录约 **0.29B** 参数。新方案约 **6.77B** 可训练参数，包含完整控制分支，H3-Image 主干仍冻结。该方案在协作者的室内静图实验里减少早期残影，但质感恢复有明显场景差异。本工程按仓中 100–800 步的原始数值复算健康分。这一量取相对强度 0 图像的饱和度比和锐度比中较小的一个，0.85 起为 OK，0.70 至 0.85 为 WATCH，低于 0.70 为 ALERT。第 800 步共两幅样例、两个强度，走廊为 **0.774／0.747（WATCH）**，空房间为 **0.448／0.400（ALERT）**，整体为 ALERT。该代理量会受场景纹理影响，不等同于空间结构得分。 [数值复算](upstream-quality.json) · [协作者原始记录与图证](https://gitee.com/hubinix/h3-image-controlnet/blob/f5ca67ffa757473022b3e24ed40a5a4d24fce3cb/docs/training-diary.md)

已更新的 Gitee 提交带训练代码、图证和数值，仓内未见协作者训练的 checkpoint。阿里 VideoX-Fun 有单独发布的视频 Union-2.0 控制分支，官方列出 Pose、Depth、Canny、Layout 等视频控制条件，并要求同时加载匹配的原 H3 视频主干。协作工程把视频分支嫁接到 H3-Image 的方法和上游公开视频权重是两条不同的装载路径。本工程已对公开视频分支和现有 ModelArts 主干做文件头预检。 [协作方调试记录](https://gitee.com/hubinix/h3-image-controlnet/blob/f5ca67ffa757473022b3e24ed40a5a4d24fce3cb/docs/controlnet-spatial-training-debug.md) · [公开视频分支模型卡](https://huggingface.co/alibaba-pai/MiniMax-H3-Fun-Controlnet-Union-2.0)


## 本工程实测 · 能不能接到现有 ModelArts 视频模型

通过 HTTP Range 只读取公开 Union-2.0 的 safetensors 文件头，核验 **144 个张量记录**和 10 个控制块，读入权重张量为 **0 字节**。同组在 ModelArts 只读核对生产模型文件头。公开分支第 0 块 AdaLN 投影为 **[96768, 2688]**，原 H3 FL2VA INT8 与它形状相同，当前 Ref2VA pruned INT8 则为 **[96768, 8]**。AdaLN 在这里把共享的时间状态变成该块调节参数。照搬协作者的「克隆主块再装控制权重」做法，在现有剪枝版会遇到张量形状冲突。FL2VA 可作为首个装载候选，仍需在隔离进程核对视频时间和位置排列、音频通路、量化、QKV 键映射与注入点，之后再用同镜头跑对照。 [公开权重文件头](public-union-header.json) · [只读兼容性比较](modelarts-compatibility.json)

## 复跑

在项目根目录执行。已验证 Python 3.12、Torch 2.15.0 和 Diffusers 0.43.0。前两个脚本默认把结果写到本目录，可用 `--output` 将结果写到临时目录。最后的公开权重脚本需要联网，默认只生成文件头回执。

```bash
uv venv --python 3.12 /tmp/h3-controlnet-cpu-env
uv pip install --python /tmp/h3-controlnet-cpu-env/bin/python \
  'torch==2.15.0' 'diffusers==0.43.0' 'transformers==5.19.0' safetensors Pillow numpy
/tmp/h3-controlnet-cpu-env/bin/python research/controlnet/probe.py \
  --upstream ../h3-research-references/h3-image-controlnet \
  --pose-a research/structure-controls/evidence/openpose-f00.png \
  --pose-b research/structure-controls/evidence/openpose-f23.png
/tmp/h3-controlnet-cpu-env/bin/python research/controlnet/upstream_metrics.py \
  --upstream ../h3-research-references/h3-image-controlnet
/tmp/h3-controlnet-cpu-env/bin/python research/controlnet/inspect_union.py
```

进入视频试验时只选一个已有座舱镜头。固定原潜变量和噪声，逐一比较关闭控制、白模边缘或深度、骨架、面部朝向、组合。先登记左右座位、遮挡和时间线，再分别测关节、头向、整段轨迹、车窗及背景保护，并记录零控制旁路和真实控制分支的机时、各阶段 token 数和重试数。
