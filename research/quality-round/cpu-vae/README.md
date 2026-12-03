# 原 H3 VAE 的 ModelArts 隔离 CPU 路线

现有研究工位的 NPU 实际剩余空间约 **7.4 GiB／卡**。原始全尺寸 VAE 编码和解码的保守预检分别为 **18.60、15.78 GiB／卡**。这条备用路线使用同一 Notebook 和已安装的原 H3 VAE 权重，借用空余 CPU 和内存，保留 latent 文件输入与输出。它只执行视频 VAE，独立主模型参考仍使用已有回执。

## 在本项目里运行

以现有 ModelArts SSH 配置从仓库根目录运行，输出目录放在研究暂存区。每次只执行一项 CPU 工作。原 H3 视频 VAE 编码使用 **1 帧**或 **17k+5 帧**输入，宽高是 16 的倍数。常规六秒文件在编码前补到 158 帧，之后截取 144 帧。90 或 107 帧的局部镜头也符合编码时钟。

    python3 research/quality-round/cpu-vae/run.py bench fixture22.mp4 \
      --width 64 --height 64 --frames 22 --matrix dequant --timeout 220 --out .runtime/quality-round/cpu-vae/probe

    python3 research/quality-round/cpu-vae/run.py encode aligned-padded-158.mp4 \
      --matrix dequant --out .runtime/quality-round/cpu-vae/encoded

    python3 research/quality-round/cpu-vae/run.py decode edited.latent \
      --matrix dequant --frames 144 --out .runtime/quality-round/cpu-vae/decoded

编码输出 code.latent，解码输出可供下游使用的 hero.mp4，两者都记录实际用时、模型头指纹、输入输出哈希和内存峰值。隔离投影、蒙版、Hypit 封装、音轨和内容校验由相应研究步骤执行。

## 运行边界

- 私有低优先级进程，设置 8 个 PyTorch 运算线程及单个 interop 线程。运行前检查至少 64 GiB 可用内存。持续检查同一 cgroup 和主机可用量、32 GiB 的私有 RSS 上限、最长运行时间及生产进程标识。
- 工作文件、字节码与编译缓存隔离。CPU 子进程屏蔽 NPU 后端导入，无服务端口。检查实际执行设备为 CPU，原权重文件与常驻服务标识保持前后相同。
- native 模式保持安装环境的量化运算选择。ARM 部署的 eager INT8 分支可能很慢。dequant 模式用安装的原始 INT8+ConvRot 数据在私有进程中转换到 FP32，再运行原 VAE。两种模式使用同一 checkpoint，CPU 与 NPU 算术有差异，正式样片需核对同期重建误差和画面。
- 全尺寸 576×384 的原配置解码大致执行 **6 个空间瓦片 × 9 个时间块 × 每片 36 个 Transformer 层**。估计注意力及矩阵乘合计约 520 TFLOPs。按 80、150、250 GFLOP/s 持续吞吐做的推算分别约 108、58、35 分钟，尚未包含搬运与算子开销。实际运行先测短小片段及有效局部，复用可校验的中性编解码，调试片与合格交付片分列。

## 本轮实际连通

22 帧、64×64 的同一归档人物裁切执行了原 H3 VAE 的 CPU 编码和解码。**原权重载入与私有反量化 2.738 秒，编码 3.688 秒，解码 1.363 秒，远端全过程 13.643 秒**。独立复读输出确为 H.264、24 fps、22 帧。8 核限制内测得 **14.272 GiB** RSS，未提交常驻服务队列，原权重与服务进程前后一致。

小片来自既有 H3 作业中非交付用途的 25202 已坐稳归档，原图取左上角坐标 (78,37) 的 80×80 区域，以 Lanczos 缩放到 64×64。该次只证明可在不占用 NPU 的情况下跑通原 VAE 编解码。放大到真实部件和六秒全镜头的画质、时延分别以对应实验为准。[实际回执](probe-receipt.json)
