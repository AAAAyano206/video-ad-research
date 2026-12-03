# 同一镜头的两属性订单

海岸母版的轮毂、远景花田和雨后路面已经分别通过实际成片校验。本轮测试两种轮毂分别与两种场景配成四单，验证组合后仍保有两项可见改变、轮毂运动和母版音轨。

## 怎么组合和验收

- 先对齐两路母版原片 SHA、缩放版 SHA、144 帧的位置以及各自的原 H3 隔离解码和 Hypit 输入回执。两路分别使用已取得的隔离潜变量结果。
- 以同一母版画面为零值，将两路实际像素差限定在各自的跟踪区域。轮毂沿逐帧轮廓写入，环境与天气在自己的区域写入。超过有效遮罩强度的交叠必须另做联合引导。
- 用实际 Hypit 输出复验两路目标保真、轮拱与接地及轮辐滚动、原声，也检查未编辑区。轮毂和场景分别与只改其中一项的实际成片对比。原片与成片按相同 48 kHz 双声道 PCM 口径验证。

## 实测

**4/4 组合过筛。** 四条都完成了真实 Hypit，轮毂目标偏差占单改信号的最差 P95 为 **6.62%**，场景为 **5.72%**，上限 **20%**。保护区最差 **1.478/255**，上限 **1.8/255**，音轨逐样本一致。把场景全帧作为最后一步覆盖的控制组 **0/4** 能保住轮毂，尽管它的画面时钟和音轨同样正确。

**轮毂与两种场景的有效编辑区域没有重叠。** 另取已有花田与雨后路面的两份引导，实际在 **144/144** 帧检测到显著交叠。每帧交叠中位 **22,095 像素**，有 **1,080 个像素时点**要求相反方向的颜色变化，按规则转入联合引导。这一步是实际引导检查，尚未生成两种场景叠加后的成片。

本轮新增原 H3 主模型和 VAE 调用均为 **0**，使用既有模型产物。合成在像素域完成，Hypit 做实际交付。计时只覆盖当前缓存齐备的本机实验，不外推 800 单吞吐。

- [雨后道路与轮毂同秒图](evidence/weather-wheel-comparison.jpg) · [花田与轮毂同秒图](evidence/environment-wheel-comparison.jpg)
- [组合订单和对照的实际回执](evidence/composition.json) · [重叠拦截回执](evidence/overlap-probe.json) · [固定验收条件](rubric.json)

## 复跑

在原实验工作区运行下面两条。本地归档需保留对应的原 H3 解码和 Hypit 输入。

    uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow python research/transfer-validation/composition/compose.py --work .runtime/transfer-validation/composition/replay --publication .runtime/transfer-validation/composition/replay-evidence

    uv run --offline --python 3.12 --with numpy --with opencv-python-headless --with pillow python research/transfer-validation/composition/overlap_probe.py
