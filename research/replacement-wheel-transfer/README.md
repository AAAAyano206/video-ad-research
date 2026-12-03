# 第二条 H3 母版的近侧后轮迁移

沿用海边银车试验的原创五组分叉轮辐，母版换为归档的电车站红车。实际 H3 作业使用 FL2VA INT8，画面为车尾四分之三视角。以归档的三个轮胎标注区分远侧轮、近侧后轮及近侧前轮，再在近侧后轮的亮色轮圈上逐帧拟合轮心、椭圆及倾斜。近侧前轮明显更窄，作为道路方向参考并在本轮设为保护区。

| 检查 | 实测 |
| --- | --- |
| 结构引导 | **144/144 帧**有可用近侧后轮。5.58 秒改动 **2,809 像素**，前轮改动 **0 帧** |
| 护栏 | 轮胎、轮拱、路面接地、近侧前轮和编辑区外在 RGB 引导中均为 **0 改动像素**。原轮圈到近侧接地点的最小纵向差为 **12.704 像素** |
| 路面相对方向 | 144 帧可求道路变换。后轮估算角度中位 **0.000515 弧度/帧**，只有 1 个窗口达到可判方向的门槛 |
| 原轮辐复核 | 连续帧中有 137 对通过极坐标相关性门槛，各对最大相关的角位移均未超过 0.045 弧度 |

原镜头的路面与轮辐均缺少稳定的转向证据。本轮固定在中性参考相位，验证轮型贴合、遮挡与接地。放大图里新轮辐比原片偏清晰。后续若要核算转向或速度，需要有可辨路面标记与连续转动轮辐的参考镜头，并在实际交付编码之后复测。

## 实际成片

已从第二条原 H3 母版经真实原 H3 VAE、隔离秩三和 Hypit 完成 **6 秒、144 帧**样片。成片的轮拱、轮胎、接地和近侧前轮逐帧 RGB 均差 P95 为 **1.22、1.16、0.45、1.23**。原声逐样本一致。近侧后轮保留了原片的位置与遮挡并呈现同款轮型，原轮可辨方向不足所带来的运动限制仍在。 [原母版完整片](evidence/source-master.mp4) · [迁移成片](evidence/wheel-variant.mp4) · [同秒图](evidence/comparison.jpg) · [实际回执](evidence/summary.json)

## 复跑

将 `--source` 和 `--sizing-receipt` 指向原第二母版的实际 Hypit 尺寸准备文件及回执。

```sh
uv run --offline --python 3.12 --with numpy --with pillow --with opencv-python-headless \
  python research/replacement-wheel-transfer/control.py \
  --source .runtime/replacement-wheel-transfer/hypit/mother-sbmn5_z1/sized-master.mp4 \
  --sizing-receipt .runtime/replacement-wheel-transfer/hypit/mother.json \
  --out .runtime/replacement-wheel-transfer/control
```

输出 `controls.npz` 包含 RGB 引导、局部编辑权重与保护蒙版。`control.json` 关联原 H3、归一化作业和控制素材。`same-time-guide.jpg` 展示母版和引导的五组同秒全景与后轮放大图，`wheel-poses.json`、`wheel-motion.json`、`source-motion-review.json` 保存逐帧拟合和路面及轮辐对照，供成片阶段复测。
