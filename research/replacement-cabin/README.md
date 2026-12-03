# 座舱副驾状态局部替换

**实际成片已完成两个版本。** 第一版用固定的横向边界遮挡，在夹克中间留下了明显断层。第二版从空座母版逐帧逐列追踪仪表台上缘，使用距遮挡线前 9 像素的渐变，保住服装下半段并在仪表台处自然遮住。两版都走 ModelArts 原 H3 VAE、隔离秩三及实际 Hypit 导出。第二版覆盖 **144 帧**，主驾驶、玻璃、仪表台保护区的逐帧 RGB 均差 P95 分别为 **0.864、0.932、0.621**，原声逐样本一致。 [第二版完整片](evidence-v2/cabin-variant.mp4) · [修前修后同秒图](evidence-v2/occlusion-fix.jpg) · [ModelArts 与 Hypit 回执](evidence-v2/summary.json)

本目录只处理一个已经有原 H3 回执的、小范围问题：**同一固定座舱镜头中，副驾从空座变为开场时已坐稳的黄衣乘客**。它不是任意人物身份替换，也不声称可以把某位真实演员迁入任意车辆。

## 可追溯输入

| 用途 | 真实文件 | 原 H3 回执／约束 |
| --- | --- | --- |
| 空座源片 | `lienyu-h3-ad-workbench/cabin-reference-pilot/results/25201-empty/video.mp4` | SHA-256 `1e07…e5b`；原 H3 FL2VA，25201，首帧条件片 |
| 已坐稳目标 | `lienyu-h3-ad-workbench/cabin-reference-pilot/results/25201-occupied/video.mp4` | SHA-256 `30bc…e5b`；同一模型、种子、机位的独立 H3 请求 |
| 姿态／纹理来源 | `lienyu-h3-ad-workbench/cabin-passenger-pilot/results/25201-occupied/video.mp4` | SHA-256 `66d9…c2c2`；其第 120 帧是上述已坐稳首帧构造时的乘客来源 |

三个来源的完整任务号、模型名称、首帧哈希和视频哈希在相邻的 `results/remote-receipt.json`、`results/remote-summary.json` 与两个 `README.md` 中。空座与已坐稳条件片都是 6 秒、144 帧、24 fps、384×256；实际局部写入对齐到 Hypit 已批准的 576×384 母版网格。

## 本轮做了什么

运行 `control.py` 会读取**已批准的** `.runtime/replacement-cabin/hypit/mother-oy78htoj/sized-master.mp4`，并构造：

- `guide`：仅在图像左侧副驾人体语义区写入已坐稳目标的像素；
- `matte`：144×384×576 的 `float32` 局部权重；
- `guard_primary_driver`、`guard_cockpit`、`guard_glass`、`guard_outside`：硬保护区，与 matte 不重叠；
- `control.json`：源片、规范化母版、目标、供体和控制包的 SHA-256，以及用途和边界；
- [第一版局部引导同秒图](evidence/keyframe-guide.jpg) 用于观察初版结构。

四个关键点 0.5／2／3.5／5 秒的高权重支持像素数会写入 `control.json`。因此可以先检查：黄衣人是否始终在副驾，再检查右侧主驾驶、方向盘、仪表台与上方玻璃是否未被导入目标片的生成差异污染。

## 验证范围

第二版实际成片覆盖本组固定机位的**指定已坐稳状态**。进一步需要验证的项目有：

- 任意人物身份的一致性、换脸或授权肖像交付；
- 人物大幅动作、手指接触、视线和跨镜头连续性；
- 第二条母版、不同光线及主副驾接触关系的整段审片。
