# 场景论文追加验证：飞水遮挡与湿路尾灯

## 飞水：先保住车体，再找可见路面

两轮各用同一原 H3 底板实际导出三条 Hypit 成片。每条 6 秒、144 帧、24 fps，384×256，解码 PCM 与原 H3 母版逐样本相同。底板已包含归档原 H3 VAE 成对解码、隔离秩三和原有雨效。本轮改变的是新增散射层的位置与时序。新增 H3 与 VAE 作业均为 **0**。两次变体构建分别 **5.139、5.923 秒**，另计母版准备和结果测量。精确值见构建回执。

| 实际成片读数 | 第 33–45 帧（12 帧） | 第 96–107 帧（11 帧） |
| --- | --- | --- |
| 第一轮原窄窗，正位／迟 26 帧 | 0.000／0.000，未通过 | 1.590／0.000，通过 |
| 第二轮原窄窗，正位／迟 26 帧 | 0.000／0.000，未通过 | 1.663／0.000，通过 |
| 第二轮事先登记的可见路面窗，正位／迟 26 帧 | 1.634／0.000，通过 | 1.121／0.000，通过 |

数值为各窗正亮度逐帧平均后取中位，单位为 8 位码值。第 40、100 帧用于解释图，未计入上表。第 40 帧，原窄窗的 95.6% 为归档车辆前景，软路面权重均值仅 0.00061。第二轮保持原遮挡，沿轮后下方寻找首个可见路面位置再新增散射。两个阶段顶带、前轮内区、后轮接触区域对照差 P95 均为 0。可见路面第一、第二段的测量区域面积中位分别为 594.5、704.0 像素。该轮验证同一镜头的小幅水花层能出现在可见路面。原窄窗的首段仍为零。轮胎接地点、飞水粒径和视听真实度仍缺独立人工或实际素材真值。

- [实际画面对照图与时序](visible-road.png)
- [第一轮协议](PROTOCOL.md) · [逐帧及构建回执](results.json) · [原样](evidence/unchanged.mp4) · [正位](evidence/registered.mp4) · [迟位](evidence/delayed.mp4)
- [第二轮协议](VISIBLE-ROAD-PROTOCOL.md) · [逐帧及构建回执](visible-road-results.json) · [原样](visible-evidence/unchanged.mp4) · [正位](visible-evidence/registered.mp4) · [迟位](visible-evidence/delayed.mp4)

## 湿路行驶的制动次序归档配对复算

重新解码同一实际湿路母版的四个归档 Hypit 输出，核对 144 帧时钟、PCM 和成片指纹，新增生成和导出 **0** 次。以源标记划定镜片与湿路两个粗窗，对先弱后强与先强后弱直接同秒比较。强减弱中位数在第一、第二段（22、27 帧）分别为 **7.549／4.359** 级（镜片）、**7.769／6.445** 级（湿路）。8 帧间隔内两路差异的绝对值中位数分别为 **0.036／0.019** 级。顶部 RGB 均差的逐帧 P95 三个处理臂均为 **0.499**，包含原媒体编码差。结果支持这一行驶母版照到湿路的响应也能随原设强弱顺序变化。照度标定、不同灯壳和跨镜独立评估仍需分别验证。

[成片时序](wet-lamp-readback.png) · [固定协议](LAMP-PROTOCOL.md) · [全部逐帧数据](wet-lamp-results.json) · [四条既有 Hypit 成片入口](../../funding-pilot/lamp/README.md)

## 重放

在仓库根目录使用 Python 3.12、NumPy、Pillow、OpenCV 和 FFmpeg。下列命令不新增 H3、VAE 或 Hypit 作业。第二轮可见路面窗需要原车前景蒙版档案；公开成片不依赖蒙版即可播放。两轮的 `--export` 路径需要本地可核对的预 Hypit 载体、原始 H3 母版、原前景蒙版及已有 Hypit 环境，仅启动实际本地研究工作目录。

```sh
python -B research/followup-scene/closure/rain_contact.py
python -B research/followup-scene/closure/visible_road.py
python -B research/followup-scene/closure/wet_lamp_readback.py
python -B research/followup-scene/closure/plot.py
python -B research/followup-scene/closure/plot_lamp.py
```
