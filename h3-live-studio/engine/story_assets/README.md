# 汽车广告的可控三维画面

本目录定义五种原创通用车身（轿跑、轿车、SUV、皮卡、旅行车），提供五种车漆和两套取景环境。灯组、车身、轮胎和环境物件均由程序生成。输出是可控三维渲染，可明确看到车顶、座舱和货斗随车身类型变化。取景空间分别为有顶展厅和临海公路。

所有渲染使用同一场景调度。车停在原地、车头朝右，镜头从车尾斜后方移动到驾驶员一侧的侧面。车辆类型、漆面和环境通过三个独立参数注入。车身类型是原创通用造型，示例素材的商品名称不进入三维模型。

## 编译并检查一帧

macOS 需要系统提供 Metal，安装 Xcode 或 Xcode Command Line Tools 即可用 Swift 编译。运行下列命令前请安装 FFmpeg，并在本目录打开终端。

```sh
swiftc -O render.swift -o /tmp/h3-story-render
/tmp/h3-story-render --vehicle pickup --paint green --environment coast --width 384 --height 256 --fps 24 --frames 1 --start 12 | ffmpeg -f rawvideo -pixel_format bgra -video_size 384x256 -framerate 24 -i - -frames:v 1 pickup-coast.png
```

| 参数 | 值 |
| --- | --- |
| `--vehicle` | `coupe` 轿跑、`suv` SUV、`pickup` 皮卡、`wagon` 旅行车、`sedan` 轿车 |
| `--paint` | `blue` 深蓝、`red` 红、`silver` 银、`green` 绿、`black` 黑 |
| `--environment` | `studio` 展厅、`coast` 临海公路 |
| `--width`、`--height`、`--fps`、`--seconds` | 默认 384、256、24、15。每帧输出宽 × 高 × 4 字节的 BGRA。 |
| `--start`、`--frames` | 从指定秒数取样，从第一个样本起输出指定帧数。可用于同一时点对照。 |
| `--camera` | 共享运镜的 JSON 文件。时间以秒表示，角度从正后方为 0°、驾驶员正侧面为 90°。可选的距离比例默认 1。 |

```json
[
  {"time": 0, "azimuth": 35, "distanceScale": 1.08},
  {"time": 5, "azimuth": 59, "distanceScale": 1.05},
  {"time": 12, "azimuth": 87, "distanceScale": 1.01},
  {"time": 15, "azimuth": 91, "distanceScale": 1}
]
```

程序把相邻镜位锚点线性插值，按固定帧率取样。程序输出原始画面到标准输出，错误输出去标准错误。视频编码和音轨由上层工作台交给 FFmpeg。
