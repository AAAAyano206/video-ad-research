# 图文演示使用的可控三维画面

新版工作台使用 [visual/](visual/) 下的五套细节车身模型、车漆材质、港湾实拍环境、摄影棚 HDR 光照和独立地面。车身素材的色漆、玻璃、轮胎、灯组和内饰都有各自的材质。追溯文件见[车模来源与许可](visual/models/NOTICE.md)和[环境来源与许可](visual/environments/NOTICE.md)。

新版使用 Three.js 和 Chrome WebCodecs。需要 Node.js、Chrome 或带 H.264 视频编码的 Chromium、FFmpeg 及 FFprobe。在本目录下执行 `npm ci --prefix visual`，然后从工程根目录启动工作台。可以通过 `H3_CHROMIUM_EXECUTABLE` 指向现有 Chrome。本机组片继续使用母版的摄影机关键点与原声音轨。二次着色修改主车身材质，保留玻璃、橡胶件、座舱和旅行车双色饰件。

## 镜头、光线和地面

`visual/studio-look.mjs` 提供弧形摄影棚和轻微地面倒影，也保留五块虚拟柔光板供光照对照。当前样批从实拍的 Photo Studio 01 获得灯光反射。`visual/coast-look.mjs` 将港湾照片接到有岸线、系缆柱和磨损标线的近景。港湾主灯对齐实拍全景里的太阳方向。两个环境都根据车身投影产生车影，并在四个轮胎位置保留接触阴影。停车绕拍经过原母版的同一组时间与角度点，相邻镜位的速度平滑过渡。当前批次导出 960×640、24 帧每秒。

## 早期代理模型

以下 Swift 程序作为流程和时间线回归的轻量对照保留。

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
