# 蓝车机盖单条同帧审片

工作台同屏播放共同母版、上轮高保真蓝车、本轮机盖精修和独立 H3 直出。按钮可直接定位到 **4.58、4.67、4.71、4.75、4.83 秒**，分别对应第 110、112、113、114、116 帧。点「帧」按钮逐格检查，原声开关只控制共同母版。

离线包同时包含一条完整 **6 秒四路 MP4**、五时点四路整帧图、五时点机盖局部图，以及三时点玻璃与近轮局部图。局部图对四路用同一像素框。独立 H3 直出的机位和车身细节有自身变化，需结合整帧图查看。

修后素材经隔离的 Hypit 原生媒体检查、Normalize 和定长 Transform 交付。对编码操作实加 CRF 8。母版、上轮交付与独立直出在入包时均核对固定 SHA256。修后视频与四路 MP4 核对整段解码声音和共同母版逐字节一致。浏览器动画沿用可离线打开的三色工作台框架。

## 复跑

从仓库根目录运行，使用安装了 Pillow 的 Python、简体中文字库以及本项目可运行的 Hypit、FFmpeg 和 ffprobe。

    python3 research/blue-hood-fix/present.py \
      --raw .runtime/blue-hood-fix/selected/blue.mp4 \
      --receipt research/blue-hood-fix/present-receipt.json

默认工作台目录是 `.research-archive/legacy-demos/automotive-ad-blue-hood-demo`，双击其中的 `index.html` 打开。Hypit 运行、输出、回执和已验 ZIP 位于 .runtime/blue-hood-fix/presentation。复跑可以通过 --work 和 --bundle 指定未使用的目录。母版、上轮蓝车及独立直出都沿用准备好的冻结文件。
