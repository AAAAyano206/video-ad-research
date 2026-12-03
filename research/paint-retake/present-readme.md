# 三色精修同帧工作台

离线工作台把**共同母版、上一轮修前、本轮精修候选和独立 H3 直出**排在同一行。颜色切换保留当前时间点。播放、暂停、逐帧和预设秒点联动四块画面。独立原声按钮只打开母版一条音轨，避免同时播放四条声源。

每种漆色另外生成一条完整 6 秒的四路对比 MP4，一张包含 **1.00、2.67、4.33、5.58 秒**的四路对照图。图通过源视频的实际帧号 24、64、104、134 抽取。完整对比视频使用母版原声，从封装后音轨解码并逐字节核对。

运行脚本使用三条最终选定的修后原始视频，文件名按红、蓝、绿对应 variant-001.mp4、variant-002.mp4、variant-003.mp4。程序调用本工程现有的 Hypit 原生视频交付，重新生成组装片，保存两个 Build 的回执。母版从这轮的新源视频原样拷贝到工作台。直接对照从之前已生成的三条源视频复制。

    python3 research/paint-retake/present.py \
      --repaired /path/to/selected-repaired \
      --hypit-crf 8 \
      --receipt research/paint-retake/present-receipt.json

默认工作台目录是 `.research-archive/legacy-demos/automotive-ad-paint-retake-demo`，双击其中的 `index.html` 即可使用。运行中间文件在 .runtime/paint-retake/presentation。复跑时可通过 --work 和 --bundle 指定新的空路径。脚本需要 Pillow、FFmpeg、ffprobe、可运行的本地 Hypit 和一款简体中文字体。

本轮离线成片采用 Hypit 本地媒体 Provider 的高保真配置。脚本在隔离 Runtime 的 FFmpeg 入口，只为 Normalize 和 Transform 的原生 H.264 编码加 CRF 8。其他编码和音频保持原有路径。正式运行归档了四次 Normalize 和四次 Transform 的实际配置回执。原设定仍可省去 --hypit-crf 复跑。

同一批锁定输入下，深红、钴蓝、翡翠绿的交付视频平均码率从约 0.18–0.19 Mbps 提高到 1.48–1.52 Mbps。与各自修后输入的全片 SSIM 从约 0.976 提升到约 0.994。三个修后候选和三个四路成片都保留共同母版完整音轨。 [交付与对比文件回执](present-receipt.json)
