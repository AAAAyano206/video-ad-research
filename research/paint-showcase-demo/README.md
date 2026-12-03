# 汽车广告换漆演示

默认展示同母版换漆。同步播放器可以切换同一光色下十种车漆的完整成片，百条总览展示所有交付片的 5.58 秒画面。轮毂试样与后续替换方向放在补充入口。

下载 ZIP，完整解压后用 Chrome 或 Edge 打开文件夹中的 `index.html`。同步视频、同秒图、耗时数据和作业回执均包含在包里，可离线使用，无需安装 Python 或运行脚本。[下载离线演示 ZIP](https://github.com/AAAAyano206/video-ad-research/releases/download/paint-showcase-20261203/automotive-paint-showcase.zip)

## 重新构建

在已有真实运行产物的研究电脑上，从项目根目录用 Python 3.11+ 构建。脚本使用 `.runtime/` 中的轮毂回执和百条成片，以及 FFmpeg 和 ffprobe。普通 Git 克隆不会带上这些运行产物，播放请使用上面的预构建 ZIP。

```sh
python3 research/paint-showcase-demo/build.py
```

输出到 `.runtime/paint-showcase-demo/汽车广告换漆演示.zip`。成本明细覆盖三条直生对照、100 条解码和 15 批 Hypit 构建。离线演示中的 75/100 对应原发布批次，后续独立复核达到 83/100。整批原发布 MP4 从百条工作台查看。[100 条工作台发布页](https://github.com/AAAAyano206/video-ad-research/releases/tag/paint-grid-20261203) · [后续复核](../paint-grid-format/README.md)

可取得已验明指纹的车型参考 PNG 时，设计部分会附母版同秒原图和实际 H3 参考作业回执。没有此份资料的构建仍可正常回放换轮毂和换漆证据。
