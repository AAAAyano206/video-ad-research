# 汽车广告换漆演示

默认展示同母版换漆。同步播放器可以切换同一光色下十种车漆的完整成片，百条总览展示所有交付片的 5.58 秒画面。轮毂试样与后续替换方向放在补充入口。

双击本目录的 `index.html`，用 Chrome 或 Edge 打开即可离线播放。同步视频、同秒图、耗时数据和作业回执都在本目录。分享时复制或打包整个 `paint-showcase-demo`，保留 `assets/` 与网页文件的相对位置。[打开换漆演示](index.html)

## 重新构建

预构建页面可以直接播放。更新演示内容时，在有完整研究产物的电脑上从项目根目录用 Python 3.11+ 构建。脚本使用 `.runtime/` 中的轮毂回执和百条成片，以及 FFmpeg 和 ffprobe。

```sh
python3 research/paint-showcase-demo/build.py
```

构建后的目录在 `.runtime/paint-showcase-demo/paint-showcase-demo/`。成本明细覆盖三条直生对照、100 条解码和 15 批 Hypit 构建。离线演示中的 75/100 对应原发布批次，后续独立复核达到 83/100。整批原发布 MP4 从百条工作台查看。[100 条工作台发布页](https://github.com/AAAAyano206/video-ad-research/releases/tag/paint-grid-20261203) · [后续复核](../paint-grid-format/README.md)

可取得已验明指纹的车型参考 PNG 时，设计部分会附母版同秒原图和实际 H3 参考作业回执。没有此份资料的构建仍可正常回放换轮毂和换漆证据。
