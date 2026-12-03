# 领导演示离线包

默认展示同母版换漆。同步播放器可以切换同一光色下十种车漆的完整成片，百条总览展示所有交付片的 5.58 秒画面。轮毂试样与后续替换方向放在补充入口。

从项目根目录用 Python 3.11+ 构建，需已有实际轮毂证据、同母版 100 条真实交付、核算审计、FFmpeg 和 ffprobe。

```sh
python3 research/leadership-demo/build.py
```

输出到 `.runtime/leadership-demo/汽车广告-领导演示.zip`。解压并双击 `index.html`，或直接打开同目录生成的解压版。成本明细随网页离线呈现，覆盖三条直生对照、100 条解码和 15 批 Hypit 构建。整批 MP4 从已发布的工作台查看。 [100 条工作台发布页](https://github.com/AAAAyano206/video-ad-research/releases/tag/paint-grid-20261203)

可取得已验明指纹的车型参考 PNG 时，设计部分会附母版同秒原图和实际 H3 参考作业回执。没有此份资料的构建仍可正常回放换轮毂和换漆证据。
