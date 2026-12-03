# 领导演示离线包

通过同步播放器、实际作业回执和同一时刻的放大证据，演示换轮毂、同母版 100 条换漆与光色批次，以及后续六类替换的技术走法。

从项目根目录用 Python 3.11+ 构建，需已有实际轮毂证据、同母版 100 条真实交付、FFmpeg 和 ffprobe。

```sh
python3 research/leadership-demo/build.py --cost-json research/leadership-demo/cost.json
```

输出到 `.runtime/leadership-demo/汽车广告-领导演示.zip`。解压并双击 `index.html`，或直接打开同目录生成的解压版。离线包不需要启动服务。页面只附两个实际换漆代表样片和 100 条同秒图，整批 MP4 从已经发布的 100 条离线工作台查看。 [100 条工作台发布页](https://github.com/AAAAyano206/video-ad-research/releases/tag/paint-grid-20261203)

浏览器按「同步播放」「同秒验收」展示既有真实作业。需要原工位再次实跑时，在项目电脑执行[现场讲稿](presenter.md)中的命令。

可取得已验明指纹的车型参考 PNG 时，设计部分会附母版同秒原图和实际 H3 参考作业回执。没有此份资料的构建仍可正常回放换轮毂和换漆证据。
