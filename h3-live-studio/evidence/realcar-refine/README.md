# 灰色 458 的同屏复核

[打开工作台播放](http://127.0.0.1:8765/realcar/) · [下载 15 秒对照片](comparison.mp4) · [适合单页插图的放大对照](comparison.jpg) · [视频回执](comparison-receipt.json)

上排把实拍、修前和修后放在同一时间轴连续播放。下排标出两处放大细节。第 10 秒看侧窗和门板，第 12.5 秒看车头入光和前轮接地。每一行中，相同数字指向同一类型的观察区域。三路以 24 fps 解码，各 360 帧，合成静音。

参考片从上轮相同的实拍片准备，经过裁切、慢放。三路对照用于技术评论。独立实拍参考保留在本地。[上轮包含原 H3 的对照](../realcar-pilot/README.md) · [实拍、车型与街景许可](../realcar-pilot/NOTICE.md)

## 两处实拍对照结论

先用轮心、轮胎落点和路面亮暗界线校准，后保留镜头和影线再调材质。本轮只新渲染了这一条。 [轮位与影线](alignment.jpg) · [测量口径](review.json) · [实拍标点](landmarks.json) · [校准轨迹](camera-track.json)

| 时点 | 修后的变化 | 与实拍的差距 |
| --- | --- | --- |
| 第 10 秒 | 车窗后能分辨座椅和人影，门板上的整条亮带收敛。 | 实拍门板的反光会随街景而变，修后仍偏冷。 |
| 第 12.5 秒 | 前翼和窗框局部受光，前轮下方保留暗部。 | 轮下影子仍深，门板缺少实拍的暖反光。 |

## 重做对照

已有三条 15 秒、24 fps 视频时，可用 FFmpeg、ffprobe 和 Pillow 重做复核视频、图与回执。

```sh
python3 h3-live-studio/evidence/realcar-refine/assemble.py reference.mp4 before.mp4 after.mp4 /tmp/realcar-refine
```

如不是在 macOS 上运行，可使用 `--font` 指定覆盖简体中文的本机字库。

单路修后片和渲染参数在本机 `h3-live-studio/.runtime/archive/realcar-pilot/30/`。渲染时将校准轨迹放入 `camera`，用 `ferrari-458 / graphite / street` 和 `refinement: "alignment"` 可复查轮位与阴影，`refinement: "final"` 加入最后的车漆和玻璃等改动。
