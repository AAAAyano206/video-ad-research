# 用 Hypit 局部重建带叠化和混音的广告

选取已有潜空间样批的 007 与 014 作为同一模板的两笔输入。两版保留同一母版开场、收尾和原声。Hypit 在中段安排进出各半秒叠化、跨过第一个剪辑点的渐现图层和独立校验音。三次构建均使用 Hypit 0.3.3 的本地端点。**本轮新增 H3 生成调用为 0。**

![同一时刻对照，007 整片、014 整片、014 局部重建](evidence/same-time.jpg)

## 怎样比较

| 构建 | 输入与目标 | 浏览器实渲 | 原生操作 | 构建墙钟 |
| --- | --- | ---: | ---: | ---: |
| A | 007 整片，另保存首尾两个范围的成品 | 432、132、132 帧 | 15 | 16.699 秒 |
| B 全量 | 014 整片，复用 A 的母版、校验音标准化结果 | 432 帧 | 5 | 13.468 秒 |
| B 局部 | 同一个 014 模板，继续复用 A 的头尾成品 | 168 帧 | 5 | 9.161 秒 |

第 144–287 帧是原来要换的车镜。原母版连续作为底层，车镜在第 132–143 帧渐入，第 288–299 帧渐出。动态图层在第 138–179 帧出现，声音在第 138–161 帧叠加一个带渐变的校验音。由这些依赖划出 **[132, 300)**，记法包含第 132 帧，到第 300 帧之前结束。另两段各 132 帧，直接从 A 的已完成产物中取回。Hypit 构建归档为这两段记录了原 Build 的 build-output 地址，导出文件 SHA256 与原产物一致。

![Hypit 时间线与实测，图层、混音和范围](evidence/timeline.png)

本次浏览器实际捕获 **432→168 帧**，减少 **61.1%**。日志中实际解码的源帧 576→312。两种 B 都执行媒体检查、标准化、画面渲染、音轨渲染及封装这五类本地操作，每项处理的范围和内容量不同。同一订单复跑为 13.042→9.228 秒，两次构建墙钟分别少约 **32% 和 29%**，并得到同一 MP4 摘要。计时包含 Build 启动和等待到完成。无重编码封装另计，本次 0.093 秒。人工验片和并发排队还需要独立计时。

## 成片核查

- 两种完整构建的音轨解码后逐样本一致。独立轨上的 1170 Hz 校验音实际在指定窗口升降，窗口外平均幅度约 1.1、中央约 3961.7，单位为 PCM16。这个声音用于验证相对混音。
- 本轮输出了完整可播的 18 秒局部重建样片。先从三个原生 Hypit 分段取出视频流，再用 FFmpeg 将画面与 A 的整段混音无重编码封装。成片为 768×432、24 fps、432 帧，音画两轨都从 0.000 秒开始，全轨解码 PCM 与 B 全量版一致。直接拼含 AAC 的三段试片会产生约 21.3 毫秒的画面起点偏差，取出各段纯画面后消失。
- 局部成片与同版本全量重建的逐帧 RGB 平均绝对差为 **0.734/255**。成片的解码画面逐像素等同各分段按时钟排列。在与全量版比较时仍有 H.264 编码上下文差异。
- Hypit 运行了范围渲染、音画编排和历史产物转发。受影响窗口由时间线人工登记。本轮实测一条模板、一笔换镜。跨范围改音、长字幕、浮层跟随车辆、自动计算影响范围及 800 条吞吐还需独立对照。

[播放局部重建样片](evidence/local-rebuild.mp4) · [逐项回执和输出摘要](evidence/receipt.json)

## 复跑

使用本仓库 Hypit 源码对应的 CLI。准备适用的 Node、FFmpeg／ffprobe、Chrome／Chromium，以及安装了 Pillow、NumPy 的 Python 3.11+。从仓库根目录执行，--work 指定一个尚未创建的临时目录。

    python3 research/hypit-native/run.py \
      --work /tmp/hypit-range-demo \
      --chrome '/path/to/chrome' \
      --materials automotive-ad-latent-demo

素材目录内需要 master.mp4、variants/variant-007.mp4 和 variants/variant-014.mp4。脚本把对应媒体拷入独立临时项目，生成 SVRUN，运行 Plan、Build、Get，保留原始日志并校验结果。完整局部重建样片位于临时目录的 B-remux.mp4。指定 --evidence 可将复跑图和汇总写至另一个目录，避免覆盖本轮归档。

实现对应的本地原始材料为 [范围渲染 Fragment](../../hypit-upstream-main/packages/html-video/src/fragment.ts)、[SVRUN 的显式复用](../../hypit-upstream-main/docs/quickstart/run.md#reusing-results)、[画面编排](../../hypit-upstream-main/skills/hypit/references/production/visual-clips.md)与[音频编排](../../hypit-upstream-main/skills/hypit/references/production/audio-clips.md)。
