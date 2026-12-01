# Hypit 原生叠化的镜间依赖

本试验固定三条既有 H3 六秒素材，只替换最后一镜的红车／蓝车版本。Hypit 0.3.3 用原生 `visual:Motion` 在河景上叠加尾镜，浏览器逐帧计算透明度，再由本地 HTML Provider 生成 17 秒成片。两个版本共享同一条已归档的 18 秒音轨，只使用前 17 秒。

时间线共 408 帧，24 fps。第 0–143 帧为开场，第 144–263 帧仅河景，第 264–287 帧为 24 帧叠化，第 288–407 帧仅末镜。尾镜透明度在第 264 帧为 1/24，随后逐帧线性增加，第 287 帧为 1。完整预登记见 [design.json](design.json)。

`run.py` 为每个尾镜版本生成独立 SVML 和 SVRun，执行 Hypit 的 `plan → build → logs → get`。`tap.py` 作为该项目 HTML Provider 的 FFmpeg 包装器，将 Chromium 送入原生编码器的 PNG 字节流完整保存，同时原样转发给 FFmpeg。正式结果位于 `results/native/red-tail/` 和 `results/native/blue-tail/`：

- `ad.svml`、`ad.svrun` 和 `source-bindings.json` 记录编排与素材绑定；
- `plan.json`、`build.json`、`execution.json`、`get.json` 和 `receipt.json` 记录每阶段结果；
- `browser.pngstream` 是 408 张连续 PNG 的兼容归档，未解码、未重新编码；
- `native-encode-argv.json` 保存原生编码参数；
- `final.mp4` 是 Hypit 的正式交付成片。

执行方式：

```bash
python3 lienyu-h3-ad-workbench/hypit-transition-pilot/run.py \
  --hypit /path/to/hypit-0.3.3

python3 lienyu-h3-ad-workbench/hypit-transition-pilot/verify.py
```

正式两组均由 Hypit 0.3.3 完成，每组解析四个本地媒体绑定，计划 11 个本地操作，生成模型调用为零。`verify.py` 重新检查文件摘要、408 张浏览器帧、计划与执行记录，并核对两个版本的完整解码 PCM 是否一致。前编码帧的镜间影响范围和连续 H.264 的额外传播须分别报告。
