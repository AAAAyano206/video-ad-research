# R3 反光排除因果开发实验

本目录验证一个具体问题。R3 源片标注把 `reflection` 整块设为保护区后，漆面反光下方的原红色是否因此被保留下来。

实验只使用三条已经揭盲的 R3 失败片，所以结论属于开发集诊断，不能计入 R3，也不能回答新的九条盲测是否能达到 9/9。供体色相、换色公式、源片、冻结蒙版、音轨和编码入口均沿用 R3，没有新增 H3 调用。

三个实验臂如下。

- `B0` 原样复算冻结的 `revised.npz`。
- `F` 只加入同时满足原红色信号、既有 `reflection` 多边形、既有 `include` 和冻结前景的像素。其余排除类别继续保护。
- `N` 在整个 `reflection` 及全部冻结保护区之外尝试逐帧面积对照。候选按冻结的红色色相、饱和度、红色优势、与现有漆面距离和像素索引依次排序。候选空间不够时保留真实 shortfall。

复现命令如下。

```bash
/tmp/h3-image-palette-venv/bin/python \
  lienyu-h3-ad-workbench/paint-mask-causal-r3-dev/run.py
```

程序直接调用 R2 的 `paint_parts.decode`、`paint_parts.transfer` 和 `paint_v2.render`。正式汇总在 `results/summary.json`，逐片蒙版、三臂视频和回执在 `results/<case>/`，展示图在 `figures/reflection-causal-comparison.jpg`。

本地复算在三条片上都复现了 R3 回执中的编码前改色像素总数，冻结蒙版文件与归档运行文件逐字节相同。本机重新编码后的 H.264 解码像素与 R3 归档不完全相同，因此交付视频上的实验臂差异统一与同一台机器重建的 `B0` 比较，归档差异另列在回执中。

### 原环境复演及材料复核

将冻结蒙版传回初次 R3 使用的 ModelArts 环境，逐项核对原脚本和输入摘要，再渲染三条源片的三个组。三条 B0 的 MP4 文件均与最初 R3 归档逐字节相同。九条交付的原音轨均保持，原环境中 F 与 B0 的四百三十二个解码帧有二百八十八帧不同。该步骤只用原 CPU 后处理，新增 H3 生成请求为零。[原环境逐片回执](original-runtime/results/receipt.json) · [原环境源片与两种改色规则的抽帧](original-runtime/results/comparison.jpg)

在实验变体之外，两位独立 AI 各判了 64 个固定源片点。原来被“反光”排除、仍带红色的 16 点中，13 点被两人判为漆面，1 点为非漆部件，2 点意见不同。实验新纳入其中 15 点，保留了这个非漆部件；反光区以外另有 7 个一致判为漆面的样点仍漏选。分层抽样结果仅描述这里的点。[原片抽样与两份独立记录](material-audit/README.md) · [四个实际观察点](material-audit/results/material_examples.jpg)
