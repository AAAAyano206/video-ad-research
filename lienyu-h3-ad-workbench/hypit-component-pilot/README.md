# Hypit 多镜头组件组合试验

## 出发点

此前 Hypit 已经真实完成过两类工作：把两段 15 秒车辆镜头拼成 30 秒成片，以及把两段 15 秒车镜头与一段 6 秒无车插镜拼成 36 秒成片。后一项还验证了只重算受车漆影响的两个镜头、复用无车插镜，H3 调用从 3 次减到 2 次。旧流程里的 `affected` 由实验脚本事先填写，Hypit 主要负责素材绑定和本地合成。

本试验进一步验证模板组件的作用。模板声明三段镜头、主角车在哪些镜头可见、可编辑属性是什么，以及红色和蓝色的候选素材。一次业务请求选择 `hero-car / vehicle.paint_color` 后，解析器把选择传播到所有可见该车并声明该属性的镜头。无主角车的插镜保持固定。

## 实验内容

[模板](template.json)包含三个连续的六秒镜头：

| 镜头槽位 | 内容 | 可选择素材 |
| --- | --- | --- |
| `opening-car` | 展厅里的主角车 | R2 红车母版、R2 人工补标蓝车 |
| `shared-insert` | 无主角车的河面插镜 | 固定素材 |
| `closing-car` | 暗部服务车位里的主角车 | R2 红车母版、R2 人工补标蓝车 |

四次工程组合分别是红／红、蓝／红、红／蓝、蓝／蓝。这里的两个位置表示前后两个车镜头的素材选择。这四组不是“两车型 × 两颜色”的产品演示。

每组都通过 Hypit 0.3.3 的原生 `plan → build → get` 链路运行。四组共用同一份 SVML Author Source，SVRun 只改变三个镜头槽位的文件绑定。`run.py`还会做以下检查：

- 根据业务属性和实体可见关系计算受影响镜头，不直接接收手工 `affected` 列表；
- 保存每组 Hypit 原生计划、构建、执行日志和成片回执；
- 对每个六秒区间重新解码，同一素材绑定必须产生相同区间，不同素材绑定必须产生不同区间；
- 四条成片的解码音频必须一致；
- 构造一个指向不存在槽位的非法 SVRun，要求 Hypit 原生 plan/preflight 拒绝。

## 实测结果

四组均由 Hypit 0.3.3 完成 `plan → build → get`，产生四条 18 秒成片。每组计划和执行 9 项本地操作，Provider 请求和 H3 调用均为 0。业务属性解析得到的受影响镜头分别为 0、仅开场、仅收尾、开场与收尾。四组的完整解码 PCM 音频哈希一致。

源素材绑定和最终解码区间需要分开表述。同一绑定的开场与收尾区间逐像素一致。固定的中间插镜在“后一个车镜头变蓝”的两组中有 30/144 帧与红／红基线不同，共 7,565,907 个 RGB 通道样本改变，平均绝对通道差为 0.092/255，最大差为 22。严格的“同素材绑定必得逐像素相同成片区间”检查因此失败。连续 H.264 编码会跨镜头维持编码状态，本试验尚未单独证明差异来自哪一种编码机制。

非法绑定负对照被 Hypit 原生 plan/preflight 拒绝，返回 `UNKNOWN_SOURCE_EXPORT`，错误为 `unknown source export shot-99.video`。这说明不存在的镜头槽位不会被当成可构建成片继续执行。

## 运行

安装或准备 Hypit 0.3.3，并提供本地 FFmpeg、FFprobe。脚本还使用 Pillow 生成对照图。

```bash
python3 -m venv .hypit-component-venv
.hypit-component-venv/bin/python -m pip install numpy Pillow
.hypit-component-venv/bin/python \
  lienyu-h3-ad-workbench/hypit-component-pilot/run.py \
  --hypit /path/to/hypit \
  --ffmpeg /path/to/ffmpeg \
  --ffprobe /path/to/ffprobe
```

结果写入 `results/`。主汇总为 `results/summary.json`，四行三列对照图为 `results/contact-sheet.jpg`。每个组合目录保留 `ad.svml`、`ad.svrun`、`plan.json`、`build.json`、`execution.json`、`receipt.json` 和 `final.mp4`。

## 证据边界

业务属性到镜头槽位的传播由本试验脚本根据声明式模板中人工标明的实体可见关系完成，Hypit 原生层负责解析 SVML／SVRun、检查绑定、计划本地操作、渲染和导出。当前未实现从任意自然语言需求自动抽取业务属性，也未使用 Hypit `build-record` 复用历史构建节点。

Hypit 把三个镜头重新编码为一条连续 H.264 成片。即便中间插镜绑定同一个源文件，它在最终成片中的解码像素也可能受相邻镜头和连续编码状态影响。脚本保留严格逐像素检查，并在失败时记录改变的通道样本数、平均绝对差和最大差，不把素材绑定正确等同于最终区间逐像素相同。

素材来自已经揭盲的 R2 开发样本。试验验证组件组合、影响推导和合成正确性，不重新评定换色严格通过率，不代表两款指定车型，不证明广告质量或合格成片成本下降。
