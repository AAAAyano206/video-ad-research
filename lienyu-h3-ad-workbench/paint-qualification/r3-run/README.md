# 原 H3 / ModelArts 的 R3 预注册队列

此目录提供执行入口。实际进度由独立队列中的回执和评分记录确定。九例保持注册顺序，正式 H3 生成仅在 ModelArts 原 H3 部署运行。阅读或编辑文档不会提交推理。母版采集、原包重放、目标方向、等范数随机方向各运行九次。离线蒙版与色板处理不调用 H3。

## ModelArts 配置

将本目录、上级的 `experiment.json`、归档 R2 代码和边界试验实现复制到同一个有权限的工作区，保留相对结构。也可用下列路径参数指向已有只读文件。核对工作节点实际启用自定义节点及磁盘根目录。R3 入口只连本地的已启动服务，提供回执与输出文件的客户端隔离。启动、分配设备和归还隔离服务仍使用已有 ModelArts 调度环境。

| 设置 | 内容 |
| --- | --- |
| `R3_STATE` | 新建独立实验工作目录，保存回执、蒙版、盲评等。默认本目录下 cohort。 |
| `R3_CONFIG` / `R3_R2_CODE` / `R3_BOUNDARY_CODE` | R3 预注册 JSON、原 R2 代码目录、原 paint-boundary-pilot/run.py 的实际绝对路径。 |
| `H3_EXPERIMENT_BASE` / `H3_PYTHON` | 已部署的实验桥接根目录，含 scripts/run_h3.py 以及 source/h3_bridge，使 run_h3 与 conditioning 均可导入；原部署 Python。 |
| `R3_WORKER_URL` | ModelArts 机器本地已启动的原 H3 ComfyUI 服务，默认 127.0.0.1 的 8192 端口。 |
| `R3_PACKAGE_ROOT` | 该服务的 LienyuH3 节点所用的真实条件包父目录。R3 采用预注册、独有的场景和种子包名。 |
| `R3_DIRECTION` / `R3_YOLO_WEIGHTS` | 原 R2 的 assets/color.safetensors 和 assets/yolo11n-seg.pt。两者摘要均按 R2 回执校验。 |
| `PATH` | 包含原部署的 ffmpeg、ffprobe。后处理 Python 使用 PyAV、OpenCV、NumPy、Pillow、Ultralytics 和 PyTorch。 |

ModelArts 上 R2 的 Ultralytics 随工作台 dependencies 目录提供。后处理用原 H3 Python，并把该目录加到 PYTHONPATH，把 YOLO_CONFIG_DIR 指向可写的 R3 专属目录。运行快照和依赖核对见[本次实际部署记录](cohort/frozen-code/README.md)。

在本目录运行。每次启动前先用同一模型节点和同一组冻结规则。首次采集时入口记录预注册、执行程序、规则、方向、桥接程序摘要。

```bash
python h3_runs.py list
python h3_runs.py capture
python prepare_media.py sources
```

`sources` 可在部分母版采集完成后重复运行。把各自 `source-only/<case>/` 中的完整源片与带帧号的抽帧板交给只看母版的标注者。按 [源片标注规则](SOURCE_RULES.md) 提交 `source-annotations/<case>.json`。用 `source_masks.py freeze` 校验全部九个文件、几何和源片哈希，冻结后再生成变体。

```bash
python source_masks.py freeze
python h3_runs.py replay
python source_masks.py build
python prepare_media.py render
python prepare_media.py blind
```

原包 A0 要对齐解码 RGB 和 PCM。蒙版计算只读源片和预先冻结的标注。对每例保存自动蒙版、源片人工标注原规则、修订主组、主组蒙版随机方向、纯 H3 目标方向。修改条件方向、色板来源、蒙版、源片或实现需另开队列。可恢复的服务提交记录在各镜头目录；若请求已送达但客户端未获得明确回执，读取服务历史核对该请求后再恢复，避免重复调用。

两位独立评审各自只获得 `results/review/blind/` 的副本。按六项判据观看完整匿名视频后分别返回 CSV。运营者将两个 CSV 保存为私有目录中的 reviewer-1.csv 和 reviewer-2.csv，记录分歧与裁决，再复用 R2 的 `summarize_review.py` 生成分组报告。未解决分歧、不可判断项按 U。只有六项全 P 才严格通过；母版、A0 或生成失败的样本仍在正式分母内单报，不能拿替补样本替换。若出现不完整队列，标准盲评入口不会伪造缺少的候选。

## 本轮可复核的执行记录

ModelArts 上独立队列位于原工作区的 `r3-paint-23101-09` 目录。实验复用 R2 的排他租用脚本和原部署。ComfyUI、scripts、source 指向 R2 对应目录，本轮 packages、实例输出与日志各自存放。采集时使用的四个源文件与原始冻结回执保存在[运行快照](cohort/frozen-code/README.md)。

九条母版均来自实际 MiniMax-H3 请求。可用 `capture_audit.py` 逐条重查预注册输入、模型、归档条件、初始噪声、视频分辨率和实际帧数。[母版回执](cohort/capture-audit/receipt.json)及[统一时点抽帧](cohort/capture-audit/sources.jpg)支持复核。源片补标由独立 AI 标注者观看原视频后描绘，后续评审只接收匿名包。

评分已锁定，可依次运行 `python qualify.py lock` 与 `python qualify.py release` 复核。核验范围包括匿名媒体、36 次真实 H3 请求、冻结蒙版与九次原包重放的解码画面和音轨。详见[正式结果](../README.md)及[逐条判定](cohort/results/review/qualification/report.json)。
