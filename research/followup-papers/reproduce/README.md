# 三篇论文的证据与复现路径

## 公开复核

本次审阅补充数据、记录与公开复算脚本可用 [证据指纹清单](evidence-manifest.json) 核对。正文链接指向固定证据提交。正式论文的文件指纹随论文索引登记。

仅检查文件身份时，可用 Python 3.11 及以上，不需要 FFmpeg、模型或 GPU。

```sh
python3 -B research/followup-papers/reproduce/verify.py --hash-only
```

公开复算还需要 PATH 下的 FFmpeg 和 FFprobe。实际复核环境为 Python 3.12.13、NumPy 2.3.5、Pillow 13.0.0 和 OpenCV 5.1.0.95，安装版本与软件包散列见 `uv.lock`。视频基线使用 FFmpeg 9.1、libavcodec 63.24.100（Apple arm64 构建），已归档 Hypit 出片使用 0.3.3。`--locked` 根据锁安装，空缓存可联网获取软件包。

```sh
uv run --locked --project research/followup-papers/reproduce python -B research/followup-papers/reproduce/verify.py
```

这个命令会检查清单、核对车漆批次档案与 101 个媒体文件，再复算首轮车漆留出、轮毂公共帧对、车标三臂、场景篇 13 条既有成片、飞水时序、第二条飞水母版的两种颜色路径和湿路三臂分区数据，随后核对用量账本。媒体解码采用单线程。版本不同导致逐帧、PCM 或媒体元数据产生差异时，报告比较失败，便于核对工具链与参考文件。新复核结果经显式路径另存，论文基线可以直接比较。

车型照片审计需要另外取得固定版本的 CFV `data/test.zip`，或其解压后的原始 JPEG 目录。传入 `--cfv-source` 后，一键入口按 35 张原图指纹取样，在系统临时目录恢复已发布的蒙版并复算 23 张留出照片；命令退出时自动清理临时输入，不修改仓库。

```sh
uv run --locked --project research/followup-papers/reproduce python -B \
  research/followup-papers/reproduce/verify.py --cfv-source /path/to/test.zip
```

## 复现边界

| 证据 | 在公开仓库可做 | 需要授权工作区或独立素材的操作 |
| --- | --- | --- |
| 车漆海岸批次、林间编码和入口秩 | 核对所有发布文件的散列、900 对和单格计算，读回林间四秩实际出片和记录 | 重新提取完整的材质及逐帧蒙版分数，或重生成林间不同秩的原 H3 隔离 CPU 解码，需要原参考、历史张量和授权模型 |
| 结构替换、车轮、车型照片和车标 | 核对公开配对成片和逐项记录，复算已记录的共同轮辐帧对；以 `--cfv-source` 复核 23 张留出照片 | 从头跟踪遮挡、重建同一轮面和补底需要原载体视频与跟踪蒙版 |
| 环境、雨雾与灯光 | 逐帧核对 13 条早期成片；飞水评审补验包含公开评估坐标、六条后续成片和成对读数；湿路尾灯可读取公开 MP4 | 重建新增散射层需要原 H3 底板、受控遮挡与 Hypit；重跑归档的 VAE 差分需要授权模型和有指纹的输入资产 |

复现原生路线时按实测账本分别登记输入时间轴、模型或等效入口版本、跟踪与参考准备、隔离编码和解码、Hypit 构建与成片 PCM、失败阶段和选择性返工。内部中间物、模型、本地 Hypit 运行与新生成属于独立条件，公开读取阶段不会连接 ModelArts。研究结果如需用于素材交付，需按各目录记录查明照片、数据集、人物参考和标识的授权范围。
