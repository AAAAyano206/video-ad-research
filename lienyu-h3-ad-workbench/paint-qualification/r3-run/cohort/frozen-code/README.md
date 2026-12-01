# R3 母版队列的实际运行快照

本目录四个运行文件与一份冻结回执逐字节取自 2026-12-01 已启动的 ModelArts R3 采集目录。四个原件的 SHA-256 分别匹配回执的 runner、protocol、mask_assembly、source_rules。冻结回执 SHA-256 为 `2b6540e3643ccef823fcfdd91d1cc145017c9a37bf1725e5f693c9411f354102`。队列启动后主目录脚本增加了摘要守卫。已启动的这批素材继续使用此处锁定的版本，摄取、重放和标注校验均可追溯。

原资产另在 ModelArts R2 归档上直接计算摘要，与 R2 的目标组、自动组回执分别比对一致。

| 资产 | SHA-256 |
| --- | --- |
| 原 H3 车色方向 color.safetensors | 69ca4d9228f7bc13dbae36fb5e2b0e9f32c012c9eda55df6a4edcfc9e9a3a918 |
| 原 YOLO 分割权重 yolo11n-seg.pt | 55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152 |

ModelArts 的 H3 Python 环境加上原工作台 dependencies 后实测可导入 Ultralytics 8.3.230 的 YOLO 类、OpenCV 4.9.0、Pillow 11.3.0、PyAV 19.0.2 与 PyTorch 2.7.1+cpu。分割的 YOLO 库及权重来自 R2；H3 视频生成使用 ModelArts 上的原 NPU 服务。ffmpeg 与 ffprobe 为 4.2。独立下游 prepare_media.py 使用兼容的 -vsync 0。执行分割前指定 R3 自己可写的 YOLO_CONFIG_DIR，避免写回 R2 配置。

源片标注覆盖七类保护对象，每类必须显式记录 marked 或 absent。marked 必须对应带同名 kind 的逐帧区间多边形。验证器核对原片 SHA-256、144 帧范围、顶点合法性与两端点相同拓扑，原 R2 标注读取器允许多边形保留附加的 kind 信息。源片标注冻结独立于颜色供体和随机方向；本记录只描述运行身份与环境。
