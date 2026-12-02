# 原 H3 视频潜变量的局部编辑

使用已归档的 H3 VAE 视频潜变量和工作位 2、3。本轮新增 **10 次 VAE 解码，0 次去噪主模型调用，0 新文本 token**。使用同一批已冻结的参照、供体和生产权重。

## 车漆的区域保护

选取历史暮色条件下的 012 深蓝 SUV、024 红皮卡和 044 红轿车。银灰参照为 016、026、046。代码重算旧张量并验证逐元素相同。三个时点的人工作图只使用银灰参照。对照有旧宽区、同强度局部选区、局部选区加平滑和补强。

补强后，玻璃及车轮代理区相对银灰参照的平均像素绝差从 26.16、19.56、27.78 降为 7.24、6.37、8.02。漆面代理区中，目标色通道相对最强其他色通道的增益从 30.04、12.06、5.94 变为 29.08、15.05、8.70。各组按 144 帧平均，单位为 8 位 RGB 级。

三个样本是已揭晓问题的开发集，手工选区有边界误差。正式准入需对未见镜头做整段盲评。

[同秒图](results/paint-comparison.jpg) · [回执和指标](results/receipt.json)

## 天空与墙沿的分区迁移

选同车身暖色护栏和暮色石墙的潜变量差。SUV 015→016 和皮卡 025→026，分别只对上部天空和两边墙沿加差值。相对暮色参照，天空差从 20.50、21.84 降到 2.00、2.27，墙沿差从 51.29、53.75 降到 9.76、16.46。局部编辑时车辆区相对暖色源的偏差为 3.06–4.76，全幅替换为 44.00–45.59。

这验证了视频潜变量的分区迁移。两组原供体同时改变场景材质和时间光照。独立时间、交界处的自然程度、反光和投影一致性仍要实测。

[同秒图](results/context-comparison.jpg) · [四次新解码回执](results/context.json)

## 复现

在工程根目录运行，依赖 Python、NumPy、Pillow、FFmpeg 和授权的 ModelArts SSH。既有受控视频与潜变量张量可从私有运行归档读取。

```sh
ARCHIVE=h3-live-studio/.runtime/archive/latent-vae-delivery/34
python research/latent-paint/run.py --archive "$ARCHIVE" --scratch /tmp/h3-latent-paint --worker 2
python research/latent-paint/context_layer.py --archive "$ARCHIVE" --scratch /tmp/h3-latent-context --worker 3
```

新媒体和张量留在指定研究目录。汇总回执和对比图写到结果目录，可用 `--output` 指定其他位置。
