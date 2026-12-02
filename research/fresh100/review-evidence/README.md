# 新母版批量样片的独立复核

复核使用视频文件、冻结订单和实际运行回执。播放器中五个检测时点为 0.50、1.50、2.75、4.25 和 5.50 秒，订单矩阵为十种车漆和同一场景的十种光照处理。全片六秒均属于编辑范围，完整声音另行解码核验。

## 能确认的证据

- **源文件。** 主素材是本轮新生成的银灰轿跑。红、蓝、绿三条独立 H3 输出只供对比。用同一新母版与冻结结构遮罩在 CPU 上重做 20 份基础参考文件，并逐个匹配已送 VAE 编码的文件哈希。
- **文件与路径。** 检查已解码的视频时间戳、音轨、物理媒体哈希、编辑张量和独立 VAE 解码回执。Hypit 版另核对全部运行目标及最终文件的原声。
- **画面接近程度。** 用五个抽帧的 48×32 面积缩采样比较画面，减少压缩细微差异对查重的影响。探针低于 1/255 只告警。同照明比较车漆固定区域，同车漆比较天空固定区域。玻璃、轮胎梯度与像素差作为局部漂移线索。
- **质量判读。** 单帧图用于筛选。五时点独立试片看到车漆仍会在门板、前翼和窗沿出现原银灰或分块。原 H3 对照的漆色较连续，造型和挡墙细节会变化。产品、人物身份和全片业务验收另有口径。

[五时点目视记录](pilot-observations.json) · [试片量化回执](pilot-receipt.json) · [中性光红色消融](pilot-variant-001.jpg) · [亮光钴蓝消融](pilot-variant-015.jpg)

## 实际交付复核

完整解码 Hypit 母版和 **100 条**成片。100 条均为 6 秒、24 fps，完成独立音画校验。100/100 条的解码 PCM 和本轮原 H3 母版一致。100 份编辑潜变量、VAE 图任务与成片解码画面摘要分别不同。与原 VAE 解码片比较，Hypit 交付经过视频编码，像素摘要有变化。

五时点低分辨率筛查比较 4,950 对，没有低于或等于 1/255 的近重复告警。最低一对为 068 与 098，差为 1.701/255。固定一项后比另一项，共 450 对车漆和 450 对光照。车漆及天空探针的同组最弱差分别为 14.318 和 13.153，两者均高于预置告警阈值。

逐一查看 100 条成片第 2.75 秒，另外看四条代表试片的五个时点。八个彩色组共 80 条，因部分漆面仍呈银灰或反光边界不连续列入复看。石墨灰和珍珠白共 20 条，单帧仍不足以确定颜色是否满足色板。以上是画面筛查，尚无产品或整片业务签收。

[交付逐条回执](delivery-receipt.json) · [红蓝绿独立原 H3 对照](direct-vs-latent.jpg) · [最终四条试片五时点](final-pilot-timeline.jpg)

[目录 001–025](catalog-001.jpg) · [目录 026–050](catalog-026.jpg) · [目录 051–075](catalog-051.jpg) · [目录 076–100](catalog-076.jpg)

## 复算

需要 Python、NumPy、Pillow、FFmpeg 及当前样批的本机归档。脚本只读已有素材和回执，不提交模型任务。

```sh
python3 research/fresh100/review.py pilot --replay-basis \
  --observations research/fresh100/review-evidence/pilot-observations.json \
  --out /tmp/fresh100-pilot-review

python3 research/fresh100/review.py vae --out /tmp/fresh100-vae-review

python3 research/fresh100/review.py delivery \
  --upstream-audit /tmp/fresh100-vae-review/review.json \
  --observations research/fresh100/review-evidence/catalog-observations.json \
  --out /tmp/fresh100-delivery-review
```
