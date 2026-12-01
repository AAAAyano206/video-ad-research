# 半秒叠化的知识卡复测

本轮在新成片出现前冻结 [SVML](template/ad.svml)，再由未参与历史卡编制的执行者只读模板，预先给出末镜变化的预计影响范围。预测锁定后，才用 Hypit 0.3.3 对红色末镜和蓝色末镜分别执行原生 `plan → build → logs → get`。

两版均使用同一开场、河景、H3 末镜素材体系和同一条音轨。总时间为 420 帧、17.5 秒。开场占第 0–143 帧，河景占第 144–287 帧，末镜从第 276 帧开始，因此第 276–287 帧形成 12 帧叠化。原生 `visual:Motion` 将末镜透明度从第 276 帧的 `1/12` 线性增加到第 287 帧的 `1`。

正式结果在 `results/native/`。每个版本保存冻结 SVML 副本、SVRun、素材绑定、Hypit 各阶段回执、420 帧 Chromium PNG 字节流、原生编码参数和 17.5 秒成片。两组均只执行 11 项本地操作，外部 Provider 请求、未解析请求和新增 H3 调用均为零。

`verify.py` 在构建后重新核对摘要、Hypit 执行记录、浏览器帧数量及完整音轨。两版编码前第 0–275 帧一致，第 276–419 帧不同。完整解码 PCM 精确相同。该实测结果应与预先锁定的预测单独比对，避免成片信息进入预测。

复现方式：

```bash
python3 lienyu-h3-ad-workbench/research-cards/half-second/run.py
python3 lienyu-h3-ad-workbench/research-cards/half-second/verify.py
```
