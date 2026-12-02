# 写实车身演示：同一条停车绕拍剧情的 50 条变体

[完整离线包](batch.zip)包含实际原 H3 母版、50 条 MP4、生成与派生回执以及双屏播放器。解压后打开 `index.html`。本机工作台的首页也可以按车型、车漆和环境筛选，并从同一个时点播放对照。[打开实测批次](http://127.0.0.1:8765/?job=826045b1-762c-4c33-b669-892f1b97c824) · [免 NPU 回放](http://127.0.0.1:8765/?sample=1)

![真实成片同取第 8 秒的单属性对照](comparison.jpg)

## 母版确定了什么

一条文字描述从浏览器提交后，ModelArts 原 MiniMax H3 生成 15 秒带声母版。车从头到尾停驻，摄影机从后斜侧沿驾驶员侧掠过，最后落到车身侧面。本批在原片 0、3、5、8、12 秒和最后一段取样，估计相机角度和距离的关键点。这个轨迹对应本次原片的车头朝左方向，由文件摘要绑定。用户新的母版默认使用同一停车绕拍脚本，需核对实际生成画面的走向与节奏。镜头角度来自人工目测，精确三维机位未知。[原母版](master.mp4) · [母版抽帧](master-timeline.jpg) · [生成回执](master-receipt.json) · [相机关键点](story-camera.json)

## 50 条实际变化

| 画面属性 | 选项 |
| --- | --- |
| 车身结构 | 双门轿跑、SUV、皮卡、旅行车、四门轿车 |
| 车漆 | 深蓝、赛车红、银灰、墨绿、曜石黑 |
| 环境 | 摄影棚／室内展厅、海岸港湾停车台 |

车型使用细节 GLB，保留实际建模的轮胎、轮辐、灯组、玻璃和内饰。车漆变体在具备清漆反射的车身材料上换色。棚拍从实拍的 Photo Studio 01 提取灯光，并调整透明车漆的光滑度。港湾在实拍远景上测太阳方向，让车影指向对应位置，同时保留铺装和岸沿。车轮在真实位置留有阴影，镜头在母版的原始角度点之间平滑加减速。全部使用同一组运动关键点、完整 15 秒和母版声音。以同一时点、同一观察角度对照，较长车身会稍拉远拍摄距离以保留完整轮廓。本批依然是通用类别车模的渲染演示，待品牌商品和广告画面验收。[本轮实拍反光对照](reflection-control.jpg) · [港湾影子对照](sun-direction.jpg) · [上一轮光线与地面](visual-finish.jpg)

成片 **50/50 技术通过**。每条 960×640、24 帧/秒、360 帧，总计 18,000 帧。50 个完整解码画面摘要互不相同，50 条完整解码原声均和母版相同。50 条都使用同一个摄影机轨迹指纹。[同剧情三个时点](paired-timeline.jpg) · [全组合定格](catalog.jpg) · [逐条回执](manifest.json)

同屏播放、筛选、刷新恢复及本机样批回放均在浏览器实测。[浏览器回执](browser-check.json)

## 实拍反光对照

在同一秒对照上一版虚拟灯、只换实拍棚灯、再调透明清漆三组。后两组灯光和车漆底色一致，只改变表层反光的锐利程度。港湾用全景中的太阳位置对齐车影，使用朝镜头的补光保留车身细节。

- [三组棚灯抽帧](reflection-control.jpg) · [港湾车影](sun-direction.jpg) · [复核条件](reflection-study.json)
- [只换实拍棚灯的蓝色轿跑](reflection-samples/blue-photo-only.mp4) · [只换实拍棚灯的黑色轿跑](reflection-samples/black-photo-only.mp4)

## 原 H3 参考视频编辑

用同类母版作为整段参考，在 ModelArts 继续做两条原 H3 Ref2VA 实物对照。红皮卡海岸的三种内容都出现了，片尾运镜超出了母版侧面。白 SUV 的轨迹接近母版，背景仍是原外墙。两个样本综合严格合格 **0/2**。[原生样片、分项判定和回执](../story-h3-pilot/README.md)

## 复验

工作台运行需要 Node.js、Chrome 或支持 H.264 编码的 Chromium、FFmpeg/FFprobe 和已有的 ModelArts SSH 配置。首次先在工作台目录执行 `npm ci --prefix engine/story_assets/visual`。回放归档无需连接 NPU。复算图板与 ZIP 对照需要 Pillow 和 FFmpeg。将离线包解压到临时目录，再把原 ZIP 和 `story-camera.json` 放到同一临时目录。将该目录及图板输出目录传入以下命令。

    python h3-live-studio/evidence/story50/audit.py /path/to/unpacked /path/to/figures

[车模来源与许可](../../engine/story_assets/visual/models/NOTICE.md) · [场景来源与许可](../../engine/story_assets/visual/environments/NOTICE.md)
