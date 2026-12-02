# 给 100 单和 800 单分别做 ControlNet 分流验证

**新母版的 100 条只改车漆和光线，实际流程把 ControlNet 旁路。** 车型、场地和原驾驶员在订单里保持一样。原 H3 在 ModelArts 生成的新母版、100 条订单、白模的结构回执三方指纹已经对上。结构分析提供的车身遮罩用于保护潜变量编辑中未选的区域，白模用于本轮控制分支实验。实际导出由 Hypit 处理。

![ControlNet 分流在 100 条订单和 800 条压力工作负载中的控制层工作量](route-comparison.png)

## 本工程实测

CPU 测试使用 Gitee 固定版本 `f5ca67f` 的真实桥接，保留 50 个主块、10 个控制块。两幅输入取自**新母版第 0 帧和第 96 帧**的实测跟踪白模。运行官方 Diffusers 的小尺寸随机初始化 H3-Image 代码，固定每条请求的初始张量。两条路线都为应执行的订单跑主干，只改变实际是否进入控制分支。第一轮预热剔除，之后交换 A、B 顺序测 5 次，计时区间为控制张量已准备后的 CPU 转发。

| 样本 | 仅调低强度 | 物理旁路 | 张量复核 |
| --- | --- | --- | --- |
| 100 笔实际车漆×光线订单的结构路由 | 每单仍经过控制分支，共 16,000 块行 | 100 笔直接旁路，0 个控制块行 | 100/100 逐元素相同 |
| 800 笔设计的混合压力订单 | 人物 160 笔先挂起，剩余 640 笔全过控制分支，共 102,400 块行 | 160 笔路线接白模，480 笔纯色调、光线及环境表面修改直接旁路，共 25,600 控制块行 | 实际运行 640/640 逐元素相同 |

这里的「块行」表示一个视觉张量行通过一个模块。两条路线主干工作量一致，800 压测中控制块行少 **75%**，主干和控制合起来少 **12.5%**。这组比例只适用于记录中的请求组合。800 笔里挂起的人物要求来自当前母版在 **49 个取样帧中没有可靠骨架与脸向**，因此能力计数中不算完成。这个压力实验测的是桥接分流，没有用预训练视频控制权重完成 800 条变体。派生过程的文字 token 与压力试验的控制块行要分开看。 [完整路径计数和 CPU 计时](route-receipt.json) · [结构取样证据](../structure-evidence/master-structure.json)

## 与 Hypit 成片的端到端绑定

用新母版的实际订单 **001、002** 独立重跑 Hypit 本地导出。认证使用固定几何的 100 单中两笔的真实输入和归档成片指纹，Hypit 外部供应商请求是 **0**。重解码两条成片音轨，按每条每声道 **288,000 样本**逐字节验证，与原 H3 源母版相同。逐条画面差异和保护区是否稳定继续按内容核验，音轨相同只验证声音。 [本地导出绑定回执](hypit-bypass-binding.json) · [Hypit 交付说明](../delivery-readme.md)

## 800 条生产线中怎样用

1. **调色、调光和只改表面环境的一笔**，先根据结构掩码走原 H3 VAE 潜空间。在调度上明确交给 Hypit 的源镜头、输入指纹和锁定项，直接跳过 ControlNet 计算。
2. **车身轮廓、人物姿态、脸向或空间轮廓要改变的一笔**，才走具备有效像素结构输入的模型分支。原 H3 FL2VA 当前已通过部分权重形状预检，Ref2VA 剪枝版的 AdaLN 文件头形状不支持直接加载公开权重。视频时间布局、QKV、量化及改后画面都需在隔离环境用配对样本验证。
3. **结构信号缺口的一笔**，像本次看不到驾驶员的外景，先维持挂起或分配到独立座舱母版，保留订单与原因。Hypit 在生成完受控镜头后组装、复用音轨，并保存技术、内容和业务三个验收结果。 [原权重文件头预检](../../controlnet/modelarts-compatibility.json)

## 复跑

在仓库根目录运行。准备上一轮 ControlNet CPU 环境与本轮经 [结构提取](../structural.py) 生成的白模帧。实际接入使用 Gitee 的固定提交与新母版指纹。

    /tmp/h3-controlnet-cpu-env/bin/python research/fresh100/controlnet/route.py \
      --upstream ../h3-research-references/h3-image-controlnet \
      --source-video .runtime/fresh100/sources/master.mp4 \
      --source-receipt research/fresh100/inputs/receipt-summary.json \
      --orders .runtime/fresh100/orders.json \
      --structure-receipt research/fresh100/structure-evidence/master-structure.json \
      --condition white_a=.runtime/fresh100/structure/control-png/white-f000.png \
      --condition white_b=.runtime/fresh100/structure/control-png/white-f096.png \
      --repeat 5

复核成片时，把已按 Hypit 交付说明产生的 `delivery.json` 路径交给绑定脚本。脚本可核对同批部分订单，也可以核对全部订单。

    python3 research/fresh100/controlnet/bind_hypit.py \
      --orders .runtime/fresh100/orders.json \
      --delivery .runtime/fresh100/delivery/delivery.json \
      --master-source .runtime/fresh100/sources/master.mp4 \
      --raw-variants .runtime/fresh100/decoded
