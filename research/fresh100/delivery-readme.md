# 新母版和派生镜头的 Hypit 交付

Hypit 将本轮母版和新编辑的镜头放到同一帧时钟下。每条目标通过原生媒体检查、Normalize 和定长 Transform，形成可独立追溯的本地 Build Output。SVRUN 把多个镜头列为同批目标，运行时只配置 media.local。最终封装逐条读取已完成 Build 中的 MP4 和母版完整音轨，以 FFmpeg 无重编码复用音轨。

本轮素材自身为 6 秒，交付亦为 6 秒。原母版的 32 kHz 双声道 AAC 直接复制。验收时统一解码为 48 kHz 双声道 PCM，逐字节检查交付音轨与源母版相同。验收逐条解码 H.264，检查 24 fps、144 帧时间格、384×256、音画起点和时长、已完成 Build 索引、完整文件与解码画面的摘要。整段发现在像素级不同只用于排查重复文件，车型、人物、时段和环境是否准确仍以内容抽查及整片验收为准。

实际完成 **1 条新母版和 100 条变体**，共解码核验 **14,544 帧**。变体原始输入和交付画面均为 **100 个不同摘要**。101 条的完整解码声音都与原母版相同，每条每声道 **288,000 个样本**。母版 1 个 Build，变体 9 个多目标 Build，合计 **303 项原生本地操作**。从输入检查到生成交付回执为 **40.248 秒**，该计时只覆盖本机交付。 [完整回执](delivery-evidence.json)

## 复跑交付

从仓库根目录运行。Python 需支持 hashlib.file_digest，节点环境需能运行当前 Hypit 本地 CLI，机器需要 FFmpeg 和 ffprobe。

    python3 research/fresh100/delivery.py \
      --master .runtime/fresh100/sources/master.mp4 \
      --decoded .runtime/fresh100/decoded \
      --count 100 \
      --output .runtime/fresh100/delivery \
      --work .runtime/fresh100/hypit-work

输出目录和工作目录用此前不存在的路径。工作目录内保留各组 SVML、SVRUN、Plan、Build、运行日志与原生媒体归档。交付目录内分为 master.mp4、variants/ 和 delivery.json。delivery.json 将每条成片地址、原始输入摘要、Hypit Build 编号、导出画面摘要、音频摘要串联。必要时可调整每组目标数和本地并发。此处只核算交付，不包含 ModelArts 的潜变量编码和解码，也不产生新的外部生成模型调用。
