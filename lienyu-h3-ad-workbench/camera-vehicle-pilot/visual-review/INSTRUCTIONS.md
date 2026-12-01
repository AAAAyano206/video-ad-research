# 只看成片判断运动

每个匿名编号对应一条完整六秒原片。overview 是统一时刻的总览，frames-000、036、072、108 四张表按行排列全部 144 帧，左上角是零起算帧号。原分辨率 MP4 可逐帧放大。请独立识别实际发生的运动，所有镜头都保留，报不确定是有效结果。

每条独立写五个枚举字段，加 evidence 一句中文，引用起止帧和所用的地面标线、立柱、车头、车轮或遮挡关系。

| 字段 | 值与含义 |
| --- | --- |
| car | parked 车相对同一块地面停住；forward 车头领先向前开；reverse 车尾领先倒车；other 其他或多种动作；uncertain 无法分清。车在画面中缩小或平移本身不足以推断车辆动作。 |
| camera | fixed 背景固定，视点可判为静止；withdraw 透视和近远景相对运动支持相机向后拉开；other 平移、绕行、摇镜、推进等其他清楚的运镜；uncertain 无法确认。如果只看出缩小，不能辨认平移和光学变焦，记 uncertain。 |
| nose | right 该镜头车头持续指向画面右侧；left 持续指向左侧；front_or_rear 主要正面或尾部无法归入侧向；changes 朝向明显在变；uncertain 看不清。 |
| travel | right／left 车中心总体向画面右／左移动；stationary 在画面中的车中心基本稳定；other 中心移动以竖直方向等其他轨迹为主；uncertain 无法辨认。独立于车辆相对地面的动作。 |
| continuity | continuous 可看出是一条连续镜头；cut 有剪切或视角不连续跳变；uncertain 无法确认。 |

输出 JSON 形如 `{"V01":{"car":"parked","camera":"fixed","nose":"right","travel":"stationary","continuity":"continuous","evidence":"……"}}`。示例用来说明格式。各条须看原片后独立作答。
