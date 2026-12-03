# 远景引导逐条抽帧记录

人工抽查范围为 `panorama_bulk_recipes.json` 定义的 100 条引导。按清单顺序，在原 24 fps 时间轴上检查第 8、72、134 帧，共 300 幅。查看车、护栏、原道路与远景关系，以及早晚画面里的地平线、重复横线、邻近物体和光向。可追溯的同秒图按每 10 条一页保存在 `.runtime/replacement-environment-library/panoramas/bulk-keyframes/`，第三秒总图为 [panorama_bulk_preview_grid.jpg](panorama_bulk_preview_grid.jpg)。

| 观察 | 地点取景 | 复核要求 |
| --- | --- | --- |
| 较明显的原车晴天高光与捐入阴云同框 | dalkey_view、immenstadter_horn、reichstag_1、white_cliff_top、smelting_tower_01、farm_field、snow_field、hanger_exterior_cloudy、buikslotermeerplein | 保留作为跨光照样例。展示前优先确认亮度差能否被观众接受。 |
| 地物很近或地物之间潜在视差被静态投影简化 | bloem_train_track_cloudy、cayley_lookout、simons_town_road、zwartkops_straight_afternoon、skidpan、ouchy_pier、hanger_exterior_cloudy、ulmer_muenster、museumplein | 逐段看地物相对位移。沿轨迹运动时能明显读出近处固定地物的镜头，应使用分层视差通过复核后再参加成片选样。 |
| 原护栏顶部色线外存在另一条横线 | circus_maximus_1、simons_town_road、skidpan、lago_disola、snowy_field | 检查是否读成重复护栏。雪地边缘和真实赛道挡墙属于拍摄本身的形状。 |
| 非静止元素容易暴露单张远景投影 | aristea_wreck、tucker_wreck、ouchy_pier | 检查水纹、漩涡和浪花；静景效果的同秒通过不能推断流水运动。 |
| 地点坐标不同但画面内容接近 | 最接近的配对为 pizzo_pernice 和 illovo_beach_balcony，以及 kloofendal_43d_clear 和 lonely_road_afternoon | 用多个时点的可见地物区分。另参看 [配对记录](panorama_bulk_evidence.json) 中的低变化比例。 |

母版在早段护栏左侧保留一小段暖色临近崖边，伴随出画速度很快。在某些高反差环境可见原护栏顶细彩线。两者都需在引导以后的成片再次复核。这里记录画面适配和困难样例，真实 H3 VAE、隔离权重和 Hypit 的成片、技术验收与业务验收由各自回执记录。
