# 行为标签定义

本文件把 `定义.docx` 中的口语化行为描述整理成数据集标签。下游训练接口当前只接收 `0` 到 `4`，因此异常样本需要尽量细分到四种具体类型。

| label | 内部标签代码 | 中文名 | 判定线索 | 可对应特征 |
| --- | --- | --- | --- | --- |
| `0` | `normal` | 正常 | 无明显追逐、挤压、扎堆、爆发式动作 | 作为负样本 |
| `1` | `in_place_burst` | 原地折腾型（急性高频爆发） | 几个孩子没有满教室乱跑，而是在很小范围里动作幅度大、频率快 | `movement_energy_mean` 高、`displacement_mean` 低、`in_place_burst_score` 高 |
| `2` | `prolonged_contact` | 死缠烂打型（持续僵持压制） | 两人黏在一起、抱摔在地上、顶在墙角、长时间分不开 | `contact_ratio` 高、`bbox_iou_max` 高、`pair_distance_min` 低 |
| `3` | `group_state_change` | 态势突变型（异常扎堆/炸锅散开） | 分散的人突然扎堆，或聚在一起的人突然向外围散开 | `group_convergence_score`、`group_dispersion_score`、`sudden_group_change_score` 高 |
| `4` | `asymmetric_chase_pull` | 步步紧逼与反复拉扯型（不对等轨迹交互） | 一方持续后退、另一方逼近，或两人忽远忽近、频繁靠近又分开 | `pursuit_score`、`approach_speed_mean`、`pull_push_score` 高 |

## 标注建议

- 先标 `normal` / `abnormal`，再把异常细分到四种具体类型。
- 同一片段出现多种行为时，优先标最主要、持续时间最长或风险最高的行为；必要时在原始记录里增加 `secondary_labels`。
- 对高遮挡片段保留 `occlusion_level` 或 `quality_note`，不要只靠删除解决；这类数据对算法鲁棒性有价值。
- 如果只能确定异常但暂时分不清 1-4，建议先人工复核；下游同学当前训练接口只接收 `0` 到 `4`。
