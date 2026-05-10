# 当前 shuju 数据处理结果

本文件记录 `shuju/pose_outputs/` 骨骼点数据转换、清洗、特征工程后的实际统计结果。

## 数据来源

- 来源目录：`shuju/pose_outputs/`
- 转换后原始文件：`data/raw/shuju_keypoints.jsonl`
- 样本映射表：`data/processed/reports/shuju_sample_map.csv`
- 转换报告：`data/processed/reports/shuju_conversion_report.json`

## 样本量

| 指标 | 数值 |
| --- | ---: |
| 视频/样本数 | 40 |
| 转换前 person-frame 记录数 | 57,248 |
| 清洗剔除记录数 | 50 |
| 清洗后有效 person-frame 记录数 | 57,198 |
| 有效帧数 | 9,366 |
| 窗口级特征行数 | 597 |

## 样本级标签分布

| label | 含义 | 样本数 |
| --- | --- | ---: |
| 0 | 正常 | 10 |
| 1 | 原地折腾型 | 8 |
| 2 | 死缠烂打型 | 9 |
| 3 | 态势突变型 | 11 |
| 4 | 步步紧逼与反复拉扯型 | 2 |

## 窗口级标签分布

| label | 窗口数 |
| --- | ---: |
| 0 | 172 |
| 1 | 77 |
| 2 | 86 |
| 3 | 244 |
| 4 | 18 |

## 数据集拆分

| split | 样本数 |
| --- | ---: |
| train | 28 |
| val | 6 |
| test | 6 |

拆分按 `sample_id` 进行，确保同一视频/片段不会同时出现在训练集和测试集中。

## 当前接口状态

- `features.csv`：共 597 行、40 列；前 6 列为必需字段，其余 34 列为数值特征。
- `normalized_keypoints.jsonl`：共 57,198 行；每行 `keypoints` 长度固定为 17，COCO-17 顺序。
- `splits/train.csv`、`splits/val.csv`、`splits/test.csv`：均只有一列 `sample_id`。

## 注意事项

- 类别 4 只有 2 个样本，样本量明显不足；建议后续优先补充。
- 原 YOLO 输出没有稳定 `track_id`，转换脚本使用检测框中心最近邻做了简易人物轨迹 ID，已写入 `person_id`。
- 原始路径来自提取脚本输出，已通过 `shuju_sample_map.csv` 映射到新的 `sample_id`。
