# 给下一个算法同学的数据格式

本项目已按 PDF《给振振的数据格式说明》输出到 `data/processed/`，标签为整型：`正常=0，类别1=1，类别2=2，类别3=3，类别4=4`。

## 标签映射

| label | 行为含义 | 对应定义 |
| --- | --- | --- |
| `0` | 正常 | 无明显异常 |
| `1` | 原地折腾型 | 急性高频爆发，小范围内高频、大幅度动作 |
| `2` | 死缠烂打型 | 持续僵持压制、过分接触、长时间分不开 |
| `3` | 态势突变型 | 异常扎堆或炸锅式散开 |
| `4` | 步步紧逼与反复拉扯型 | 不对等轨迹交互、追逼、忽远忽近 |

## 交接文件清单

| 路径 | 用途 |
| --- | --- |
| `data/processed/features/features.csv` | 窗口级特征，一行一个时间窗口 |
| `data/processed/keypoints_normalized/normalized_keypoints.jsonl` | 骨骼点序列，一行一帧一个人 |
| `data/processed/splits/train.csv` | 训练集 `sample_id` |
| `data/processed/splits/val.csv` | 验证集 `sample_id` |
| `data/processed/splits/test.csv` | 测试集 `sample_id` |
| `data/processed/features/feature_dictionary.json` | 特征字典和标签映射 |
| `data/processed/reports/cleaning_report.json` | 清洗报告：原始量、剔除量、有效量 |
| `data/processed/reports/shuju_sample_map.csv` | `sample_id` 与原始视频文件的映射 |
| `docs/processed_dataset_summary.md` | 当前 `shuju` 数据的处理统计 |

## 1. `features/features.csv`

粒度：一行 = 一个时间窗口。

必含列已固定为：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `sample_id` | string | 样本唯一标识，与 jsonl 和 splits 对齐 |
| `video_id` | string | 原始视频 ID 或文件名 |
| `window_id` | int | 窗口编号，0、1、2... |
| `window_start_frame` | int | 窗口起始帧号 |
| `window_end_frame` | int | 窗口结束帧号 |
| `label` | int | 类别标签：0/1/2/3/4 |

其他列均为数值型特征。当前默认滑窗长度为 `30` 帧，步长为 `15` 帧；可在 `configs/default.json` 的 `features.window_size_frames` 和 `features.stride_frames` 修改。

### 当前特征列

- 基础/质量：`frame_count`、`record_count`、`visible_ratio_mean`
- 空间特征：`n_persons_mean`、`n_persons_max`、`bbox_area_mean`、`bbox_area_std`、`group_density_mean`、`group_spread_mean`、`group_spread_std`
- 时间特征：`speed_mean`、`speed_max`、`speed_std`、`acceleration_mean`、`direction_change_mean`、`path_length_mean`、`displacement_mean`、`movement_energy_mean`
- 交互特征：`pair_distance_mean`、`pair_distance_min`、`pair_distance_std`、`nearest_distance_mean`、`bbox_iou_mean`、`bbox_iou_max`、`contact_ratio`、`approach_speed_mean`、`approach_speed_max`、`separation_speed_mean`
- 行为提示特征：`in_place_burst_score`、`pursuit_score`、`pull_push_score`、`group_convergence_score`、`group_dispersion_score`、`sudden_group_change_score`

## 2. `keypoints_normalized/normalized_keypoints.jsonl`

粒度：一行 = 一帧中的一个人。每行是一个 JSON 对象。

示例：

```json
{
  "sample_id": "003",
  "video_id": "16.mp4",
  "frame_id": 0,
  "person_id": 0,
  "label": 0,
  "keypoints": [
    {"name": "nose", "x": 0.45, "y": 0.33, "x_image": 320.0, "y_image": 240.0, "confidence": 0.95, "visible": true}
  ]
}
```

要求和当前输出：

- `keypoints` 数组长度固定为 `17`。
- 顺序固定为 COCO-17：`nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle`。
- `x` / `y` 是人体框尺度归一化坐标，已裁剪到 `[0,1]`。
- `x_image` / `y_image` 是图像像素坐标，即原始绝对坐标。
- 缺失或遮挡关键点填 `x=0, y=0, x_image=0, y_image=0, confidence=0, visible=false`。
- 为了方便回溯，输出中还保留 `bbox_original`、`bbox_image`、`center_image`、`label_code` 等附加字段；算法同学可忽略。

## 3. `splits/*.csv`

`train.csv`、`val.csv`、`test.csv` 都只有一列：

```csv
sample_id
001
002
003
```

所有 `sample_id` 都与 `features.csv`、`normalized_keypoints.jsonl` 对齐。

## 可直接回复给算法同学

滑窗长度和步长：当前默认 `30` 帧窗口、`15` 帧步长，可按你训练代码需要改成 `64/32` 或其他值。

特征列：当前包括人数/检测框面积/群体密度/群体离散度/两两距离/最近邻距离/IoU/接触比例/速度/加速度/方向变化/轨迹长度/位移/运动能量/追逐分数/拉扯分数/扎堆分数/散开分数/突变分数。完整列名见上文或 `feature_dictionary.json`。
