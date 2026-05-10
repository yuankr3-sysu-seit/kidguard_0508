# 回复算法同学

可以按你给的 PDF 接口来，我这边输出路径固定放在 `data/processed/`：

- `features/features.csv`
- `keypoints_normalized/normalized_keypoints.jsonl`
- `splits/train.csv`
- `splits/val.csv`
- `splits/test.csv`

标签已统一成整型：`正常=0，类别1=1，类别2=2，类别3=3，类别4=4`。

当前 `shuju` 数据已经跑完一版：

- 样本数：40 个视频/片段
- 清洗后有效骨骼点记录：57,198 行
- `features.csv`：597 个窗口
- 拆分：train=28，val=6，test=6
- 类别 4：目前只有 2 个样本，后续需要优先补

## ① 滑窗长度和步长

当前默认：

- 滑窗长度：`30` 帧
- 滑窗步长：`15` 帧

配置位置：`configs/default.json`

```json
{
  "features": {
    "window_size_frames": 30,
    "stride_frames": 15
  }
}
```

如果你那边 ST-GCN 想固定成 `64` 帧窗口、`32` 帧步长，我可以直接改配置后重新生成。

## ② features.csv 的特征列

必含列：

```text
sample_id, video_id, window_id, window_start_frame, window_end_frame, label
```

其他特征列当前包括：

```text
frame_count
record_count
n_persons_mean
n_persons_max
visible_ratio_mean
bbox_area_mean
bbox_area_std
pair_distance_mean
pair_distance_min
pair_distance_std
nearest_distance_mean
group_density_mean
group_spread_mean
group_spread_std
bbox_iou_mean
bbox_iou_max
contact_ratio
speed_mean
speed_max
speed_std
acceleration_mean
direction_change_mean
path_length_mean
displacement_mean
movement_energy_mean
in_place_burst_score
approach_speed_mean
approach_speed_max
separation_speed_mean
pursuit_score
pull_push_score
group_convergence_score
group_dispersion_score
sudden_group_change_score
```

这些列全部是数值型，方便你直接训练传统机器学习模型。

## ③ 类别 4 样本不足

类别 4 对应“步步紧逼与反复拉扯型”。当前确实只有 2 个样本，偏少；我这边后续会优先补充这类数据。短期可以先做异常/正常二分类，或训练五分类时把类别 4 结果作为低置信度参考。
