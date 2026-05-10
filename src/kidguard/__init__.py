"""
KidGuard 0508 — 基于计算机视觉的幼儿园冲突风险管理系统
中山大学大创项目 | 电子与信息工程学院

主要模块:
  - dataset: 数据加载、特征/骨骼点/划分读取
  - models.stgcn: ST-GCN 模型定义
"""

from .dataset import (
    get_dataset_info,
    train_val_split,
    load_features,
    load_keypoints,
    keypoints_to_videos,
    extract_windows,
    load_splits,
    filter_by_split,
    KeypointsDataset,
    collate_keypoints,
)

__all__ = [
    "get_dataset_info",
    "train_val_split",
    "load_features",
    "load_keypoints",
    "keypoints_to_videos",
    "extract_windows",
    "load_splits",
    "filter_by_split",
    "KeypointsDataset",
    "collate_keypoints",
]
