"""
dataset.py — 数据集加载与预处理
================================
数据格式（对齐振振的实际输出）：
  - 特征文件: features.csv（一行 = 一个时间窗口）
  - 骨骼点: normalized_keypoints.jsonl（一行 = 一帧一个人）
  - 划分: splits/train.csv, val.csv, test.csv（按 sample_id 过滤）

用法示例：
  # 扫描原始视频
  info = get_dataset_info()

  # ML 基线：加载特征 + 划分
  keys, X, y = load_features("data/processed/features/features.csv")
  splits = load_splits("data/processed/splits")
  X_train = filter_by_split(X, splits["train"])
  y_train = filter_by_split(y.to_frame(), splits["train"])

  # ST-GCN 基线：骨骼点 Dataset
  ds = KeypointsDataset("data/processed/keypoints_normalized/normalized_keypoints.jsonl")
  loader = DataLoader(ds, batch_size=4, collate_fn=collate_keypoints)
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent.parent / "Dataset"


# ─────────────────────────────────────────────
# 原始视频扫描（向后兼容）
# ─────────────────────────────────────────────


def get_dataset_info(dataset_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    扫描数据集目录，返回每个视频的信息表格。

    Returns:
        DataFrame 包含: 文件名、路径、类别标签、类别名、格式、帧数、分辨率
    """
    if dataset_dir is None:
        dataset_dir = DEFAULT_DATASET_DIR

    label_map = {"正常": 0, "1": 1, "2": 2, "3": 3, "4": 4}
    records = []

    for class_dir in sorted(os.listdir(dataset_dir)):
        class_path = dataset_dir / class_dir
        if not class_path.is_dir():
            continue
        label = label_map.get(class_dir, -1)
        for f in sorted(os.listdir(class_path)):
            ext = os.path.splitext(f)[1].lower()
            if ext not in (".mp4", ".avi", ".mov"):
                continue
            filepath = class_path / f
            cap = cv2.VideoCapture(str(filepath))
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            records.append({
                "filename": f,
                "path": str(filepath),
                "label": label,
                "class_name": class_dir,
                "format": ext,
                "fps": fps,
                "frames": total_frames,
                "width": width,
                "height": height,
                "duration_s": round(total_frames / fps, 2) if fps > 0 else 0,
            })

    return pd.DataFrame(records)


def train_val_split(dataset_info: pd.DataFrame,
                    val_ratio: float = 0.2,
                    stratify: bool = True,
                    seed: int = 42) -> Tuple[List[str], List[str]]:
    """
    将原始视频划分为训练集和验证集（仅用于无 split 文件时的回退）。

    Returns:
        (train_paths, val_paths): 视频文件路径列表
    """
    from sklearn.model_selection import train_test_split

    paths = dataset_info["path"].tolist()
    if stratify:
        labels = dataset_info["label"].tolist()
        train_paths, val_paths = train_test_split(
            paths, test_size=val_ratio, random_state=seed, stratify=labels
        )
    else:
        train_paths, val_paths = train_test_split(
            paths, test_size=val_ratio, random_state=seed
        )
    return train_paths, val_paths


# ─────────────────────────────────────────────
# 特征文件加载 (features.csv)
# ─────────────────────────────────────────────


def load_features(path: str,
                  key_cols: Optional[List[str]] = None,
                  label_col: str = "label"
                  ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    加载特征文件，分离主键、特征矩阵和标签。

    Args:
        path: features.csv 路径
        key_cols: 主键列名（默认 sample_id, video_id, window_id 等）
        label_col: 标签列名

    Returns:
        (keys, features, labels):
            keys — 主键 DataFrame
            features — 特征矩阵 DataFrame
            labels — 标签 Series
    """
    if key_cols is None:
        key_cols = ["sample_id", "video_id", "window_id",
                     "window_start_frame", "window_end_frame"]

    df = pd.read_csv(path)
    # 统一 sample_id 为字符串（CSV 自动解析 int，需对齐 JSONL 的字符串格式）
    if "sample_id" in df.columns:
        df["sample_id"] = df["sample_id"].astype(str)

    drop_cols = set(key_cols) | {label_col}

    keys = df[key_cols].copy()
    labels = df[label_col].copy()
    feature_cols = [c for c in df.columns if c not in drop_cols]
    features = df[feature_cols].copy()

    return keys, features, labels


# ─────────────────────────────────────────────
# 骨骼点加载 (normalized_keypoints.jsonl)
# ─────────────────────────────────────────────


def load_keypoints(path: str) -> pd.DataFrame:
    """
    加载骨骼点 JSONL 文件为 DataFrame（每个关键点占一行）。

    JSONL 一行 = 一帧中的一个人，含 keypoints[] 有 17 个关键点。
    返回的 DataFrame 把 keypoints 展开，每行 = 一个人 × 一个关键点 × 一帧。

    列: sample_id, video_id, frame_id, person_id, joint_id, label,
        x, y, x_image, y_image
    """
    from tqdm import tqdm

    records = []
    # 先计行数，用于进度条
    with open(path, "r", encoding="utf-8") as f:
        total = sum(1 for _ in f)

    with open(path, "r", encoding="utf-8") as f:
        for line in tqdm(f, total=total, desc="加载骨骼点", unit="行"):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            base = {
                "sample_id": obj["sample_id"],
                "video_id": obj["video_id"],
                "frame_id": obj["frame_id"],
                "person_id": obj["person_id"],
                "label": obj["label"],
            }
            for j, kp in enumerate(obj["keypoints"]):
                records.append({
                    **base,
                    "joint_id": j,
                    "x": kp["x"],
                    "y": kp["y"],
                    "x_image": kp.get("x_image", 0.0),
                    "y_image": kp.get("y_image", 0.0),
                })
    df = pd.DataFrame(records)
    # 统一 sample_id 为字符串并去除前导零（对齐 load_features/load_splits 的格式）
    df["sample_id"] = df["sample_id"].astype(str).str.lstrip("0")
    return df


def keypoints_to_videos(kp_df: pd.DataFrame,
                        num_joints: int = 17,
                        use_image_coord: bool = True) -> List[dict]:
    """
    将展开的骨骼点 DataFrame 聚合成按 video 分组的 [T, N, J, 3] 数组。

    Args:
        kp_df: load_keypoints() 返回的展开 DataFrame
        num_joints: COCO-17 = 17
        use_image_coord: True → (x_image, y_image),
                         False → (x, y) 人体尺度归一化坐标

    Returns:
        每个元素为 dict:
          { "video_id": str, "sample_id": str, "label": int,
            "keypoints": np.ndarray [T, N, J, 3] }
    """
    coord_x = "x_image" if use_image_coord else "x"
    coord_y = "y_image" if use_image_coord else "y"

    videos = []
    for video_id, grp in kp_df.groupby("video_id", sort=False):
        frames = sorted(grp["frame_id"].unique())
        persons = sorted(grp["person_id"].unique())
        T = len(frames)
        N = len(persons)

        frame_idx = {f: i for i, f in enumerate(frames)}
        person_idx = {p: i for i, p in enumerate(persons)}

        arr = np.zeros((T, N, num_joints, 3), dtype=np.float32)

        for _, row in grp.iterrows():
            t = frame_idx[row["frame_id"]]
            n = person_idx[row["person_id"]]
            j = int(row["joint_id"])
            arr[t, n, j, 0] = row[coord_x]
            arr[t, n, j, 1] = row[coord_y]
            arr[t, n, j, 2] = 1.0  # confidence 默认 1.0

        videos.append({
            "video_id": video_id,
            "sample_id": grp["sample_id"].iloc[0],
            "label": int(grp["label"].iloc[0]),
            "keypoints": arr,
        })

    return videos


def extract_windows(kp_df: pd.DataFrame,
                    window_size: int = 30,
                    stride: int = 15,
                    num_joints: int = 17,
                    use_image_coord: bool = True) -> List[dict]:
    """
    从骨骼点 DataFrame 中按滑窗提取 [W, N, J, 3] 片段。
    对齐振振 features.csv 的窗口划分方式。

    Args:
        kp_df: load_keypoints() 返回的展开 DataFrame
        window_size: 窗口帧数（默认 30，对齐振振）
        stride: 滑动步长（默认 15）
        num_joints: COCO-17 = 17
        use_image_coord: True → (x_image, y_image),
                         False → (x, y) 人体尺度归一化坐标

    Returns:
        每个元素为 dict:
          { "video_id": str, "sample_id": str, "window_id": int,
            "label": int, "keypoints": np.ndarray [W, N, J, 3] }
    """
    coord_x = "x_image" if use_image_coord else "x"
    coord_y = "y_image" if use_image_coord else "y"

    windows = []
    for video_id, grp in kp_df.groupby("video_id", sort=False):
        frames = sorted(grp["frame_id"].unique())
        if len(frames) < window_size:
            continue

        sample_id = grp["sample_id"].iloc[0]
        label = int(grp["label"].iloc[0])

        for w_idx, start_idx in enumerate(range(0, len(frames) - window_size + 1, stride)):
            win_frame_ids = frames[start_idx:start_idx + window_size]

            # 只取当前窗口内的人（排除窗口外的人）
            frame_set = set(win_frame_ids)
            win_df = grp[grp["frame_id"].isin(frame_set)]
            persons = sorted(win_df["person_id"].unique())

            frame_idx = {f: i for i, f in enumerate(win_frame_ids)}
            person_idx = {p: i for i, p in enumerate(persons)}

            arr = np.zeros((window_size, len(persons), num_joints, 3), dtype=np.float32)
            for _, row in win_df.iterrows():
                t = frame_idx[row["frame_id"]]
                n = person_idx[row["person_id"]]
                j = int(row["joint_id"])
                arr[t, n, j, 0] = row[coord_x]
                arr[t, n, j, 1] = row[coord_y]
                arr[t, n, j, 2] = 1.0  # confidence 默认 1.0

            windows.append({
                "video_id": video_id,
                "sample_id": sample_id,
                "window_id": w_idx,
                "label": label,
                "keypoints": arr,
            })

    return windows


# ─────────────────────────────────────────────
# 数据集划分加载
# ─────────────────────────────────────────────


def load_splits(split_dir: str) -> Dict[str, List[str]]:
    """
    加载数据集划分文件。

    Args:
        split_dir: 包含 train.csv / val.csv / test.csv 的目录

    Returns:
        {"train": [sample_id, ...], "val": [...], "test": [...]}
    """
    split_dir = Path(split_dir)
    splits = {}
    for name in ["train", "val", "test"]:
        path = split_dir / f"{name}.csv"
        if path.exists():
            df = pd.read_csv(path)
            ids = df["sample_id"].astype(str).unique().tolist()
            splits[name] = ids
        else:
            print(f"[dataset] 划分文件不存在（将回退按比例切分）: {path}")
            splits[name] = []
    return splits


def filter_by_split(df: pd.DataFrame,
                    split_ids: List[str],
                    id_col: str = "sample_id") -> pd.DataFrame:
    """按 sample_id 过滤 DataFrame 至指定划分集。"""
    return df[df[id_col].isin(split_ids)].copy()


# ─────────────────────────────────────────────
# PyTorch Dataset（ST-GCN 用）
# ─────────────────────────────────────────────


class KeypointsDataset(Dataset):
    """
    从 JSONL 构建的骨骼点序列数据集。

    两种模式：
      1. 视频模式（默认）— 每个样本 = 一个完整视频 [T, N, J, 3]
      2. 窗口模式（window_size + stride）— 每个样本 = 一个滑窗 [W, N, J, 3]
         对齐振振 features.csv 的窗口划分，使 ST-GCN 与 ML 基线数据量一致。
    """

    def __init__(self, jsonl_path: str,
                 split_ids: Optional[List[str]] = None,
                 num_joints: int = 17,
                 use_image_coord: bool = True,
                 window_size: Optional[int] = None,
                 stride: Optional[int] = None):
        """
        Args:
            jsonl_path: normalized_keypoints.jsonl 路径
            split_ids: 若提供，只保留这些 sample_id 的样本
            num_joints: COCO-17 = 17
            use_image_coord: True → 图像归一化坐标, False → 人体尺度归一化
            window_size: 滑窗帧数（设置后启用窗口模式）
            stride: 滑动步长（window_size 非 None 时必须设置）
        """
        kp_df = load_keypoints(jsonl_path)
        if split_ids is not None:
            kp_df = kp_df[kp_df["sample_id"].isin(split_ids)]

        if window_size is not None:
            assert stride is not None, "[KeypointsDataset] 设置 window_size 时必须同时设置 stride"
            self.samples = extract_windows(
                kp_df, window_size=window_size, stride=stride,
                num_joints=num_joints, use_image_coord=use_image_coord,
            )
            self.window_mode = True
        else:
            self.samples = keypoints_to_videos(
                kp_df, num_joints=num_joints, use_image_coord=use_image_coord,
            )
            self.window_mode = False

        if len(self.samples) == 0:
            print("[KeypointsDataset] 警告: 数据集为空，请检查 JSONL 路径和 split 过滤条件")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        item = {
            "video_id": s["video_id"],
            "sample_id": s["sample_id"],
            "label": s["label"],
            "keypoints": torch.from_numpy(s["keypoints"]),  # [T, N, J, 3] 或 [W, N, J, 3]
        }
        if self.window_mode:
            item["window_id"] = s["window_id"]
        return item


def collate_keypoints(batch: List[dict]) -> dict:
    """
    自定义 collate_fn：处理变长视频序列。

    填充 batch 内所有视频至相同 T 和 N，
    输出 [B, C, T, V, M] — 标准 ST-GCN 输入格式。
    """
    kps = [item["keypoints"] for item in batch]  # each [T, N, J, 3]

    T_max = max(k.shape[0] for k in kps)
    N_max = max(k.shape[1] for k in kps)
    J = kps[0].shape[2]
    C = kps[0].shape[3]
    B = len(batch)

    # ST-GCN 标准输入: [B, C, T, V, M]
    padded = torch.zeros(B, C, T_max, J, N_max, dtype=torch.float32)

    labels = []
    video_ids = []
    sample_ids = []

    for i, k in enumerate(kps):
        T, N, _, _ = k.shape
        # [T, N, J, C] -> [C, T, J, N]
        padded[i, :, :T, :, :N] = k.permute(3, 0, 2, 1)
        labels.append(batch[i]["label"])
        video_ids.append(batch[i]["video_id"])
        sample_ids.append(batch[i]["sample_id"])

    return {
        "keypoints": padded,                                     # [B, C, T, V, M]
        "label": torch.tensor(labels, dtype=torch.long),         # [B]
        "video_id": video_ids,
        "sample_id": sample_ids,
    }
