"""
train_baseline.py — 基线模型训练脚本
=====================================
第一阶段使用，跑通最小训练流程。
支持两种基线：
  1. ML: 随机森林 / XGBoost（基于 features.csv）
  2. ST-GCN: 时空图卷积网络（基于 normalized_keypoints.jsonl）

用法：
  # ML 基线
  python scripts/train_baseline.py --mode ml

  # ST-GCN 基线
  python scripts/train_baseline.py --mode stgcn

  # 指定自定义路径（默认从 configs/default.yaml 读取）
  python scripts/train_baseline.py --mode ml --feature_file <path.csv>
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

# 确保 src 在 Python 路径中
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler

from kidguard.dataset import (
    load_features,
    load_keypoints,
    load_splits,
    KeypointsDataset,
    collate_keypoints,
    filter_by_split,
)
from kidguard.models.stgcn import STGCN


# ─────────────────────────────────────────────
# 配置加载
# ─────────────────────────────────────────────

def load_config(config_path: str = None) -> dict:
    """加载 YAML 配置（无 pyyaml 时回退读取默认路径）。"""
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")
    config_path = os.path.abspath(config_path)

    try:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:
        print("[配置] pyyaml 未安装，使用内置默认配置")
        return {}
    except FileNotFoundError:
        print(f"[配置] 未找到 {config_path}，使用内置默认配置")
        return {}


# ─────────────────────────────────────────────
# ML 基线
# ─────────────────────────────────────────────

def train_ml_baseline(feature_file: str = None,
                      split_dir: str = None,
                      output_dir: str = "outputs"):
    """
    传统 ML 基线：随机森林 + XGBoost。
    基于振振的 features.csv（一行 = 一个时间窗口）。
    """
    # ── 路径 ──
    project_root = Path(__file__).resolve().parent.parent
    if feature_file is None:
        feature_file = project_root / "data" / "processed" / "features" / "features.csv"
    if split_dir is None:
        split_dir = project_root / "data" / "processed" / "splits"

    if not os.path.exists(feature_file):
        print(f"[ML Baseline] 错误: 特征文件不存在: {feature_file}")
        print("提示: 请等待振振提供 data/processed/ 数据")
        return

    import xgboost as xgb

    print(f"[ML Baseline] 加载特征文件: {feature_file}")

    # ── 加载数据 ──
    keys, X, y = load_features(str(feature_file))

    # ── 加载划分（回退按比例切分） ──
    splits = load_splits(str(split_dir))
    if not splits["train"]:
        print("[ML Baseline] 无划分文件，按 0.8/0.2 随机切分")
        from sklearn.model_selection import train_test_split
        train_idx, val_idx = train_test_split(
            np.arange(len(keys)), test_size=0.2, random_state=42,
            stratify=y if y.nunique() > 1 else None,
        )
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    else:
        train_mask = keys["sample_id"].isin(splits["train"])
        val_mask = keys["sample_id"].isin(splits["val"])
        X_train, y_train = X.loc[train_mask.values], y.loc[train_mask.values]
        X_val, y_val = X.loc[val_mask.values], y.loc[val_mask.values]

    print(f"  训练样本: {len(X_train)}, 验证样本: {len(X_val)}")
    print(f"  特征维度: {X_train.shape[1]}")

    # ── 标准化 ──
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    # ── 定义模型 ──
    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=12,
            min_samples_leaf=4, class_weight="balanced",
            random_state=42, n_jobs=-1,
        ),
        "xgboost": xgb.XGBClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", use_label_encoder=False,
            random_state=42, n_jobs=-1,
        ),
    }

    # ── 训练与评估 ──
    results = {}
    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"训练 {name} ...")
        t0 = time.time()

        model.fit(X_train_s, y_train)
        elapsed = time.time() - t0

        y_pred = model.predict(X_val_s)
        acc = accuracy_score(y_val, y_pred)
        f1_macro = f1_score(y_val, y_pred, average="macro")

        print(f"  耗时: {elapsed:.1f}s")
        print(f"  准确率: {acc:.4f}")
        print(f"  F1(macro): {f1_macro:.4f}")
        print(f"\n分类报告:\n{classification_report(y_val, y_pred, zero_division=0)}")

        results[name] = {
            "accuracy": float(round(acc, 4)),
            "f1_macro": float(round(f1_macro, 4)),
            "elapsed_s": round(elapsed, 1),
            "confusion_matrix": confusion_matrix(y_val, y_pred).tolist(),
        }

    # ── 保存 ──
    os.makedirs(os.path.join(output_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "metrics"), exist_ok=True)

    summary_path = os.path.join(output_dir, "metrics", "ml_baseline_results.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n结果已保存到 {summary_path}")

    # 保存最佳模型
    best_name = max(results, key=lambda k: results[k]["f1_macro"])
    model_path = os.path.join(output_dir, "models", f"ml_baseline_{best_name}.pkl")
    import joblib
    joblib.dump(models[best_name], model_path)
    print(f"最佳模型 ({best_name}) 已保存到 {model_path}")


# ─────────────────────────────────────────────
# ST-GCN 基线
# ─────────────────────────────────────────────

def train_stgcn_baseline(keypoints_file: str = None,
                         split_dir: str = None,
                         output_dir: str = "outputs",
                         device: str = "cuda",
                         batch_size: int = 4,
                         epochs: int = 100,
                         lr: float = 1e-3,
                         weight_decay: float = 1e-4,
                         early_stop_patience: int = 20,
                         window_size: Optional[int] = None,
                         stride: Optional[int] = None):
    """
    ST-GCN 基线：基于骨骼点序列的时空图卷积网络。

    窗口模式（window_size + stride）下，每个滑窗作为一个独立样本，
    对齐振振 features.csv 的窗口划分，样本量从 ~40 视频增至 ~600 窗口。
    """
    project_root = Path(__file__).resolve().parent.parent
    if keypoints_file is None:
        keypoints_file = project_root / "data" / "processed" / "keypoints_normalized" / "normalized_keypoints.jsonl"
    if split_dir is None:
        split_dir = project_root / "data" / "processed" / "splits"

    # 从 config 读取窗口参数（若未在命令行指定）
    if window_size is None or stride is None:
        cfg = load_config()
        ds_cfg = cfg.get("dataset", {})
        if window_size is None:
            window_size = ds_cfg.get("window_size_frames", None)
        if stride is None:
            stride = ds_cfg.get("stride_frames", None)

    if not os.path.exists(keypoints_file):
        print(f"[ST-GCN Baseline] 错误: 骨骼点文件不存在: {keypoints_file}")
        print("提示: 请等待振振提供 data/processed/ 数据")
        return

    # ── 设备 ──
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"[ST-GCN Baseline] 设备: {device}")

    # ── 加载划分 ──
    splits = load_splits(str(split_dir))
    train_ids = splits.get("train", None)
    val_ids = splits.get("val", None)

    if not train_ids or not val_ids:
        print("[ST-GCN Baseline] 错误: 需要 train.csv 和 val.csv 划分文件")
        print("ST-GCN 需要固定划分来保证数据不泄漏")
        return

    # ── 构建 Dataset ──
    print(f"[ST-GCN Baseline] 加载骨骼点数据: {keypoints_file}")
    kw = dict(window_size=window_size, stride=stride) if window_size else {}
    train_ds = KeypointsDataset(str(keypoints_file), split_ids=train_ids, **kw)
    val_ds = KeypointsDataset(str(keypoints_file), split_ids=val_ids, **kw)

    if len(train_ds) == 0 or len(val_ds) == 0:
        print("[ST-GCN Baseline] 错误: 训练集或验证集为空")
        return

    mode_str = f"窗口模式 ({window_size}帧/{stride}步)" if window_size else "全视频模式"
    print(f"  模式: {mode_str}")
    print(f"  训练样本数: {len(train_ds)}")
    print(f"  验证样本数: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_keypoints, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_keypoints, num_workers=0)

    # ── 模型 ──
    model = STGCN(in_channels=3, num_nodes=17, num_classes=5).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  模型参数量: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6
    )

    # ── 训练循环 ──
    best_f1 = 0.0
    best_epoch = -1
    patience_counter = 0
    history = []

    os.makedirs(os.path.join(output_dir, "models"), exist_ok=True)
    save_path = os.path.join(output_dir, "models", "stgcn_baseline_best.pt")

    print(f"\n{'='*50}")
    print("开始训练 ST-GCN ...")
    print(f"{'='*50}")

    for epoch in range(1, epochs + 1):
        # ── 训练 ──
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch:3d}/{epochs} [训练]", leave=False)
        for batch in pbar:
            kp = batch["keypoints"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            outputs = model(kp)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * kp.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss /= len(train_ds)

        # ── 验证 ──
        model.eval()
        val_loss = 0.0
        all_preds, all_labels = [], []

        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc=f"Epoch {epoch:3d}/{epochs} [验证]", leave=False)
            for batch in pbar_val:
                kp = batch["keypoints"].to(device)
                labels = batch["label"].to(device)
                outputs = model(kp)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * kp.size(0)
                preds = outputs.argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                pbar_val.set_postfix(loss=f"{loss.item():.4f}")

        val_loss /= len(val_ds)
        val_acc = accuracy_score(all_labels, all_preds)
        val_f1 = f1_score(all_labels, all_preds, average="macro")

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_f1": round(val_f1, 4),
        })

        scheduler.step(val_f1)

        # ── 早停 ──
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_f1": val_f1,
                "val_acc": val_acc,
            }, save_path)
        else:
            patience_counter += 1

        # 每 epoch 打印训练进度
        print(f"  Epoch {epoch:3d}/{epochs} | "
              f"train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f} | "
              f"val_acc: {val_acc:.4f} | val_f1: {val_f1:.4f} | "
              f"best_f1: {best_f1:.4f} (epoch {best_epoch})")

        if patience_counter >= early_stop_patience:
            print(f"  早停 @ epoch {epoch}, 最佳 epochs={best_epoch}")
            break

    # ── 最终报告 ──
    print(f"\n{'='*50}")
    print(f"训练完成！最佳验证 F1: {best_f1:.4f} (epoch {best_epoch})")
    print(f"最佳模型已保存到 {save_path}")

    # 加载最佳模型做最终评估
    checkpoint = torch.load(save_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            kp = batch["keypoints"].to(device)
            labels = batch["label"].to(device)
            outputs = model(kp)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print(f"\n最终验证集分类报告:")
    print(classification_report(all_labels, all_preds, zero_division=0))

    # ── 保存指标 ──
    os.makedirs(os.path.join(output_dir, "metrics"), exist_ok=True)
    results = {
        "best_epoch": best_epoch,
        "best_val_f1": float(round(best_f1, 4)),
        "val_acc": float(round(accuracy_score(all_labels, all_preds), 4)),
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist(),
        "history": history,
    }
    metrics_path = os.path.join(output_dir, "metrics", "stgcn_baseline_results.json")
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"指标已保存到 {metrics_path}")


# ─────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="KidGuard 基线模型训练")
    parser.add_argument("--mode", choices=["ml", "stgcn"], required=True,
                        help="基线类型: ml=传统机器学习, stgcn=时空图网络")
    parser.add_argument("--feature_file", default=None,
                        help="ML 模式: features.csv 路径（默认从 config 读取）")
    parser.add_argument("--keypoints_file", default=None,
                        help="ST-GCN 模式: normalized_keypoints.jsonl 路径（默认从 config 读取）")
    parser.add_argument("--split_dir", default=None,
                        help="数据集划分目录（默认从 config 读取）")
    parser.add_argument("--output_dir", default="outputs",
                        help="输出目录（默认 outputs/）")
    parser.add_argument("--device", default="cuda",
                        help="训练设备: cuda 或 cpu")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="ST-GCN batch size（默认 4）")
    parser.add_argument("--epochs", type=int, default=100,
                        help="ST-GCN 训练轮数（默认 100）")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="ST-GCN 学习率（默认 1e-3）")
    parser.add_argument("--window_size", type=int, default=None,
                        help="ST-GCN 滑窗帧数（默认从 config 读取，振振实际=30）")
    parser.add_argument("--stride", type=int, default=None,
                        help="ST-GCN 滑窗步长（默认从 config 读取，振振实际=15）")
    parser.add_argument("--full_video", action="store_true",
                        help="ST-GCN 使用全视频模式（默认窗口模式）")

    args = parser.parse_args()

    if args.mode == "ml":
        train_ml_baseline(
            feature_file=args.feature_file,
            split_dir=args.split_dir,
            output_dir=args.output_dir,
        )
    elif args.mode == "stgcn":
        train_stgcn_baseline(
            keypoints_file=args.keypoints_file,
            split_dir=args.split_dir,
            output_dir=args.output_dir,
            device=args.device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            window_size=None if args.full_video else args.window_size,
            stride=None if args.full_video else args.stride,
        )


if __name__ == "__main__":
    main()
