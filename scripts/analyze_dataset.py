"""
analyze_dataset.py — 数据集分析与可视化
========================================
扫描 Dataset/ 目录，输出数据集统计信息。
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from kidguard.dataset import get_dataset_info


def main():
    df = get_dataset_info()

    print("=" * 60)
    print("数据集分析报告")
    print("=" * 60)

    print(f"\n总视频数: {len(df)}")
    print(f"\n--- 各类别分布 ---")
    for class_name, group in df.groupby("class_name"):
        print(f"  {class_name}: {len(group)} 个视频")

    print(f"\n--- 格式分布 ---")
    for fmt, count in df["format"].value_counts().items():
        print(f"  {fmt}: {count}")

    print(f"\n--- 时长统计 ---")
    print(f"  最短: {df['duration_s'].min():.1f}s")
    print(f"  最长: {df['duration_s'].max():.1f}s")
    print(f"  平均: {df['duration_s'].mean():.1f}s")
    print(f"  中位数: {df['duration_s'].median():.1f}s")

    print(f"\n--- 分辨率分布 ---")
    for res, count in df.groupby(["width", "height"]).size().items():
        print(f"  {res[0]}x{res[1]}: {count}")

    print(f"\n--- 帧率分布 ---")
    for fps, count in df["fps"].value_counts().sort_index().items():
        print(f"  {fps:.1f} fps: {count}")

    # 检查类别4样本不足
    class_counts = df.groupby("class_name").size()
    if class_counts.min() < 5:
        print(f"\n[警告] '{class_counts.idxmin()}' 类别样本过少 ({class_counts.min()}个)，"
              f"建议数据增强或扩充")

    return df


if __name__ == "__main__":
    df = main()
    # 保存统计结果
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "metrics")
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, "dataset_info.csv"), index=False)
    print(f"\n详细统计已保存到 outputs/metrics/dataset_info.csv")
