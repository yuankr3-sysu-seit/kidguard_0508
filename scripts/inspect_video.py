"""
inspect_video.py — 视频快速检视工具
====================================
查看单个视频的基本信息、逐帧预览、截取关键帧。
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))


def inspect_video(video_path: str, sample_interval: int = 30):
    """
    检视视频文件，输出帧级信息和采样帧。

    Args:
        video_path: 视频文件路径
        sample_interval: 每隔多少帧采样一帧
    """
    if not os.path.exists(video_path):
        print(f"文件不存在: {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"文件名: {os.path.basename(video_path)}")
    print(f"分辨率: {width}x{height}")
    print(f"帧率: {fps:.2f} fps")
    print(f"总帧数: {total_frames}")
    print(f"时长: {total_frames / fps:.2f} 秒")

    frame_idx = 0
    sampled = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_interval == 0:
            sampled.append((frame_idx, frame))
        frame_idx += 1

    cap.release()
    print(f"采样帧数: {len(sampled)}")

    # 显示采样帧
    for idx, (fid, frame) in enumerate(sampled):
        cv2.imshow(f"Frame {fid}", frame)
        print(f"  帧 {fid}: shape={frame.shape}, mean_brightness={frame.mean():.1f}")
        # 按 ESC 退出预览
        key = cv2.waitKey(500)
        if key == 27:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="视频快速检视")
    parser.add_argument("video_path", help="视频文件路径")
    parser.add_argument("--interval", type=int, default=30,
                        help="采样间隔（帧数）")
    args = parser.parse_args()
    inspect_video(args.video_path, args.interval)
