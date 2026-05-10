# KidGuard 0508 — 幼儿园冲突风险管理系统

基于计算机视觉的幼儿园冲突风险管理系统 | 中山大学大创项目

## 项目结构

```
kidguard_0508/
├── Dataset/                 # 原始视频数据集
│   ├── 正常/               # 正常行为（10 个视频）
│   ├── 1/ ~ 4/             # 四类冲突行为（共 30 个视频）
├── data/processed/          # 振振处理的特征和骨骼点数据
│   ├── features/            # features.csv（窗口级特征，597 窗口 × 34 维）
│   ├── keypoints_normalized/ # normalized_keypoints.jsonl（57198 行，COCO-17）
│   └── splits/              # train/val/test 划分
├── src/kidguard/            # 核心源码
│   ├── dataset.py           # 数据集加载、滑动窗口、PyTorch Dataset
│   └── models/stgcn.py      # ST-GCN 模型定义
├── scripts/                 # 运行脚本
│   ├── train_baseline.py    # 双基线训练（ML + ST-GCN）
│   ├── analyze_dataset.py   # 数据集分析
│   └── inspect_video.py     # 单视频检视
├── configs/default.yaml     # 集中配置
├── outputs/                 # 训练结果
│   ├── metrics/             # 指标 JSON
│   ├── models/              # 模型权重
│   └── samples/             # 输出格式样例
├── docs/                    # 项目文档
├── requirements.txt
└── CLAUDE.md
```

## 当前进展

第一阶段（跑通和确认）已完成。振振的数据已到位，双基线训练已跑通，输出格式已定义。

| 基线 | 模型 | Acc | F1(macro) |
|------|------|-----|-----------|
| ML | 随机森林 | 0.784 | 0.472 |
| ML | XGBoost | 0.760 | 0.460 |
| 深度学习 | ST-GCN | 0.517 | 0.391 |

**当前瓶颈**：类别 1（原地折腾型）和类别 2（死缠烂打型）识别效果差，类别 4 样本严重不足。

## 三阶段路线

| 阶段 | 目标 | 状态 |
|------|------|------|
| 1. 跑通和确认 | 读数据、最小训练/推理、确认维度格式标签 | ✅ 已完成 |
| 2. 训练和推理 | 基线模型 → 深挖优化 → 高遮挡联调 | 进行中 |
| 3. 封装和输出 | 推理函数封装、输出格式约定、整理交付 | 待开始 |

## 输出格式

检测系统输出三级 JSON 结构：逐帧行为分类 + 骨骼点、冲突事件聚合、统计摘要。详见 `docs/output-format.md`，样例见 `outputs/samples/sample_output.json`。

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# ML 基线（随机森林 + XGBoost）
python scripts/train_baseline.py --mode ml

# ST-GCN 基线
python scripts/train_baseline.py --mode stgcn --epochs 50

# ST-GCN 全视频模式（不切窗口）
python scripts/train_baseline.py --mode stgcn --full_video --epochs 50
```
