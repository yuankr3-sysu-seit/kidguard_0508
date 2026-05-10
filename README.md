# KidGuard 0508 — 幼儿园冲突风险管理系统

基于计算机视觉的幼儿园冲突风险管理系统 | 中山大学大创项目

## 项目结构

```
kidguard_0508/
├── Dataset/                 # 视频数据集
│   ├── 正常/               # 正常行为
│   ├── 1/ ~ 4/             # 四类冲突行为
├── src/kidguard/           # 核心源码
│   ├── dataset.py          # 数据集加载、划分
├── scripts/                # 运行脚本
│   └── analyze_dataset.py  # 数据集分析
├── configs/                # 配置文件
├── models/                 # 模型权重（本地生成）
├── outputs/                # 输出结果
├── notebooks/              # Jupyter 实验
├── docs/                   # 项目文档
├── requirements.txt
└── CLAUDE.md
```

## 三阶段路线

| 阶段 | 目标 | 状态 |
|------|------|------|
| 1. 跑通和确认 | 读数据、最小训练/推理、确认维度格式标签 | 进行中 |
| 2. 训练和推理 | 基线模型 → 深挖优化 → 高遮挡联调 | 待开始 |
| 3. 封装和输出 | 推理函数封装、输出格式约定、整理交付 | 待开始 |

## 环境

```bash
pip install -r requirements.txt
```

## 快速开始

```bash
# 分析数据集
python scripts/analyze_dataset.py
```
