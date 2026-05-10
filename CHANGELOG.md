# Changelog

## [2026-05-08] 项目初始化

### 做了什么
- 创建 `CLAUDE.md`：项目身份、路线图、团队分工、红线规则
- 创建 `README.md`：项目简介与目录结构
- 创建 `.gitignore`：排除缓存、模型权重、数据集、输出等
- 创建 `requirements.txt`：PyTorch, sklearn, xgboost, ultralytics, opencv 等依赖
- 创建 `src/kidguard/` 核心包：
  - `dataset.py`：数据集扫描、统计信息、训练/验证集划分
- 创建 `scripts/` 脚本：
  - `analyze_dataset.py`：数据集分析（已验证可跑通）
  - `inspect_video.py`：单视频检视工具
  - `train_baseline.py`：ML 和 ST-GCN 双基线训练骨架
- 创建 `configs/default.yaml`：集中配置管理
- 文件夹整理：文档移入 `docs/`，建好 `models/`、`notebooks/`、`outputs/` 占位

### 发现的问题
- 数据集类别 4 只有 2 个样本，远少于其他类别（8~11 个），后续需要数据增强或扩充

## [2026-05-08] 定义输出格式 + 打样例

### 做了什么
- 创建 `docs/output-format.md`：检测系统→可视化系统的 JSON 输出接口定义
  - 三级结构：frame_results（逐帧）+ events（事件聚合）+ summary（时间轴概览）
  - COCO-17 骨骼点格式说明、类名映射表
- 生成 `outputs/samples/sample_output.json`：基于 Dataset/3/16.mp4 的模拟输出样例
  - 包含逐帧行为分类 + 两人骨骼点 + 事件聚合 + 统计摘要

### 决策
- 输出格式定了 JSON，三级粒度（逐帧/事件/摘要），可视化端可以按需取用
- 逐帧骨骼点来自杰杰，行为分类来自 ykr，两组件解耦

## [2026-05-10] 对齐振振实际数据格式，双基线训练逻辑就绪

### 做了什么
- **`configs/default.yaml`**：新增 `processed_dir` / `features_file` / `keypoints_file` / `split_dir` 配置，
  对齐振振的 data/processed/ 目录结构
- **`src/kidguard/dataset.py`**：重写数据加载层，支持振振三种格式：
  - `load_features()` — 读 features.csv，分离主键/特征/标签
  - `load_keypoints()` — 读 normalized_keypoints.jsonl，展开为逐关键点 DataFrame
  - `keypoints_to_videos()` — 按 video 聚合为 [T, N, J, 3] 数组
  - `load_splits()` — 读 train.csv / val.csv / test.csv，按 sample_id 划分
  - `KeypointsDataset` — PyTorch Dataset + `collate_keypoints()` 自定义 collate_fn，
    输出 [B, C, T, V, M] 标准 ST-GCN 输入
- **`src/kidguard/models/stgcn.py`**：标准 ST-GCN (AAAI 2018) 实现
  - COCO-17 图拓扑（16 条边 + 自环）
  - GraphConv + STGCNBlock（GCN → TCN → 残差）
  - 4 层 ST-GCN + 全局池化 + 分类头，输入 [B, C, T, V, M] → 输出 [B, num_classes]
- **`scripts/train_baseline.py`**：双基线实际训练逻辑
  - `--mode ml`：加载 features.csv → 标准化 → 随机森林 + XGBoost 对比 → 保存指标/模型
  - `--mode stgcn`：加载 jsonl → DataLoader → ST-GCN 训练 → 早停 → 保存最佳模型
- **`requirements.txt`**：新增 `joblib`（保存 sklearn 模型）

### 关键决策
- ST-GCN 置信度默认为 1.0（JSONL 无明确置信度字段，后续可调）
- 两个 baseline 的 entry 统一为 `scripts/train_baseline.py --mode [ml|stgcn]`
- 优先使用振振的 split 文件，回退 sklearn 随机切分

## [2026-05-10] 振振数据包就位，数据加载层验证通过

### 做了什么
- 振振交付了完整 data/processed/ 数据包（`dataset_handoff_20260510_150132/`）
  - features.csv: 597 窗口 × 40 列（6 元数据 + 34 特征），格式完全对齐
  - normalized_keypoints.jsonl: 57,198 条骨骼点记录，label 为 int，keypoints 含 x/y/x_image/y_image
  - splits: train=28, val=6, test=6，按 sample_id 分层划分
- 数据已移动到 `data/processed/`（项目正式路径）
- 更新 `configs/default.yaml`：class_names 更新为振振正式行为名
- 验证了 features.csv / jsonl / splits 与代码 `load_features()` / `KeypointsDataset` / `load_splits()` 的兼容性

### 待办
- 运行 `python scripts/train_baseline.py --mode ml` 验证 ML 基线 ✅
- 与振振协调 ST-GCN 的窗口长度（目前 30/15，代码设计为 64）✅
- 运行 `python scripts/train_baseline.py --mode stgcn` 验证 ST-GCN 基线 ✅

## [2026-05-10] 双基线训练跑通，获得量化指标

### 做了什么
- **双基线全部跑通**：
  - ML 基线（随机森林 + XGBoost）：基于 features.csv，597 窗口 × 34 维特征
    - 随机森林: acc=0.784, F1(macro)=0.472
    - XGBoost: acc=0.760, F1(macro)=0.460
    - 模型已保存 `outputs/models/ml_baseline_random_forest.pkl`
  - ST-GCN 基线：基于 jsonl 骨骼点，新增窗口模式（30帧/15步，~515 样本）
    - 最佳 F1(macro)=0.391（epoch 4），acc=0.517
    - 模型已保存 `outputs/models/stgcn_baseline_best.pt`
- **`src/kidguard/dataset.py`**：新增 `extract_windows()` 函数，KeypointsDataset 支持 `window_size`/`stride` 参数
- **`scripts/train_baseline.py`**：新增 `--window_size`/`--stride`/`--full_video` 参数，加载/训练阶段加 tqdm 进度条
- **数据格式对齐修复**：统一 sample_id 在 features.csv / jsonl / splits 三处的字符串格式
- **`configs/default.yaml`**：class_names 更新为振振正式行为名，新增 window_size_frames/stride_frames

### 当前瓶颈
- 类别 1（原地折腾型）和 2（死缠烂打型）两基线均识别困难（F1≈0）
- 类别 4（步步紧逼型）样本严重不足（仅 2 个视频）
- 34 维手工特征对细粒度行为区分度有限
