# 输出格式定义 —— 检测系统 → 可视化系统

## 概述

模型/规则引擎处理完一段视频后，输出一个 JSON 文件，包含三个层级的信息：

| 层级 | 内容 | 用途 |
|------|------|------|
| `frame_results` | 逐帧行为分类 + 人物骨骼/框 | 逐帧动画、关键点绘制 |
| `events` | 冲突事件的时间段聚合 | 事件列表、高亮标记 |
| `summary` | 整个视频的行为时间轴概览 | 顶部进度条、统计卡片 |

## JSON Schema

```json
{
  "version": "1.0",
  "video_info": {
    "filename": "xxx.mp4",
    "fps": 30,
    "total_frames": 300,
    "duration_s": 10.0,
    "resolution": [1920, 1080]
  },

  "frame_results": [
    {
      "frame": 0,
      "time_s": 0.0,
      "behavior": {
        "class_id": 0,
        "class_name": "正常",
        "confidence": 0.95
      },
      "persons": [
        {
          "track_id": 1,
          "bbox": [x1, y1, x2, y2],
          "keypoints": {
            "nose":       [x, y, conf],
            "left_shoulder": [x, y, conf],
            ...
          }
        }
      ]
    }
  ],

  "events": [
    {
      "event_id": 1,
      "class_id": 2,
      "class_name": "上肢交互",
      "start_frame": 120,
      "end_frame": 180,
      "start_time_s": 4.0,
      "end_time_s": 6.0,
      "peak_confidence": 0.87,
      "involved_tracks": [1, 2],
      "description": "幼儿1与幼儿2发生上肢推搡"
    }
  ],

  "summary": {
    "total_events": 1,
    "behavior_timeline": [
      {"start_frame": 0,   "end_frame": 119, "class_id": 0, "class_name": "正常"},
      {"start_frame": 120, "end_frame": 180, "class_id": 2, "class_name": "上肢交互"},
      {"start_frame": 181, "end_frame": 299, "class_id": 0, "class_name": "正常"}
    ],
    "class_statistics": {
      "正常": {"frames": 239, "percentage": 79.7},
      "上肢交互": {"frames": 61, "percentage": 20.3}
    }
  }
}
```

## 字段说明

### persons[].keypoints
采用 COCO-17 标准（17个关键点），每点为 `[x, y, confidence]`：
- x, y 为归一化坐标（0~1，相对画面宽高）
- confidence 为模型对该点的置信度（0~1）

### behavior.class_id 映射
| id | 名称 | 说明 |
|----|------|------|
| 0 | 正常 | 无冲突行为 |
| 1 | 类别1 | 待振振最终定义 |
| 2 | 类别2 | 上肢交互（较难） |
| 3 | 类别3 | 待定义 |
| 4 | 类别4 | 靠近-分开-靠近（较难） |

### 关键设计决策

1. **逐帧输出**：可视化端可以按帧前进/后退，精确绘制每一帧的骨骼和分类
2. **事件聚合**：相邻帧相同类别合并为事件，方便展示"发生了什么事"
3. **时间轴**：summary 层可直接渲染为彩色进度条，一目了然
4. **两大组件分离**：
   - 杰杰/yolo 负责提取 `persons[].keypoints`（骨骼点）
   - ykr 负责填充 `frame_results[].behavior` 和 `events`（行为分类）
5. 如果可视化团队不需要逐帧骨骼点，`persons` 字段可以省略，只保留 `frame_results[].behavior`
