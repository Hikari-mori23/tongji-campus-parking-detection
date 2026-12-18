# 同济大学校园自行车与电动车违停智能识别系统

> **Intelligent Campus Bicycle & E-Bike Illegal Parking Detection via Ground-Contact Segmentation and Temporal Consensus**

面向高校固定监控视角的非机动车（自行车 / 电动二轮车）违停自动检测系统。系统联合 **YOLO26m** 目标检测与 **YOLO26m-seg** 实例分割，提出**「底边中点双路分流 + 近线车辆下部 30% 轮带接地点测距 + 遮挡记忆时序共识」**三级判定架构，在复杂透视与行人遮挡场景下实现高准确、低误报、超实时运行。

---

## 核心技术亮点

1. **全图高分辨率检测与冗余净化**：以 `1280px` 单次全图推理检出自行车与电动二轮车，通过跨类 NMS（IoU ≥ 0.45）与包含碎片剔除（Containment ≥ 0.85），消除国产电动车被同时检出为自行车/摩托车的双框冲突。
2. **底边中点初判与远/近线双路分流**：
   - **远线快路径**：底边中点明显远离停车区边界的车辆，直接根据多边形内外关系输出「合规（绿）」或「违停（红）」，免去分割计算开销；
   - **近线精路径（核心创新）**：底边靠近边界线的车辆，局部裁切并调用 `YOLO26m-seg` 提取整车实例掩码，**切除车体上部 70% 区域**以消除悬空车筐、车把与车架的三维透视偏差，**仅保留下部 30% 轮带掩码提取左右车轮接地点**并计算至边界线的有符号垂直距离。
3. **视频时序判断三机制**：
   - **抽帧追踪与 3.5s 遮挡记忆**：每 3 帧检测并以匈牙利算法关联车辆 ID，已静止车辆保留 `3.5s` 丢失记忆，防止行人或骑行者经过导致断轨；
   - **2.5s 静止窗口过滤过路车**：区分「短暂经过」与「实际违停」，仅连续停稳满 `2.5s` 且位置抖动小于容差的目标才进入违停判定；
   - **1.65s 多帧加权投票防闪烁**：分割权重 `1.35`、中点权重 `1.0`，一致率 `≥ 82%` 才锁定最终红/绿状态。

---

## 效果展示

### 单图低位轮带分割与识别输出

| 近线实例分割 (`YOLO26m-seg`) | 下部 30% 轮带接地点测距 | 最终三态判定输出 |
| :---: | :---: | :---: |
| ![整车实例分割](docs/images/stage3_seg.jpg) | ![低位轮带测距](docs/images/stage4_wheelband.jpg) | ![最终结果输出](docs/images/stage5_output.jpg) |

### 连续视频时序追踪预览（718 帧 / 30 fps 实拍）

![视频时序追踪预览](docs/images/video_preview.jpg)

---

## 实测性能指标

> 硬件测试环境：NVIDIA RTX 5090 Laptop GPU · PyTorch 2.13 (CUDA 13.0) · Ultralytics YOLO26m / YOLO26m-seg

| 评测维度 | 指标 | 实测结果 |
| :--- | :--- | :---: |
| **目标检测（微调 28 图验证）** | mAP@50 | **97.8%** |
| **目标检测（微调 28 图验证）** | 精确率 Precision / 召回率 Recall / F1 | **93.9% / 93.1% / 93.5%** |
| **目标检测（跨机位通用预训练）** | 精确率 Precision / 召回率 Recall / F1 | **85.5% / 86.2% / 85.8%** |
| **20 图边界安全审计** | 违停误报数 / 压线安全送审率 | **0 误报 / 100% (12/12)** |
| **单图推理速率** | 全图检测 / 端到端含近线分割 | **66.7 ms (15.0 FPS) / 100.3 ms (10.0 FPS)** |
| **视频处理速率（718 帧 / 24s）** | 总耗时 / 有效吞吐帧率 | **16.9 s / 42.6 FPS（1.42× 超实时）** |

---

## 项目目录结构

```text
tongji-campus-parking-detection/
├── parking_engine.py              # 核心检测、近线轮带分割与视频时序追踪引擎
├── scripts/
│   └── evaluate_dataset.py        # YOLO 格式标注集精度/召回/F1 评测脚本
├── configs/
│   ├── photo_zone_example.json    # 单图停车区多边形标定示例（Labelme 格式）
│   └── video_zones_example.json   # 视频停车区 + 监测区多边形配置示例
├── samples/
│   └── demo_photo.jpg             # 快速测试用校园实拍样例图
├── docs/images/                   # README 展示效果图
├── requirements.txt               # Python 依赖清单
└── LICENSE                        # MIT 开源协议
```

---

## 快速开始

### 1. 环境安装

推荐使用 Python 3.10+ 虚拟环境（如需 GPU 加速，请按本机 CUDA 版本安装对应的 PyTorch）：

```bash
pip install -r requirements.txt
```

### 2. 模型权重说明

- **官方预训练权重**：首次运行脚本时，若 `model_weights/` 下不存在 `yolo26m.pt` 与 `yolo26m-seg.pt`，Ultralytics 会自动下载官方权重。
- **场景微调权重（可选）**：如已获取本项目的单类微调权重 `yolo26m_two_wheeler_ft43.pt`（可存放于本仓库的 **Releases** 页面），下载后放入 `model_weights/` 目录，并通过 `--detector model_weights/yolo26m_two_wheeler_ft43.pt` 指定即可。

### 3. 单图违停识别（开箱即测）

```bash
python parking_engine.py photo samples/demo_photo.jpg \
  --zone configs/photo_zone_example.json \
  --output outputs/demo_result.jpg
```

运行完成后将输出：
- 标注可视化图片：`outputs/demo_result.jpg`
- 每辆车坐标、接触点与判定明细：`outputs/demo_result.json`

### 4. 固定机位视频违停识别

```bash
python parking_engine.py video path/to/campus_video.mp4 \
  configs/video_zones_example.json \
  --output outputs/video_result \
  --stride 3
```

运行完成后将在 `outputs/video_result/` 下生成标注视频 `parking_detection.mp4`、四格抽帧预览 `preview.jpg` 及轨迹统计 `summary.json`。

### 5. 数据集检测精度评测

```bash
python scripts/evaluate_dataset.py \
  --images path/to/val/images \
  --labels path/to/val/labels \
  --detector model_weights/yolo26m.pt \
  --conf 0.35
```

---

## 自定义机位停车区标定

支持以下两种 JSON 标定格式，程序会自动按宽高比缩放到输入画面尺寸：
1. **Labelme 格式**（推荐，如 `configs/photo_zone_example.json`）：用 [Labelme](https://github.com/labelmeai/labelme) 沿合规停车区边界勾画多边形并命名为 `parking_allowed`；
2. **自定义视频配置格式**（如 `configs/video_zones_example.json`）：包含 `frame_size`、`parking_polygon`（合规停车区）与 `monitoring_polygon`（监测感兴趣区域）。

---

## License

本项目采用 [MIT License](LICENSE) 开源。
