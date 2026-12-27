# DINOv2-MultiLayer-IAD：基于冻结 DINOv2 多层特征与记忆库的工业异常检测与定位框架

[English](README.md) | **简体中文** | [Русский](README_ru.md)

基于冻结预训练 **DINOv2** 多层特征与正常样本记忆库（Memory Bank）的工业缺陷无监督检测与像素级定位方案，面向 **Omni-AD（CVPR 2026）** 30 类工业质检基准，兼顾定位精度、推理速度与严格的无监督合规约束。

> **数据声明**：本仓库仅公开算法源码与配置文件，**不包含**任何训练集图片、测试集图片、像素级标注掩码（GT Mask）或外部私有数据。数据集请遵循官方协议自行获取。

---

## 演示视频

<p align="center">
  <img src="assets/promo.gif" alt="DINOv2-MultiLayer-IAD Demo" width="100%" />
</p>

---

## 核心特性

- **严格无监督 & 推理完全冻结**：训练阶段仅使用正常样本（`train/good`）提取特征建库，不更新主干参数；推理阶段全程 `eval()` + `inference_mode()`，记忆库只读，杜绝任何 Test-Time Adaptation（详见 [COMPLIANCE_zh.md](COMPLIANCE_zh.md)）。
- **多层 DINOv2 特征融合**：采用冻结的 DINOv2 + Register 主干（`vit_small_patch14_reg4_dinov2.lvd142m` / `vit_base_patch14_reg4_dinov2.lvd142m`），提取第 `[2, 5, 8, 11]` 个 Transformer Block 的 patch 特征，逐层 L2 归一化后拼接。
- **图像级与像素级分支解耦后处理**：
  - 像素异常图按类别选择性启用 **Center-Surround 锐化**（抑制背景漂移，提升 AUPRO / F1）或 **峰值保持上采样**（防止微小缺陷在插值时被稀释）；
  - 图像级异常分数在未锐化分数图上按类别配置聚合方式（`max` / `mean` / `top1%` / `q99.9`）；
  - 业务侧支持阈值二值化、形态学滤波与原图坐标多边形轮廓导出（无缺陷统一输出 `[]`）。
- **低延迟三阶段异步推理流水线**：`多线程 CPU 解码缩放 ∥ 主线程 GPU FP16 前向与近邻检索 ∥ 后台线程多边形提取与产物落盘`，同配置主干实例跨类复用。
- **大图不 OOM 的流式评测**：提供基于直方图的流式像素级 AUROC / AP / F1 与 AUPRO 评测模块。

---

## 目录结构

```text
.
├── configs/
│   ├── per_class.yaml          # 30 类最终配置（主干、分辨率、阈值、平滑与后处理）
│   ├── per_class_uniform.yaml  # 统一基线配置
│   ├── base.yaml               # 通用项目配置模板
│   └── size_to_class.json      # 图像原生尺寸到类别名的辅助映射
├── src/
│   ├── models/featbank/
│   │   ├── vit.py              # 冻结 DINOv2 特征提取与 PatchBank 最近邻检索
│   │   ├── model.py            # ResNet 基线实现
│   │   ├── normalstats.py      # 可选：仅基于正常样本的对角位置残差门控
│   │   └── pixel_fusion.py     # 可选：像素异常图融合
│   ├── datasets/omni_ad.py     # 数据集索引与加载器
│   ├── metrics/                # 图像/像素级评测与流式 AUPRO
│   ├── platform/               # 结果 JSON、pred.json/.npy 及训练/推理日志
│   ├── postprocess.py          # 异常图转多边形轮廓
│   ├── compliance.py           # 推理冻结与只读记忆库运行时守卫
│   └── image_io.py             # 兼容中文路径的图像读取
├── tools/
│   └── run_inference.py        # 推理主入口（支持本地目录与平台 param.json）
├── train.py                    # 训练建库入口（容器平台规范）
├── start.sh                    # 容器推理启动脚本
├── README.md                   # 项目说明（英文默认版）
├── README_zh.md                # 项目说明（简体中文版）
├── COMPLIANCE.md               # 无监督与推理冻结约束说明（英文版）
├── COMPLIANCE_zh.md            # 无监督与推理冻结约束说明（简体中文版）
└── requirements.txt            # Python 依赖清单
```

---

## 环境安装

建议使用 Python 3.10 + CUDA 环境（PyTorch 2.1.2 / CUDA 11.8 或兼容版本）：

```bash
# 1. 根据本机 CUDA 版本安装 PyTorch / torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 2. 安装项目依赖
pip install -r requirements.txt
```

---

## 模型权重准备

本方案涉及两类权重：

1. **DINOv2 预训练主干（自动下载，无需手动存放）**
   - 联网运行推理或建库时，`timm` 会自动从 Hugging Face 拉取官方 `vit_small_patch14_reg4_dinov2.lvd142m`（约 84 MB）与 `vit_base_patch14_reg4_dinov2.lvd142m`（约 330 MB）。
   - 国内网络可配置镜像加速：
     ```bash
     export HF_ENDPOINT=https://hf-mirror.com
     ```
   - 如需完全离线运行，提前准备好缓存目录并设置：
     ```bash
     export HF_HUB_OFFLINE=1
     export HF_HUB_CACHE=/path/to/hf_cache
     ```

2. **30 类记忆库权重（可选下载或自行建库）**
   - **方式 A（直接下载预建记忆库）**：如本仓库在 **[Releases](https://github.com/zhengmenghan1/DINOv2-MultiLayer-IAD/releases)** 页面提供了 `omniad_30cls_banks_v1.zip`（即打包的 `output.bin`，约 1.0 GB，仅含 30 个 `.pt` 特征矩阵与 `index.json`，不含原图），下载后解压至 `models/banks/` 即可直接推理：
     ```bash
     mkdir -p models/banks
     unzip omniad_30cls_banks_v1.zip -d models/banks/
     ```
   - **方式 B（使用正常样本自行建库）**：由于本方案无梯度训练、仅提取正常图像特征，准备任意类别的正常图目录即可在数秒至数十秒内重新生成对应 `.pt` 记忆库。

---

## 数据目录结构

本地准备数据时，请按如下结构组织（数据目录已被 `.gitignore` 忽略，不会被提交）：

```text
data/omni-ad-30/
└── <category_name>/
    ├── train/
    │   └── good/           # 仅放正常训练图
    │       ├── 000.png
    │       └── ...
    ├── test/
    │   ├── good/           # 正常测试图
    │   └── <defect_type>/  # 缺陷测试图
    └── ground_truth/
        └── <defect_type>/  # 像素级二值掩码（仅用于开发集评测）
```

---

## 快速开始

### 1. 本地目录推理

确保 `models/banks/` 下已放入对应类别的 `*.pt` 记忆库（联网状态会自动下载 DINOv2 主干，需取消离线变量）：

```bash
HF_HUB_OFFLINE=0 python tools/run_inference.py \
  --input-dir ./data/omni-ad-30/lunch_box_lid/test \
  --output-dir ./outputs/preds \
  --banks ./models/banks \
  --config ./configs/per_class.yaml \
  --class-name lunch_box_lid
```

Windows PowerShell 示例：

```powershell
$env:HF_HUB_OFFLINE = "0"
python tools/run_inference.py `
  --input-dir .\data\omni-ad-30\lunch_box_lid\test `
  --output-dir .\outputs\preds `
  --banks .\models\banks `
  --config .\configs\per_class.yaml `
  --class-name lunch_box_lid
```

推理产物说明：
- `./outputs/preds/<图片名>.json`：缺陷轮廓多边形结果（无缺陷时输出 `[]`）；
- `./outputs/preds/reasoning.log`、`error_report.txt`：推理进度与异常留痕；
- `<pred-dir>/pred.json` 与 `<pred-dir>/pred_maps/test/*.npy`：图像级异常分数与连续像素异常图（可通过 `--no-pred` 关闭）。

常用推理环境变量：
- `OMNIAD_PIPE=0`：关闭多线程流水线；
- `OMNIAD_WORKERS=4`：设置图像解码/缩放线程数（1~4）；
- `OMNIAD_NPY512=0`：输出原图尺寸分数图（默认输出长边 512 并自动映射多边形回原图坐标）；
- `OMNIAD_FORCE_FP32=1` / `OMNIAD_FORCE_CPU=1`：强制使用 FP32 或 CPU。

### 2. Docker 容器标准入口（训练建库 / 平台推理）

若在兼容的 Linux GPU 容器中按平台目录规范运行：

```bash
# 训练建库（输入挂载 /input，输出挂载 /output）
docker run --rm --network none --gpus all \
  -v /absolute/train_input:/input:ro \
  -v /absolute/train_output:/output \
  --entrypoint /bin/bash \
  <your-docker-image>:<tag> \
  -c 'cd /root && python train.py'

# 推理（需要向 /input/pred 写入评分产物，/input 不可只读挂载）
docker run --rm --network none --gpus all \
  -v /absolute/infer_input:/input \
  -v /absolute/infer_output:/output \
  --entrypoint /bin/bash \
  <your-docker-image>:<tag> \
  -c 'cd /home/apps/ats-reasoning-tool && sh start.sh /input/ /output/'
```

---

## 注意事项

- [train.py](train.py) 为容器平台交付入口，默认读取 `/input` 并输出至 `/output`；若在本地非容器环境直接建库，请按需修改顶部路径常量 `TOOL_DIR` / `OUT` 或参考 `src/models/featbank/vit.py` 中的 `ViTFeatureExtractor` 与 `PatchBank` 接口调用。
- `configs/per_class.yaml` 中的逐类阈值与后处理超参数是在开发集上标定得到的参考工作点，迁移至其他产线数据时建议在对应验证集重新标定阈值。
