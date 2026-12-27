# COMPLIANCE.md — 合规红线清单（唯一依据）

[English](COMPLIANCE.md) | **简体中文**

> 本项目所有代码、镜像、文档都必须满足本文每一条。
> 任何代码改动先在本文找到对应条目，再写实现。
> 依据来源：赛题文档 + 两份组委会补充说明（2026-08-18 官方答复）+ 09-03 直播现场裁定 + 组委会 2026-09-11 确认。
> 最后更新：2026-09-20（修正 C1/B3/D1–D8 的"代码落地位置"——原表指向 `state_logger.py`/`train_adapter.py`/`infer_adapter.py`/`tune_threshold.py`/`bench_infer.py` 等**不存在的文件**，与实际实现不符）

---

## A. 数据来源（约束 4）

| # | 规则 | 代码落地位置 | 校验方式 |
|---|---|---|---|
| A1 | 只能使用 Omni-AD 官方数据集（含基于官方训练集自身的增强/生成） | `src/datasets/omni_ad.py` 全部路径由 `data_root` 派生，不接受外部路径参数 | `tools/compliance_check.py` 扫描硬编码路径 |
| A2 | 禁止 MVTec AD / VisA / BTAD / MPDD / Real-IAD / MVTec LOCO / AnomalySeg 等任何外部工业异常检测数据 | 代码中不得出现上述字符串；`requirements` 里不得引入依赖其预训练权重的包 | 静态扫描关键词黑名单 |
| A3 | **DTD（纹理数据集）明确禁止**（直播现场点名） | 同上，关键词黑名单含 DTD | 静态扫描 |
| A4 | 企业/实验室自采工业缺陷数据禁止 | 不引入任何外部数据目录 | 静态扫描 + 人工评审 |
| A5 | 允许：ImageNet / DINOv3 / CLIP 等**官方通用**预训练权重、COCO / ADE20k 等通用分割权重 | `src/models/` 只用官方权重；权重来源写进 `docs/pretrained_sources.md` 留证 | 人工核对来源说明 |
| A6 | 若某预训练权重**曾在工业异常数据上自监督/微调过** → 不得使用 | 下载权重前核对官方 README/HF 卡片 | 人工核对 + 留证 |
| A7 | 数据增强/生成只能源自官方训练集；不得把别处的缺陷图搬来做生成 | 增强模块只能读 `train/good` | 代码审查 |

## B. 训练阶段（约束 1 + 5）

| # | 规则 | 代码落地位置 | 校验方式 |
|---|---|---|---|
| B1 | 范式为无监督：训练**只能**用正常样本 | `TrainGoodDataset` 路径硬编码 `train/good`，构造时 assert 不含 `test` | 断言 + 静态扫描 |
| B2 | **dev 测试集（含标注）绝不能进入训练循环** | `DevDataset` 默认隐藏标签；`train.py` 不 import `DevDataset` | `tools/compliance_check.py` 检查 train.py 的 import |
| B3 | dev 集只能用于：验证、模型选择、调阈值 | `tools/calibrate_thresholds.py`、`tools/recalibrate_from_banks.py` 单独入口，产物是 `configs/per_class.yaml` | 代码审查 |
| B4 | **30 类的训练必须都用同一份训练镜像**（平台文档里的"训练库" = 训练镜像/算法库，**不是数据集**）；不得为不同类别使用不同镜像；镜像需同时兼容"单类"与"混类"两种输入 | `train.py` 支持 `categories=all`（混类输入）；平台按"每类一个数据集"发起训练，30 类 = 30 次任务 = 30 个 `output.bin`，属**平台原生形态**，非我方选择 | 适配层代码审查 |

## C. 推理阶段（约束 5，最易踩）

| # | 规则 | 代码落地位置 | 校验方式 |
|---|---|---|---|
| C1 | 推理时**模型完全冻结**：`model.eval()` + `torch.no_grad()`/`inference_mode()` | 平台入口 `tools/run_inference.py`：`@torch.inference_mode()` + `get_extractor()` 里 `.eval()` + `BankRunner.__init__` 的强断言；`src/compliance.py::frozen_inference` 走全量指纹，用在 `src/infer.py` 与自测工具（每图哈希 88MB 太贵，不进逐图链） | 运行时断言 + 静态扫描 |
| C2 | BN running statistics **不更新** | `model.eval()` 保证；额外 assert `not model.training` 且所有 BN `track_running_stats` 处于 eval 态 | 运行时断言 |
| C3 | memory bank **只读不写** | bank 训练期构建后 `requires_grad_(False)` + 只读访问；推理代码不含写入分支 | 代码审查 + 运行时 assert |
| C4 | **禁止一切 test-time adaptation**：熵最小化、伪标签自训练、bank 更新、BN 更新 | 代码中不得出现 optimizer/scheduler/backward 于推理路径 | 静态扫描：`infer.py` 及被其引用模块中不得出现 `optimizer` / `loss.backward` |
| C5 | 纯前向 TTAug（多尺度/翻转融合）允许，但计入推理耗时 | 作为可选开关，默认关闭 | 配置项 |
| C6 | 推理代码**不得读取** label / mask / 异常分数 GT / 缺陷坐标 / 含异常标识的文件名或元信息 | `infer.py` 只用图像像素、尺寸、通道数、类别 ID | 静态扫描 + 人工评审 |
| C7 | 测试集标注不得作为预测结果 | 输出 json 必须由模型前向产生 | 代码审查 |

## D. 工程与交付

| # | 规则 | 代码落地位置 |
|---|---|---|
| D1 | 训练日志：`state.txt`（UTF-8），含 `Epoch(train) [14][7/7] Iter: … eta: … time: … memory: … loss:` 格式，结束前不得出现 `finish` | `src/platform/train_log.py::TrainStateLog`（由 `docker/train.py` 调用） |
| D2 | 模型输出统一为 `output.bin` | `docker/train.py::write_outputs()`（= banks 目录的 zip） |
| D3 | 推理输入 `/input/param.json`：`algorithmType=103`、`trainImageSource=5`、自定义参数在 `cnnParam` 内 | `tools/run_inference.py::main()`（读 param、解 `imagePath`/`modelPath`） |
| D4 | 推理输出：每图一个 `图片名.json` 到 `/output/`；**无缺陷图也必须输出空数组 `[]`** | `src/platform/result_json.py::write_result_json()` |
| D5 | 推理日志 `/output/reasoning.log`：`reasoning start` → 进度行 → `reasoning close success` | `src/platform/result_json.py::ReasoningLog` |
| D6 | 推理单张端到端 **≤ 100ms**（含预处理+推理+后处理） | `tools/latency_bench.py`（另有 `latency_budget.py` / `latency_average_budget.py`） |
| D7 | 推理峰值显存 **≤ 24GB** 且无抖动 | `tools/measure_vram.py`，另看平台 `/output/start_env.log` |
| D8 | 镜像 zip **≤ 5GB**，每日上传 ≤ 3 次 | `tools/pack_upload.py` 打包后打印体积与条目数 |
| D9 | **代码/镜像/文档不得出现学校信息**（违者扣 10 分） | `tools/compliance_check.py` 关键词扫描（含 git 历史与镜像构建产物） |
| D10 | 最终提交镜像必须**同时含训练与推理**，组委会会重跑复现 → 3 次跑分波动 ≤ 2% | `docker/Dockerfile` 同时装两条入口；固定随机种子 |

## E. 不确定 / 待确认项（保持警惕）

| # | 事项 | 当前处理 |
|---|---|---|
| E1 | 镜像上限文档写 5GB、截图写 10GB（矛盾） | 按最保守 5GB 准备 |
| E2 | AUPRO 的 PRO 聚合口径（按连通域等权 vs 按面积加权）平台实现未知 | 两者都实现，默认等权，本地对不上平台时切换 |
| E3 | 平台像素级指标实现是否池化全数据集 | 本地两套口径都算，以平台为准 |
| E4 | 官方开发测试集只公开约 40% | 本地指标只能当"相对参考"，不做绝对判断 |

---

## 自查流程（每次提交前必做）

```bash
# 1. 静态合规扫描（学校信息 / 外部数据集 / 推理冻结）
.venv/Scripts/python.exe tools/compliance_check.py --root .

# 2. 推理合规（运行时断言，模拟平台调用）
.venv/Scripts/python.exe tools/compliance_check.py --runtime

# 3. 性能回归（100ms / 24GB 红线）——注意本机无 CUDA 11 环境，只能测 CPU 数字
.venv/Scripts/python.exe tools/latency_bench.py
.venv/Scripts/python.exe tools/measure_vram.py
```
