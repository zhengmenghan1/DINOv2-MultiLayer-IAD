#!/bin/bash
# 推理入口 —— 平台固定以 `sh start.sh /input/ /output/` 调用
# 依《第三方推理库集成规范》：
#   输入 /input/param.json（algorithmType=103，含 imagePath / cnnParam）
#   输出 /output/<图片名>.json（无缺陷也必须写 []）+ /output/reasoning.log
set -u

TOOL_DIR="/home/apps/ats-reasoning-tool"
INPUT_DIR="${1:-/input}"
OUTPUT_DIR="${2:-/output}"

cd "$TOOL_DIR"
export HF_HUB_OFFLINE=1
export HF_HOME=/home/apps/hf_cache
export PYTHONUNBUFFERED=1

mkdir -p "$OUTPUT_DIR"

# 记录环境信息，供运行故障排查；平台推理日志由 Python 入口统一写入。
{
  echo "=== start.sh $(date '+%F %T') ==="
  echo "input=$INPUT_DIR output=$OUTPUT_DIR"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "nvidia-smi 不可用"
  python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available())"
} > "$OUTPUT_DIR"/start_env.log 2>&1 || true

exec python tools/run_inference.py \
    --param "$INPUT_DIR/param.json" \
    --input-dir "$INPUT_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --banks models/banks \
    --config configs/per_class.yaml
