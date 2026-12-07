#!/usr/bin/env bash
# ==============================================================================
# Looped Qwen3.8-27B — Linux / NVIDIA 训练环境安装与自检
# ==============================================================================
# 适用：单卡 CUDA 训练（train_loop.py + MLX-CUDA）。推理服务请用 install_cuda.sh。
#
# 做四件事：
#   1. 安装 MLX CUDA 后端 + 训练依赖（含 nvidia-cuda-runtime-cu12 的 12.9 头文件）
#   2. 生成 LD_LIBRARY_PATH 配置，让 pip 的 CUDA 库优先于系统旧版
#   3. 自检：GPU 可见性、bf16 矩阵乘、GPU->host 回读
#   4. 下载公开的 v3.1 适配器与校准过的 MTP 头到 runs/public
#
# 用法：
#   bash requirements.sh                    # 安装 + 自检 + 下载权重
#   bash requirements.sh --skip-download    # 只装环境
#   bash requirements.sh --dry-run          # 只打印将要执行的命令
#   GPU=0 bash requirements.sh              # 指定使用的卡
#
# 已知环境约束（2026-12-07 记录）：
#   - 驱动为 CUDA 12.4、pip 库为 12.9 时，异步路径（graph capture / cudaMemcpy）
#     可能崩溃。本脚本默认写入 MLX_USE_CUDA_GRAPHS=0 与 CUDA_LAUNCH_BLOCKING=1
#     作为规避；驱动升到 >=575 后可去掉这两个变量。
# ==============================================================================
set -euo pipefail

GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
PY="${PYTHON:-python3}"
MLX_VERSION="${MLX_VERSION:-0.32.5}"
ADAPTER_REPO="${ADAPTER_REPO:-sliderforthewin/Looped-Qwen3.8-27B}"
ENV_FILE="${ENV_FILE:-$HOME/.loopedqwen_env}"
SKIP_DOWNLOAD=0
SKIP_VERIFY=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: bash requirements.sh [options]

Options:
  --gpu <n>          CUDA_VISIBLE_DEVICES 使用哪张卡（默认 0）
  --python <path>    指定 python 解释器（默认 python3）
  --mlx <version>    MLX 版本（默认 0.32.5）
  --skip-download    不下载适配器 / MTP 头
  --skip-verify      跳过自检
  --dry-run          只打印命令，不执行
  -h, --help         显示帮助
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --python) PY="$2"; shift 2 ;;
    --mlx) MLX_VERSION="$2"; shift 2 ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    --skip-verify) SKIP_VERIFY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "未知参数: $1" >&2; usage >&2; exit 1 ;;
  esac
done

run() {
  if (( DRY_RUN )); then
    echo "[dry-run] $*"
  else
    echo "+ $*"
    "$@"
  fi
}

echo "=================================================================="
echo " Looped Qwen3.8-27B — 训练环境安装"
echo "=================================================================="

# ---------------------------------------------------------------- 1. 驱动
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
  GPU_MEM="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1)"
  CUDA_DRV="$(nvidia-smi | awk '/CUDA Version/ {for (i=1;i<=NF;i++) if ($i=="Version:") print $(i+1)}' | head -n1)"
  echo "  显卡     : ${GPU_NAME} (${GPU_MEM} MB)"
  echo "  驱动 CUDA: ${CUDA_DRV:-unknown}"
  DRV_MAJOR="${CUDA_DRV%%.*}"
  DRV_MINOR="${CUDA_DRV#*.}"; DRV_MINOR="${DRV_MINOR%%.*}"
  if [[ -n "${DRV_MAJOR}" ]] && (( DRV_MAJOR == 12 )) && (( ${DRV_MINOR:-0} < 4 )); then
    echo "  [警告] CUDA 驱动 < 12.4，MLX CUDA 运行库要求至少 12.4"
  fi
  if [[ -n "${DRV_MAJOR}" ]] && (( DRV_MAJOR == 12 )) && (( ${DRV_MINOR:-0} < 9 )); then
    echo "  [提示] 驱动低于 12.9：异步路径可能不稳定，脚本会配置同步执行规避"
  fi
else
  echo "  [警告] 未找到 nvidia-smi，无法确认 GPU 驱动"
fi

# ---------------------------------------------------------------- 2. Python
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "错误：找不到 python 解释器 '$PY'，请先创建环境（建议 Python 3.11+）" >&2
  exit 1
fi
PY_VER="$("$PY" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
echo "  Python   : $PY_VER ($("$PY" -c 'import sys; print(sys.executable)'))"

# ---------------------------------------------------------------- 3. 依赖
PIP_FLAGS=(--extra-index-url https://pypi.org/simple)
echo
echo "[1/4] 安装 MLX CUDA 后端与训练依赖"
run "$PY" -m pip install --upgrade pip
run "$PY" -m pip install --no-cache-dir "${PIP_FLAGS[@]}" \
  "mlx[cuda12]==${MLX_VERSION}" \
  "nvidia-cuda-runtime-cu12==12.9.*" \
  "mlx-lm>=0.31.0" \
  "transformers>=5.0.0" \
  "huggingface_hub>=1.0.0" \
  hf_transfer safetensors pyarrow datasets numpy

# ---------------------------------------------------------------- 4. 运行库路径
if (( ! DRY_RUN )); then
  SP="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
  echo
  echo "[2/4] 配置 CUDA 运行库搜索路径"
  echo "  site-packages: $SP"

  if [[ ! -f "$SP/nvidia/cuda_runtime/include/cuda_fp8.h" ]]; then
    echo "  [警告] 缺少 $SP/nvidia/cuda_runtime/include/cuda_fp8.h" >&2
    echo "         请确认 nvidia-cuda-runtime-cu12 安装成功，否则 JIT 会报 __nv_fp8_e8m0" >&2
  fi

  cat > "$ENV_FILE" <<EOF
# Looped Qwen3.8-27B 训练环境（由 requirements.sh 生成）
export CUDA_VISIBLE_DEVICES="\${CUDA_VISIBLE_DEVICES:-${GPU}}"
export LD_LIBRARY_PATH="${SP}/nvidia/cublas/lib:${SP}/nvidia/cusolver/lib:${SP}/nvidia/cudnn/lib:${SP}/nvidia/cufft/lib:${SP}/nvidia/nccl/lib:${SP}/nvidia/cuda_nvrtc/lib:\${LD_LIBRARY_PATH:-}"
# 驱动 < 12.9 时的规避项；升级驱动后可注释掉下面两行
export MLX_USE_CUDA_GRAPHS="\${MLX_USE_CUDA_GRAPHS:-0}"
export CUDA_LAUNCH_BLOCKING="\${CUDA_LAUNCH_BLOCKING:-1}"
EOF
  echo "  已写入 $ENV_FILE（用 source $ENV_FILE 启用）"

  # conda 环境自动加载
  if [[ -n "${CONDA_PREFIX:-}" ]]; then
    ACT="$CONDA_PREFIX/etc/conda/activate.d/loopedqwen_cuda.sh"
    mkdir -p "$(dirname "$ACT")"
    cat > "$ACT" <<EOF
SP=\$(python -c 'import site;print(site.getsitepackages()[0])' 2>/dev/null)
export LD_LIBRARY_PATH="\$SP/nvidia/cublas/lib:\$SP/nvidia/cusolver/lib:\$SP/nvidia/cudnn/lib:\$SP/nvidia/cufft/lib:\$SP/nvidia/nccl/lib:\$SP/nvidia/cuda_nvrtc/lib:\${LD_LIBRARY_PATH:-}"
export MLX_USE_CUDA_GRAPHS="\${MLX_USE_CUDA_GRAPHS:-0}"
export CUDA_LAUNCH_BLOCKING="\${CUDA_LAUNCH_BLOCKING:-1}"
EOF
    echo "  已写入 conda 激活脚本 $ACT（重新 activate 生效）"
  fi

  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

# ---------------------------------------------------------------- 5. 自检
if (( ! SKIP_VERIFY && ! DRY_RUN )); then
  echo
  echo "[3/4] 自检"
  "$PY" - <<'PYEOF'
import sys
import mlx.core as mx

print("  mlx      :", mx.__version__)
print("  device   :", mx.default_device())
cuda = getattr(mx, "cuda", None)
print("  cuda     :", cuda.is_available() if cuda and hasattr(cuda, "is_available") else "n/a")
if "cpu" in str(mx.default_device()).lower():
    print("  [错误] MLX 仍在 CPU 上运行，检查 LD_LIBRARY_PATH 与 NVIDIA 驱动", file=sys.stderr)
    sys.exit(1)

a = mx.random.normal((2048, 2048)).astype(mx.bfloat16)
b = mx.random.normal((2048, 2048)).astype(mx.bfloat16)
c = a @ b
mx.eval(c)
print("  bf16 矩阵乘: ok", float(c[0, 0].item()))

for _ in range(20):
    x = mx.random.normal((512, 512)).astype(mx.bfloat16)
    y = x @ x.T
    mx.eval(y)
    _ = float(y[0, 0].item())        # GPU -> host 回读，覆盖已知崩溃路径
print("  GPU->host 回读: ok")
PYEOF
fi

# ---------------------------------------------------------------- 6. 权重
if (( ! SKIP_DOWNLOAD && ! DRY_RUN )); then
  echo
  echo "[4/4] 下载 v3.1 适配器与校准 MTP 头"
  mkdir -p runs/public
  "$PY" - <<PYEOF
from huggingface_hub import snapshot_download
path = snapshot_download(
    repo_id="${ADAPTER_REPO}",
    allow_patterns=[
        "v3.1/ckpt_200.safetensors", "v3.1/ckpt_200.json",
        "model-mtp.safetensors", "ckpt_final.safetensors", "SHA256SUMS",
    ],
    local_dir="runs/public",
)
print("  已下载到:", path)
PYEOF
fi

cat <<EOF

==================================================================
 完成。下一步：
   source ${ENV_FILE}

   # 2 步冒烟（先确认显存与步耗时）
   ${PY} -u train_loop.py \\
     --model Qwen/Qwen3.8-27B \\
     --resume runs/public/v3.1/ckpt_200.safetensors \\
     --mtp-weights runs/public/model-mtp.safetensors \\
     --steps 2 --grad-accum 1 --seq-len 2048 \\
     --memory-limit-gb 85 --out runs/smoke

   # 正式训练（Stage 1A）
   ${PY} -u train_loop.py \\
     --model Qwen/Qwen3.8-27B \\
     --resume runs/public/v3.1/ckpt_200.safetensors \\
     --mtp-weights runs/public/model-mtp.safetensors \\
     --n-coding 1200 --n-per-latent-task 400 \\
     --steps 600 --grad-accum 2 --seq-len 2048 --delta-chunk-size 64 \\
     --lr 3e-5 --lora-lr 1e-5 \\
     --lam-kl 0.15 --lam-mtp 0.15 --lam-dflash 0.02 \\
     --thinking-mix 0.60 --ret-frac 0.25 --max-train-passes 4 \\
     --memory-limit-gb 85 --ckpt-every 150 --auto-resume \\
     --out runs/stage1a_2k 2>&1 | tee runs/stage1a_2k.log

 驱动升级到 >=575 后，可从 ${ENV_FILE} 中删除
 MLX_USE_CUDA_GRAPHS / CUDA_LAUNCH_BLOCKING 两行以恢复图捕获加速。
==================================================================
EOF
