# H20 单卡训练环境与进展记录

> 更新：2026-12-07　主机：`TENCENT64`（8× NVIDIA H20 96 GB）　分支：`main`

## 目标

在 8 卡 H20 服务器上用**单张卡**跑 `train_loop.py`（MLX-CUDA），先完成 Stage 1A 的 600 步 SFT。
8 卡不做并行：vLLM 插件只支持 `TP=1`，训练脚本也没有 DDP/FSDP。

## 环境现状

| 项 | 值 |
|---|---|
| Python | 3.10.14（conda 环境 `loopedqwen`） |
| 显卡 | 1× H20 96 GB（`CUDA_VISIBLE_DEVICES=0`） |
| 驱动 CUDA | **12.4** |
| MLX | 0.32.5（`mlx[cuda12]`，运行库为 12.9 编译） |
| 依赖 | `mlx-lm>=0.31.0`、`nvidia-cuda-runtime-cu12==12.9.*`、`transformers>=5.0.0` |

权重与适配器：

- 基础模型：`Qwen/Qwen3.8-27B`（BF16，约 54 GB）
- warm-start：`runs/public/v3.1/ckpt_200.safetensors`（公开仓库，替代私有的 v2 `ckpt_600`）
- MTP：`runs/public/model-mtp.safetensors`

> `sliderforthewin/loopedqwen-v3-staging` 是**私有**仓库，公开访问 404。
> 对应的 `v3_data/sft_train.jsonl` 拿不到，训练改用内置合成数据（`--n-coding` 提到 1200 补量）。

## 已解决的三个报错

1. **`libmlx.so` 缺失** —— Linux 上 `pip install mlx` 只装薄壳，必须 `mlx[cuda12]`。
2. **`cublasSetEnvironmentMode` 未定义** —— 系统 `/usr/local/cuda-12.4/lib64` 的旧 cublas 抢在 pip 12.9 之前被加载。解决：把 `site-packages/nvidia/*/lib` 放到 `LD_LIBRARY_PATH` 最前面。
3. **JIT 报 `__nv_fp8_e8m0` incomplete type** —— MLX 优先找 `site-packages/nvidia/cuda_runtime/include`，该包没装所以回落到 12.4 头文件。解决：`pip install nvidia-cuda-runtime-cu12==12.9.*`。

## 当前阻塞：异步执行路径不稳定

| 场景 | 结果 |
|---|---|
| `MLX_USE_CUDA_GRAPHS=1`（默认） | `cudaStreamEndCapture` 失败 |
| `MLX_USE_CUDA_GRAPHS=0`，异步 | step 0 后崩：`cudaMemcpy ... invalid argument`（`allocator.cpp:310`，`move_to_unified_memory`） |
| `MLX_USE_CUDA_GRAPHS=0` + `CUDA_LAUNCH_BLOCKING=1` | **稳定**，5 步通过并保存 `ckpt_5.safetensors` |

结论：不是训练逻辑问题（loss 起步 0.004–0.017，说明 warm-start 加载正常），而是 MLX CUDA 后端在异步路径上的资源竞态；同步执行即可绕开。
首要怀疑仍是**驱动 12.4 配 12.9 运行库**——MLX 用到了 `cudaMallocAsync` 内存池、managed memory 和独立 free stream。

## 已取得的实测数据

冒烟配置（`seq_len=1024`、`grad-accum=1`、`n-coding=200`）：

- step 耗时：8.4 / 6.3 / 8.0 / 3.2 / 1.9 s（前几步含 JIT 编译）
- 显存峰值：**57.67 GB**（`--memory-limit-gb 80/85` 余量充足）
- 首个正式配置（`seq_len=2048`、`grad-accum=2`）在 step 1 用的是 6.1 s/step

按此推算，600 步约 1–2 小时。

## 下一步

1. **先跑起来**：`CUDA_LAUNCH_BLOCKING=1 MLX_USE_CUDA_GRAPHS=0` 跑完整 600 步，`--auto-resume` 防中断。
2. **定位回归**：试 `mlx[cuda12]==0.32.4`，去掉 `CUDA_LAUNCH_BLOCKING` 跑 30 步，确认是否为 0.32.5 引入。
3. **定位算子**：`compute-sanitizer --tool memcheck` 跑 2 步小配置。
4. **根治**：驱动升到 ≥ 575，然后去掉两个规避开关（可恢复 10–30% 速度）。
5. 训练完成后核对 `runs/stage1a_2k/ckpt_600.json` 的 `loop_config` 与 `T_max`。

## 复现命令

环境安装与自检：

```bash
bash requirements.sh            # 装依赖 + 写环境变量 + 自检 + 下载公开权重
source ~/.loopedqwen_env
```

正式训练：

```bash
CUDA_LAUNCH_BLOCKING=1 MLX_USE_CUDA_GRAPHS=0 CUDA_VISIBLE_DEVICES=0 \
python -u train_loop.py \
  --model Qwen/Qwen3.8-27B \
  --resume runs/public/v3.1/ckpt_200.safetensors \
  --mtp-weights runs/public/model-mtp.safetensors \
  --n-coding 1200 --n-per-latent-task 400 \
  --steps 600 --grad-accum 2 --seq-len 2048 --delta-chunk-size 64 \
  --lr 3e-5 --lora-lr 1e-5 \
  --lam-kl 0.15 --lam-mtp 0.15 --lam-dflash 0.02 \
  --thinking-mix 0.60 --ret-frac 0.25 --max-train-passes 4 \
  --memory-limit-gb 85 --ckpt-every 150 --auto-resume \
  --out runs/stage1a_2k 2>&1 | tee runs/stage1a_2k.log
```
