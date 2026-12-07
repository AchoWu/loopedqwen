# Looped Qwen3.8-27B 架构导读（含代码位置）

本文按"一个 token 从进入模型到输出"的顺序梳理实现，每条说明都给出对应代码位置，并链接到源文件的对应行。所有行号基于当前 `main` 分支，引用的是定义体所在行。

> 链接文字为 `路径:行号`，点击后打开对应源文件，再按行号定位到位置。不使用 `#L…` 行锚点，因为它会被部分渲染器当成标题锚点而报"找不到标头"。

---

## 1. 一句话说清楚

冻结的 Qwen3.8-27B 被切成三段：**前段 prelude（第 0–23 层）跑一次 → 核心 core（第 24–39 层）跑 `T` 次 → 尾段 coda（第 40–63 层）跑一次**。核心层只额外挂载约 62.85M 参数的可训练适配器（占模型 0.23%），训练后模型在隐藏空间里反复"想"，从而用更少的可见 `<think>` token 得出答案。

- 层划分与参数校验：[looped_qwen38.py:613-629](../looped_qwen38.py)
  - `n_total = len(text.layers)`，`interval = full_attention_interval`（默认 4）
  - 要求 `core_start` / `core_end` 是 `interval` 的整数倍，且 `0 < core_start < core_end < n_total`
- 切分本身：[looped_qwen38.py:627-629](../looped_qwen38.py)（`self.prelude` / `raw_core` / `self.coda`）

---

## 2. 配置对象：`LoopConfig`

定义：[looped_qwen38.py:276-339](../looped_qwen38.py)

| 字段 | 默认值 | 含义 | 位置 |
|---|---|---|---|
| `core_start` / `core_end` | 24 / 40 | 核心层区间（半开） | [looped_qwen38.py:278-279](../looped_qwen38.py) |
| `num_passes` | 2 | 核心层循环次数 `T` | [looped_qwen38.py:280](../looped_qwen38.py) |
| `mode` | `"gated_workspace"` | 循环模式：`gated_workspace` / `anchor_reset` / `residual_refine` | [looped_qwen38.py:281](../looped_qwen38.py) |
| `mixer_rank` / `entry_rank` | 128 | 跨轮混合器 / 入口门的低秩宽度 | [looped_qwen38.py:282-283](../looped_qwen38.py) |
| `lora_rank` / `lora_alpha` | 16 / 32 | 核心 LoRA 秩与缩放 | [looped_qwen38.py:284-285](../looped_qwen38.py) |
| `lora_targets` | `"routing_and_out"` | 挂 LoRA 的投影集合 | [looped_qwen38.py:286](../looped_qwen38.py) |
| `coda_lora_rank` / `coda_lora_layers` | 16 / 12 | 尾段前 12 层的 LoRA | [looped_qwen38.py:287-288](../looped_qwen38.py) |
| `per_pass_conditioning` | `True` | 是否按 `(pass_idx, remaining_passes)` 调节 LoRA | [looped_qwen38.py:289](../looped_qwen38.py) |
| `max_passes` / `t_max` | 8 / `None` | 允许的最大 `T` / 训练时见过的最大 `T` | [looped_qwen38.py:296-297](../looped_qwen38.py) |
| `loop_cd_omega` / `loop_cd_ref` / `loop_cd_rms_match` | 0.0 / `"prev"` / `True` | LoopCD-Hidden 参数 | [looped_qwen38.py:298-300](../looped_qwen38.py) |

两个关键派生逻辑：

- `__post_init__` 的参数校验：[looped_qwen38.py:301-314](../looped_qwen38.py)（`num_passes > max_passes`、未知 mode、未知 `lora_targets` 都会直接抛错）
- `max_trained_slot`：[looped_qwen38.py:315-318](../looped_qwen38.py)，返回 `T_max - 2`。这是所有"轮次门控槽位"的截断上限，三个运行时都必须一致。
- `from_metadata`：[looped_qwen38.py:319-339](../looped_qwen38.py)，读取 `ckpt_*.json`。当 `version` 缺失（即 v1 Gate 3/4 权重）时，自动补上 `out_only`、`per_pass_conditioning=False`、`lora_alpha=0.0`（不缩放）、`fp32_lora_eval=True`，这是 v1 兼容的全部逻辑。

---

## 3. 适配器组件（核心层内部发生的事）

### 3.1 `LoRALinear`——零初始化的低秩增量 + 轮次缩放

定义：[looped_qwen38.py:342-425](../looped_qwen38.py)

- 初始化：[looped_qwen38.py:350-379](../looped_qwen38.py)
  - `lora_a` 用 `1/sqrt(in_dims)` 缩放的正态初始化，`lora_b = 0` → **初始增量恒为 0**
  - `scale = alpha / rank`（[looped_qwen38.py:364-366](../looped_qwen38.py)）。注意 v1 里 `alpha=0` 时 `scale=1.0`，即不缩放。
  - 轮次门控 `pass_delta` / `rem_delta`：[looped_qwen38.py:372-375](../looped_qwen38.py)，形状 `(max_extra_passes, rank)`，零初始化
- 槽位截断：`_clamp_slot` 在 [looped_qwen38.py:384-388](../looped_qwen38.py)，取 `min(pass_delta.shape[0]-1, max_slot)`
- 前向：[looped_qwen38.py:397-425](../looped_qwen38.py)
  - 训练 / fp32 推理路径：[looped_qwen38.py:402-412](../looped_qwen38.py)，放大 `gate = 1 + pass_delta[p] + rem_delta[r]`
  - `eval()` 快路径：[looped_qwen38.py:414-424](../looped_qwen38.py)，不把宽激活（如 MLP 中间层）升到 FP32

### 3.2 `WorkspaceEntry`——跨轮的"工作区入口门"

定义：[looped_qwen38.py:428-492](../looped_qwen38.py)，核心公式写在 docstring [looped_qwen38.py:429-438](../looped_qwen38.py)：

```
s_hat = rms_match(norm_s(s_{p-1}), anchor)
delta = B(A([norm_s(s_{p-1}), norm_a(anchor)]))
x_0^{(p)} = anchor + tanh(g_state) * (s_hat - anchor) + g_mix * delta
```

- 关键设计：`g_state`、`g_mix` 全部零初始化（[looped_qwen38.py:451-458](../looped_qwen38.py)），所以初始化时 `x_0^{(p)} == anchor` **逐位相等**，`T=1` 与原模型完全一致。
- 但 `s_hat - anchor` 是满 5120 维的，所以第 0 步 `dL/dg_state != 0`，梯度不会断。
- 公式实现：[looped_qwen38.py:468-492](../looped_qwen38.py)；`tanh` 软夹紧在 [looped_qwen38.py:490](../looped_qwen38.py)；轮次门控拼接在 [looped_qwen38.py:479-486](../looped_qwen38.py)。

### 3.3 `CrossPassMixer`——上一轮向当前轮的低秩消息

定义：[looped_qwen38.py:495-542](../looped_qwen38.py)

- 参数：`mix_a`（`rank×hidden`）、`mix_b`（`hidden×rank`，1e-3 缩放）、`gamma=0`、`delta_kappa=0`（[looped_qwen38.py:504-511](../looped_qwen38.py)）
- 前向：[looped_qwen38.py:527-541](../looped_qwen38.py)，`out = x + delta_kappa*x + gamma*delta`。用 `1 + delta_kappa` 形式是为了让解耦的权重衰减不会把残差流"往 0 拉"。

### 3.4 `ResidualTapBridge`——DFlash2 特征对齐

定义：[looped_qwen38.py:544-561](../looped_qwen38.py)（零初始化投影）。只在 `enable_dflash_bridges=True` 且层号落在核心区内时构建：[looped_qwen38.py:674-679](../looped_qwen38.py)。

### 3.5 `CoreStep`——核心层的一轮封装

定义：[looped_qwen38.py:564-595](../looped_qwen38.py)

- `bind_pass_context`：[looped_qwen38.py:573-577](../looped_qwen38.py)
- `__call__` 里**再次**绑定轮次上下文（[looped_qwen38.py:590-592](../looped_qwen38.py)），原因是 `mlx.nn.utils.checkpoint` 反向重算时必须恢复当前轮的 `(p_idx, rem_idx)` 整数
- 执行顺序：先 mixer 再 layer（[looped_qwen38.py:593-595](../looped_qwen38.py)）

---

## 4. 组装：`LoopedQwen38.__init__`

定义：[looped_qwen38.py:598-679](../looped_qwen38.py)

1. `base.freeze()` + 取出 `embed_tokens` / `norm` / `lm_head` / `mtp`：[looped_qwen38.py:600-611](../looped_qwen38.py)
2. 层切分与合法性校验：[looped_qwen38.py:613-629](../looped_qwen38.py)
3. `max_extra = max_passes - 1`（`per_pass_conditioning` 关闭时为 0）：[looped_qwen38.py:625](../looped_qwen38.py)
4. `workspace_entry`：[looped_qwen38.py:636-640](../looped_qwen38.py)（仅 `gated_workspace` 模式创建）
5. 核心层包装成 `CoreStep`（每个 `CoreStep` 自带一个 `CrossPassMixer`）：[looped_qwen38.py:642-655](../looped_qwen38.py)
6. 尾段前 12 层挂 LoRA：[looped_qwen38.py:657-666](../looped_qwen38.py)
7. `residual_refine` 模式的逐轮残差门：[looped_qwen38.py:668-672](../looped_qwen38.py)
8. DFlash2 桥接：[looped_qwen38.py:674-679](../looped_qwen38.py)

LoRA 挂载逻辑：

- `_wrap_proj`：[looped_qwen38.py:682-707](../looped_qwen38.py)（把 `nn.Linear` / `nn.QuantizedLinear` 包成 `LoRALinear`）
- `_wrap_layer_lora`：[looped_qwen38.py:709-751](../looped_qwen38.py)
  - 线性注意力层挂 `in_proj_qkv / in_proj_b / in_proj_a / out_proj` 等
  - 全注意力层挂 `q/k/v/o_proj`
  - MLP 挂 `up_proj / down_proj`
  - `out_only` 模式只挂 `out_proj` / `down_proj`

---

## 5. 前向主循环

### 5.1 `forward`（带缓存 / 常规路径）

定义：[looped_qwen38.py:1141-1296](../looped_qwen38.py)

1. `T` 的确定与 `max_passes` 校验：[looped_qwen38.py:1159-1161](../looped_qwen38.py)
2. **`cache_prelude=True` 且无缓存时**，走"冻结主干一次、后续从 `(anchor, s0)` 续跑"的分支：[looped_qwen38.py:1165-1187](../looped_qwen38.py)
3. 缓存切分为 prelude / 每轮 core / coda：[looped_qwen38.py:1191-1194](../looped_qwen38.py)，切分函数 `_split_cache` 在 [looped_qwen38.py:796-811](../looped_qwen38.py)
4. 前段：[looped_qwen38.py:1205-1213](../looped_qwen38.py)；训练且 `cut_frozen` 时 `stop_gradient`，得到 `anchor`：[looped_qwen38.py:1214-1216](../looped_qwen38.py)
5. **核心层循环** `for p in range(T)`：[looped_qwen38.py:1220-1255](../looped_qwen38.py)
   - `p == 0`：关闭核心 LoRA 跑一遍（[looped_qwen38.py:1228-1237](../looped_qwen38.py)），形状即 `m_0`
   - `p >= 1`：调用 `_run_core_pass`，传入 `p_idx = p-1`、`rem_idx = T-1-p`（[looped_qwen38.py:1242-1253](../looped_qwen38.py)）
6. 尾段：[looped_qwen38.py:1257](../looped_qwen38.py) 打开 coda LoRA，深监督时分轮跑 `_head`（[looped_qwen38.py:1258-1279](../looped_qwen38.py)），否则先做 LoopCD 再跑一次 `_head`（[looped_qwen38.py:1280-1289](../looped_qwen38.py)）
7. 输出打包：[looped_qwen38.py:1291-1296](../looped_qwen38.py)（`return_core` / `return_hidden` / `capture_layers`）

### 5.2 `_run_core_pass`（第 p 轮内部）

定义：[looped_qwen38.py:1085-1139](../looped_qwen38.py)

- 按模式决定入口状态：`gated_workspace` 用 `workspace_entry`，`anchor_reset` 用 `anchor`，`residual_refine` 用 `m_prev`：[looped_qwen38.py:1101-1111](../looped_qwen38.py)
- 逐层执行，`ckpt=True` 时逐层 `checkpoint_module`：[looped_qwen38.py:1115-1124](../looped_qwen38.py)
- DFlash2 特征捕获：[looped_qwen38.py:1126-1129](../looped_qwen38.py)
- `residual_refine` 的残差门：[looped_qwen38.py:1131-1138](../looped_qwen38.py)

### 5.3 训练用的分步接口

- `compute_stem`：[looped_qwen38.py:902-946](../looped_qwen38.py)。把"embed + 前段 + 第 0 轮核心"这 100% 冻结的部分跑一次并 `stop_gradient`，返回 `(anchor, s0, captured)`。注意它在临时 `eval()` 下执行（[looped_qwen38.py:914-917](../looped_qwen38.py)），以便走融合 Metal kernel。
- `forward_from_stem`：[looped_qwen38.py:988-1083](../looped_qwen38.py)。从 `(anchor, s0)` 出发只跑 `p=1..T-1` 和尾段，这是训练时真正的计算图主体。
- `head_from_core`：[looped_qwen38.py:948-986](../looped_qwen38.py)。给定核心输出跑尾段 + norm + lm_head，用于生成 `T=1` 参考 logits。
- `chunked_lm_ce_loss`：[looped_qwen38.py:871-900](../looped_qwen38.py)，按 `chunk_size` 分块算 lm_head 交叉熵，避免 24.8 万词表的 logits 占满显存。

---

## 6. LoopCD-Hidden

定义：[looped_qwen38.py:1298-1312](../looped_qwen38.py)

```
h_cd = m_T + ω * (m_T - m_ref)     # ref 取 m_{T-2}（prev）或 m_0（first）
h_cd = rms_match(h_cd, m_T)        # 可选
```

- 生效条件（[looped_qwen38.py:1303-1305](../looped_qwen38.py)）：**不在训练中**、思考模式、`T >= 2`、`ω != 0`
- 参考轮选择：[looped_qwen38.py:1306](../looped_qwen38.py)
- RMS 对齐实现：`_rms_match` 在 [looped_qwen38.py:61-70](../looped_qwen38.py)
- 在 `forward` 中的调用点：[looped_qwen38.py:1282](../looped_qwen38.py)；在 `forward_from_stem` 中：[looped_qwen38.py:1068](../looped_qwen38.py)
- 对 `cache_prelude` 训练路径无影响（深监督分支不走 LoopCD）

---

## 7. 缓存与投机解码

### 7.1 逐轮缓存槽位

- `make_loop_cache`：[looped_qwen38.py:768-774](../looped_qwen38.py)，分配 `prelude + T × core + coda` 个槽位
- `cache_slots`：[looped_qwen38.py:792-794](../looped_qwen38.py)
- `_split_cache`：[looped_qwen38.py:796-811](../looped_qwen38.py)（槽位数不符会直接报错）
- 每层用哪种缓存由 `_new_cache_for` 决定（[looped_qwen38.py:762-766](../looped_qwen38.py)）：线性注意力层用 `ArraysCache(size=2)`，全注意力层用 `KVCache`

### 7.2 缓存快照 / 回滚（投机解码必需）

- `snapshot_cache`：[speculative.py:59-78](../speculative.py)，对 `ArraysCache` / `QSACache` / `KVCache` 分别只记录引用和整型偏移，O(1)
- `restore_cache`：[speculative.py:80-125](../speculative.py)，支持向后回滚、拒绝向前滚动、`offset==0` 时完全重置
- `clone_cache`：[speculative.py:127-168](../speculative.py)，做非别名深拷贝，用于前缀缓存分支

### 7.3 MTP（原生多头预测）

- 权重提取：[speculative.py:190-234](../speculative.py)（`extract_mtp_weights`），RMSNorm 偏移修正在 [speculative.py:176-189](../speculative.py)
- MTP 头封装：[speculative.py:235-278](../speculative.py)（`Qwen38MTPHead`），LoRA 包装在 [speculative.py:257-278](../speculative.py)
- 挂载：[speculative.py:543-612](../speculative.py)（`attach_mtp`）
- 前向：[looped_qwen38.py:1358-1383](../looped_qwen38.py)（`mtp_forward`），拼接顺序为 `[embedding, hidden]`（[looped_qwen38.py:1377-1378](../looped_qwen38.py)）
- 草稿生成：[speculative.py:650-703](../speculative.py)（`_draft_with_mtp`），多步链式草稿在 [speculative.py:691-701](../speculative.py)，每步后 `restore_cache` 回滚
- 流式生成：[speculative.py:705-935](../speculative.py)（`mtp_speculative_stream`）；一次性生成：[speculative.py:937-952](../speculative.py)
- 统计：[speculative.py:613-630](../speculative.py)（接受率、每目标前向 token 数）

### 7.4 DFlash2（块扩散投机）

- `DFlashTargetAdapter`：[speculative.py:953-1010](../speculative.py)，`forward_with_taps` 暴露目标层特征
- 块并行验证：[speculative.py:1011](../speculative.py)（`dflash_speculative_generate`）
- 目标层默认值 `(5, 19, 33, 47, 61)`：[looped_qwen38.py:47](../looped_qwen38.py)

---

## 8. 训练脚本：`train_loop.py`

### 8.1 损失组成

- `pass_weights`：[train_loop.py:61-77](../train_loop.py)，各轮的深监督权重（末轮权重最大）
- `extract_topk_teacher`：[train_loop.py:254-270](../train_loop.py)，把教师 logits 压成 top-k 索引 + log 概率，立即释放全词表张量
- `sparse_kl_div`：[train_loop.py:271-287](../train_loop.py)，`KL(teacher_topK || student)`，并补算尾部概率质量
- `chunked_sparse_kl_loss`：[train_loop.py:288-366](../train_loop.py)，按 64 token 分块算，避免 248k 词表爆显存
- `build_step_loss`：[train_loop.py:372-507](../train_loop.py)
  - 保持步骤（`is_ret`）：只算 KL + 可选 DFlash tap 损失（[train_loop.py:392-424](../train_loop.py)）
  - 监督步骤：在 lm_head **之前**切出目标位置（[train_loop.py:431-433](../train_loop.py)），再算 CE / KL / MTP
- DFlash tap 有效层过滤：[train_loop.py:367-370](../train_loop.py)

### 8.2 训练主循环

- `main` 参数解析：[train_loop.py:528-569](../train_loop.py)（`--lam-kl 0.1`、`--lam-mtp 0.15`、`--lam-dflash 0.02`、`--ret-frac 0.25`、`--t2-prob 0.45` 等）
- 优化器分组（门控 / LoRA × 是否权重衰减）：[train_loop.py:659-667](../train_loop.py)
- 恢复训练（模型 + AdamW 状态 + 随机数状态）：[train_loop.py:700-723](../train_loop.py)
- 主循环：[train_loop.py:724](../train_loop.py)
  - 每步采样 `T`：由 `sample_depth`（[train_loop.py:517-526](../train_loop.py)）在 `{2,3,4}` 间按 `t2_prob` 采样，调用点 [train_loop.py:740](../train_loop.py)
  - 保持 / 监督混合：[train_loop.py:745-772](../train_loop.py)
  - 梯度累积、日志：[train_loop.py:724-957](../train_loop.py)
  - checkpoint 保存：[train_loop.py:958-960](../train_loop.py)；恢复状态写入：[train_loop.py:983](../train_loop.py)
- 学习率调度：`lr_at` 在 [train_loop.py:508-515](../train_loop.py)（5% 预热 + 余弦）

### 8.3 MTP / DFlash 校准

- [train_drafter.py:45-94](../train_drafter.py)：把最后一个全注意力层的权重暖启动到 MTP 头
- [train_drafter.py:95-141](../train_drafter.py)：导出合并后的 `model-mtp.safetensors`
- [train_drafter.py:142](../train_drafter.py)：`main`，支持 `--mode mtp` 与 `--mode dflash_bridge`

---

## 9. 三个运行时

同一套循环数学实现三遍，改动语义时必须三处同步并做一致性校验。

### 9.1 MLX Python（参考实现）

本文第 3–7 节全部是这一份。GatedDeltaNet 的分块 WY 扫描（训练用）在：

- [looped_qwen38.py:73-113](../looped_qwen38.py)：`_solve_unit_tril_batched`，用 2×2 分块递归求 `(I+L)^{-1}`
- [looped_qwen38.py:114-154](../looped_qwen38.py)：`_make_checkpointed_delta_scan`
- [looped_qwen38.py:162-213](../looped_qwen38.py)：`_run_wy_chunked_from_logg`
- [looped_qwen38.py:214-274](../looped_qwen38.py)：`install_chunked_gated_delta_training`，monkey-patch 替换 `gated_delta_ops` / `gated_delta_update`

### 9.2 vLLM 插件

- 注册入口：[vllm_looped_qwen38/vllm_looped_qwen38/__init__.py:5-37](../vllm_looped_qwen38/vllm_looped_qwen38/__init__.py)，按条件注册 `qwen3_5` 与 `qwen4_exp` 四个架构
- 运行时配置：[modeling_looped_qwen3_5.py:106-132](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)（`LoopedRuntimeConfig`）
- 环境变量解析：[modeling_looped_qwen3_5.py:145-159](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)（`VLLM_LOOPED_*`）
- 适配器下载 / 解析：[modeling_looped_qwen3_5.py:160-207](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)；配置解析：[modeling_looped_qwen3_5.py:208-331](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)；从 `ckpt.json` 热刷新：[modeling_looped_qwen3_5.py:332-431](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)
- 层共享（避免复制骨干权重）：[modeling_looped_qwen3_5.py:432-464](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)
- LoopCD 缓冲区校验与同步：[modeling_looped_qwen3_5.py:465-508](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)
- LoRA 规划与挂载：[modeling_looped_qwen3_5.py:509-674](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)
- 模型主体与适配器加载：[modeling_looped_qwen3_5.py:675-932](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)
  - `_zero_all_adapters`：[modeling_looped_qwen3_5.py:729-739](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)
  - `load_loop_adapters`：[modeling_looped_qwen3_5.py:740-910](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)（两阶段原子替换，保持 CUDA Graph 的 `data_ptr()`）
  - `set_loop_cd_omega` / `set_loop_cd_thinking`：[modeling_looped_qwen3_5.py:912-932](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)
- **前向主循环**：[modeling_looped_qwen3_5.py:933-1058](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)
  - 前段：[modeling_looped_qwen3_5.py:955-962](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)
  - 第 0 轮核心（无 LoRA、无 mixer）：[modeling_looped_qwen3_5.py:964-973](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)
  - 额外轮次（逐轮 workspace entry + mixer + 层 + 可选 Riccati 阻尼）：[modeling_looped_qwen3_5.py:978-1003](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)
  - LoopCD-Hidden 与 thinking mask 计算：[modeling_looped_qwen3_5.py:1005-1045](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)
  - 尾段：[modeling_looped_qwen3_5.py:1047-1058](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)
- `ForCausalLM` / `ForConditionalGeneration`：[modeling_looped_qwen3_5.py:1061-1158](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py) / [modeling_looped_qwen3_5.py:1159](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py)
- 层实现：`layers.py`
  - `_clamp_slot`：[layers.py:22-28](../vllm_looped_qwen38/vllm_looped_qwen38/layers.py)
  - `rms_match` / `rms_per_stream`：[layers.py:60-71](../vllm_looped_qwen38/vllm_looped_qwen38/layers.py)
  - 前置折叠的 `WorkspaceEntry` / `CrossPassMixer`：[layers.py:249-395](../vllm_looped_qwen38/vllm_looped_qwen38/layers.py)
  - `SlicedLoRALinear`：[layers.py:427-633](../vllm_looped_qwen38/vllm_looped_qwen38/layers.py)（支持分片校验、零化、更新、折叠）
  - `fold_lora_pair`：[layers.py:634-670](../vllm_looped_qwen38/vllm_looped_qwen38/layers.py)
  - `zero_loop_modules`：[layers.py:671](../vllm_looped_qwen38/vllm_looped_qwen38/layers.py)
- 可选守卫：`loop_guards.py`（离群通道保护 [loop_guards.py:248-326](../vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py)、Riccati 阻尼 [loop_guards.py:359-458](../vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py)、EchoLock 早停 [loop_guards.py:459-577](../vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py)）
- Worker RPC：[worker_ext.py:12-39](../vllm_looped_qwen38/vllm_looped_qwen38/worker_ext.py)（`reload_loop_adapters` / `set_loop_cd_omega` / `set_loop_cd_thinking`）

### 9.3 `mlx-serve` Zig 插件

- 模型接管规则：[plugins/looped_qwen38/config.zig:14-22](../plugins/looped_qwen38/config.zig)（`looped_qwen38` 类型直接接管；普通 `qwen3_5` 仅在存在 `loop_adapter.safetensors` 或配置含 `"looped_qwen"` 时接管）
- 循环参数结构体：[plugins/looped_qwen38/config.zig:27-38](../plugins/looped_qwen38/config.zig)（`num_passes=2`、`core_start=24`、`core_end=40`、`loop_cd_ref_pass` 为 1 基，注释在 [plugins/looped_qwen38/config.zig:35](../plugins/looped_qwen38/config.zig)）
- 槽位映射：[plugins/looped_qwen38/config.zig:73-82](../plugins/looped_qwen38/config.zig)（`physLayer`，把逻辑缓存槽位映射回真实层号）
- 槽位总数：[plugins/looped_qwen38/config.zig:89-93](../plugins/looped_qwen38/config.zig)（`cacheLayers`，`prelude + T × core + coda`）
- `num_passes` 环境变量覆盖：[plugins/looped_qwen38/config.zig:286](../plugins/looped_qwen38/config.zig)；`omega` 默认规则（`T>=3` 时 0.15）：[plugins/looped_qwen38/config.zig:288](../plugins/looped_qwen38/config.zig)
- 参数合法性：[plugins/looped_qwen38/config.zig:295-305](../plugins/looped_qwen38/config.zig)；本地 `model-settings.json` 的 `loopcd` 覆盖：[plugins/looped_qwen38/config.zig:316-330](../plugins/looped_qwen38/config.zig)
- 图结构定义：
  - `Mtp` / `Head` 相关：[plugins/looped_qwen38/mtp.zig](../plugins/looped_qwen38/mtp.zig)
  - `plugin.zig` 里的层类型：[TableEmbed](../plugins/looped_qwen38/plugin.zig)、[RmsNorm](../plugins/looped_qwen38/plugin.zig)、[GatedAttention](../plugins/looped_qwen38/plugin.zig)、[GatedMlp](../plugins/looped_qwen38/plugin.zig)、[LmHead](../plugins/looped_qwen38/plugin.zig)、[DenseLayer](../plugins/looped_qwen38/plugin.zig)、[WorkspacePass](../plugins/looped_qwen38/plugin.zig)、[WorkspaceEntry](../plugins/looped_qwen38/plugin.zig)、[CrossPassMixer](../plugins/looped_qwen38/plugin.zig)
- **循环主体 `LoopedDense`**：[plugins/looped_qwen38/plugin.zig:707-875](../plugins/looped_qwen38/plugin.zig)
  - `applyLoopCd`：[plugins/looped_qwen38/plugin.zig:729-745](../plugins/looped_qwen38/plugin.zig)
  - `runLayer`：[plugins/looped_qwen38/plugin.zig:746-775](../plugins/looped_qwen38/plugin.zig)（含 `RmsNorm` 折叠与跨层 norm 传递）
  - `forward`：[plugins/looped_qwen38/plugin.zig:777-874](../plugins/looped_qwen38/plugin.zig)
    - 缓存槽位总数 `total_slots`：[plugins/looped_qwen38/plugin.zig:787](../plugins/looped_qwen38/plugin.zig)
    - 前段：[plugins/looped_qwen38/plugin.zig:792-796](../plugins/looped_qwen38/plugin.zig)（`anchor` 在 [plugins/looped_qwen38/plugin.zig:797](../plugins/looped_qwen38/plugin.zig)）
    - 第 0 轮核心：[plugins/looped_qwen38/plugin.zig:800-804](../plugins/looped_qwen38/plugin.zig)
    - 额外轮次（workspace entry → 逐层 mixer + 层 → 记录 `loop_cd` 参考轮）：[plugins/looped_qwen38/plugin.zig:806-841](../plugins/looped_qwen38/plugin.zig)
    - LoopCD：[plugins/looped_qwen38/plugin.zig:842-853](../plugins/looped_qwen38/plugin.zig)
    - 尾段：[plugins/looped_qwen38/plugin.zig:855-859](../plugins/looped_qwen38/plugin.zig)
    - 最终 norm、Hadamard 旋转、lm_head：[plugins/looped_qwen38/plugin.zig:861-872](../plugins/looped_qwen38/plugin.zig)
- C ABI 导出：[plugins/looped_qwen38/plugin.zig:1622-1719](../plugins/looped_qwen38/plugin.zig)（`load` / `forward` / `trunkWeight` / head 系列回调）
- 旧 fork 式移植（文档已不引用）：[patches/mlx-serve-looped-qwen38/](../patches/mlx-serve-looped-qwen38/)

---

## 10. 连接脚本

- [scripts/export_mlx_serve_pack.py](../scripts/export_mlx_serve_pack.py)——构建零拷贝软链接 pack
  - `write_pack_file`：[scripts/export_mlx_serve_pack.py:37-47](../scripts/export_mlx_serve_pack.py)（绝不顺着软链接写进基础模型）
  - `check_out_dir`：[scripts/export_mlx_serve_pack.py:48-61](../scripts/export_mlx_serve_pack.py)（拒绝与基础模型目录重叠）
  - `remove_base_links`：[scripts/export_mlx_serve_pack.py:62-81](../scripts/export_mlx_serve_pack.py)
  - 基础模型探测 / 下载：[scripts/export_mlx_serve_pack.py:99-285](../scripts/export_mlx_serve_pack.py)
  - `main`：[scripts/export_mlx_serve_pack.py:286](../scripts/export_mlx_serve_pack.py)
- [scripts/run_mlx.py](../scripts/run_mlx.py)——纯 Python 运行器
  - 适配器变体表（`v3.1/ckpt_200`）：[scripts/run_mlx.py:28](../scripts/run_mlx.py)
  - `_resolve_adapter`：[scripts/run_mlx.py:33-45](../scripts/run_mlx.py)
  - 用 `LoopConfig.from_metadata` 加载配置：[scripts/run_mlx.py:110-124](../scripts/run_mlx.py)
- [scripts/serve_loop.py](../scripts/serve_loop.py)——OpenAI 兼容服务
  - `ServedLoop`（替换缓存构造）：[scripts/serve_loop.py:43-47](../scripts/serve_loop.py)
  - 模型 ID 生成：[scripts/serve_loop.py:48-56](../scripts/serve_loop.py)
  - 固定深度模型封装：[scripts/serve_loop.py:57-126](../scripts/serve_loop.py)
  - MTP 非流式处理：[scripts/serve_loop.py:213-295](../scripts/serve_loop.py)
  - `main`：[scripts/serve_loop.py:314](../scripts/serve_loop.py)
- 一致性校验：[scripts/verify_mlx_serve_parity.py](../scripts/verify_mlx_serve_parity.py)、[scripts/verify_vllm_parity.py](../scripts/verify_vllm_parity.py)

---

## 11. Flash-Next（`qwen4_exp`）分支

`Qwen3.8-Flash-Next` 是 125B-A6B MoE，循环结构相同但组件不同：

- 基础模型与组件：[qwen4_exp_mlx.py](../qwen4_exp_mlx.py)（[GroupedRMSNorm](../qwen4_exp_mlx.py)、[GatedDeltaNet](../qwen4_exp_mlx.py)、[QSAIndexer](../qwen4_exp_mlx.py)、[DecoderLayer](../qwen4_exp_mlx.py)、[Qwen4ExpMTP](../qwen4_exp_mlx.py)）
- 循环封装：[looped_qwen38_flash.py](../looped_qwen38_flash.py)
  - `FlashLoopConfig`：[looped_qwen38_flash.py:48-120](../looped_qwen38_flash.py)
  - `LoRAPair`（成对 LoRA）：[looped_qwen38_flash.py:121-203](../looped_qwen38_flash.py)
  - Hyper-Connection 组件：[HCWorkspaceEntry](../looped_qwen38_flash.py)、[HCCrossPassMixer](../looped_qwen38_flash.py)
- PyTorch 侧：[vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py)

---

## 12. 阅读顺序建议

1. `LoopConfig`（§2）→ 搞清参数含义
2. `forward` + `_run_core_pass`（§5.1、§5.2）→ 搞清控制流
3. `WorkspaceEntry` + `CrossPassMixer` + `LoRALinear`（§3）→ 搞清每一轮到底改了什么
4. `_apply_loop_cd`（§6）→ 搞清推理期唯一"额外"的行为
5. 再看 `forward_from_stem` 与 `train_loop.py`（§5.3、§8）→ 搞清训练与推理的差异
6. 最后对照 vLLM / Zig 两份实现（§9）→ 改语义时确认三处一致
