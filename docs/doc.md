
# SnapKV 代码实现与张量形状解析

本文结合 `docs/method.md` 中对 SnapKV 方法的描述，从代码角度分析其如何在 LLaMA 上实现 KV cache 压缩，重点说明关键张量的形状变化。

涉及文件：
- `snapkv/monkeypatch/snapkv_utils.py`
- `snapkv/monkeypatch/llama_hijack_4_37.py`
- `snapkv/monkeypatch/monkeypatch.py`

## 1. 核心算法类：SnapKVCluster（snapkv_utils.py）

### 1.1 输入与形状约定

在 `SnapKVCluster.update_kv` 中，输入的张量形状为：
- `query_states`: `(B, H, L, D)`
- `key_states`: `(B, H, L, D)`
- `value_states`: `(B, H, L, D)`

其中：
- `B`：batch size
- `H`：注意力头数（已由 `repeat_kv` 展开到 full heads）
- `L`：当前层看到的序列长度（prompt 长度或 prompt+部分生成长度）
- `D`：每个 head 的维度

`window_size` (`W`) 表示论文中的 observation window 长度；`max_capacity_prompt` (`M`) 表示压缩后 prompt 最多保留的 token 数。

### 1.2 Prefix / Observation Window 划分与注意力投票

当 `L < M` 时，说明 prompt 还未超过容量限制，函数直接返回原始 `key_states, value_states`（不压缩）。

当 `L >= M` 时，进入压缩逻辑：

1. 取末尾 `W` 个 token 的 Query，作为 observation window：
   - `query_obs = query_states[..., -W:, :]`，形状 `(B, H, W, D)`
2. 与所有 Key 做注意力：
   - `attn_weights = query_obs @ key_states.transpose(2, 3) / sqrt(D)`
   - 形状 `(B, H, W, L)`
3. 对最后 `W × W` 的块加上下三角 mask，保证因果性，mask 形状：
   - 原始 `mask`: `(W, W)` → 扩展后 `(1, 1, W, W)`，只加到 `attn_weights[:, :, -W:, -W:]`
4. softmax 后的注意力权重仍为 `(B, H, W, L)`，然后对 prefix 部分（前 `L - W` 个位置）在 observation window 维度上求和：
   - `attn_weights_sum = attn_weights[:, :, -W:, : -W].sum(dim=-2)`
   - 形状 `(B, H, L - W)`
   - 这一步对应论文中“用 observation window 的注意力模式对 prefix token 进行投票（重要性打分）”。

### 1.3 1D 池化与 Top‑K 选择

为避免只选到孤立 token，代码使用 1D pooling：
- `attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size=kernel_size, padding=kernel_size//2, stride=1)`
- 形状仍为 `(B, H, L - W)`

然后在 prefix 维度上做 Top‑K：
- `indices = attn_cache.topk(M - W, dim=-1).indices` → `(B, H, M - W)`
- 扩展为 gather 所需形状：
  - `indices_expanded = indices.unsqueeze(-1).expand(-1, -1, -1, D)` → `(B, H, M - W, D)`

利用这些 index 从 prefix 部分的 K/V 里抽取重要位置：
- `k_past = key_states[:, :, :-W, :]` → `(B, H, L - W, D)`
- `k_past_compress = k_past.gather(dim=2, index=indices_expanded)` → `(B, H, M - W, D)`
- `v_past_compress` 同理为 `(B, H, M - W, D)`

再取 observation window 的原始 K/V：
- `k_cur = key_states[:, :, -W:, :]` → `(B, H, W, D)`
- `v_cur = value_states[:, :, -W:, :]` → `(B, H, W, D)`

最后在序列维拼接：
- `key_states_new = cat([k_past_compress, k_cur], dim=2)` → `(B, H, M, D)`
- `value_states_new = cat([v_past_compress, v_cur], dim=2)` → `(B, H, M, D)`

这正对应 `docs/method.md` 中所说的：
- 压缩后的 prompt KV = “从 prefix 中挑出的重要位置 + observation window 全部 KVs”；
- 压缩后长度固定为 `M`，不再随着原始 prompt 长度线性增长。

### 1.4 init_snapkv：从模型 config 注入参数

`init_snapkv(self)` 把 SnapKV 的超参数挂在注意力层上：
- 若 `self.config` 中不存在对应字段，就填默认值：
  - `window_size`（默认 32）
  - `max_capacity_prompt`（默认 2048）
  - `kernel_size`（默认 5）
  - `pooling`（`avgpool` 或 `maxpool`）
- 然后创建 `self.kv_cluster = SnapKVCluster(...)`

这与论文中的“无需微调、通过少量超参数控制压缩行为”的设定一致。

## 2. LLaMA 前向传播改写（llama_hijack_4_37.py）

### 2.1 原始形状与 FlashAttention2 要求

在 `llama_flash_attn2_forward` 中，输入 `hidden_states` 形状为：
- `hidden_states`: `(B, L_q, D_model)`

经过投影：
- `query_states = self.q_proj(hidden_states)` → `(B, L_q, H * D)`
- `key_states = self.k_proj(hidden_states)` → `(B, L_q, H_kv * D)`
- `value_states = self.v_proj(hidden_states)` → `(B, L_q, H_kv * D)`

reshape + 转置后：
- `query_states.view(B, L_q, H, D).transpose(1, 2)` → `(B, H, L_q, D)`
- `key_states.view(B, L_q, H_kv, D).transpose(1, 2)` → `(B, H_kv, L_q, D)`
- `value_states` 同上。

然后通过 `repeat_kv` 展开到 full heads：
- `key_states = repeat_kv(key_states, self.num_key_value_groups)` → `(B, H, L_q, D)`
- `value_states = repeat_kv(value_states, self.num_key_value_groups)` → `(B, H, L_q, D)`

此时，传入 `SnapKVCluster.update_kv` 的 `key_states / value_states / query_states` 都是 `(B, H, L, D)` 形式，和上一节分析完全一致。

### 2.2 kv_seq_len 与 RoPE 位置编码

`kv_seq_len` 表示该层在 RoPE 中要使用的序列长度：
- 初始为当前 token 的长度 `L_q`；
- 若存在 `past_key_value`，则累加历史长度（通过 `Cache.get_usable_length` 或自定义的 `self.kv_seq_len`）。

`cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)` 的输出形状：
- `cos, sin`: `(1, 1, kv_seq_len, D)`（与 HF 4.37 实现一致）

`apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)` 保持
- `query_states / key_states` 的形状为 `(B, H, L_q, D)`。

### 2.3 与 Cache 交互：何时调用 SnapKVCluster

在有缓存的解码阶段：

```python
if past_key_value is not None:
    cache_kwargs = {"sin": sin, "cos": cos}
    if key_states.shape[-2] == kv_seq_len:
        # 触发 SnapKV 压缩
        self.kv_seq_len = kv_seq_len
        key_states_compress, value_states_compress = self.kv_cluster.update_kv(
            key_states, query_states, value_states, attention_mask, self.num_key_value_groups
        )
        past_key_value.update(key_states_compress, value_states_compress, self.layer_idx, cache_kwargs)
    else:
        self.kv_seq_len += q_len
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
```

关键点：
- 当 `key_states.shape[-2] == kv_seq_len` 时，说明当前 `key_states` 覆盖了需要压缩的完整 prompt 段，这时调用 `kv_cluster.update_kv`。
- 得到的 `key_states_compress / value_states_compress` 形状为 `(B, H, M, D)`，被写入缓存。
- 后续 decode 步骤，只在 compressed KV 上持续追加新的 token，`self.kv_seq_len` 则记录已处理的“逻辑长度”（原始 prompt + 生成），用于对齐 position_ids 与输入切分。

随后，为适配 FlashAttention2 的实现，代码再把 `(B, H, L, D)` 转成 `(B, L, H, D)` 形式：
- `query_states = query_states.transpose(1, 2)` 等操作。

输出阶段：
- `attn_output` 从 `(B, L_q, H, D)` reshape 为 `(B, L_q, D_model)`。

### 2.4 prepare_inputs_for_generation_llama：逻辑长度对齐

`prepare_inputs_for_generation_llama` 负责在生成循环中裁剪 `input_ids`、构造 `position_ids`。

关键改动：
- 当 `past_key_values` 不是 `Cache` 而是 tuple 时，原始 HF 通过 `past_key_values[0][0].shape[2]` 推断缓存长度；SnapKV 改为：

```python
cache_length = past_length = self.model.layers[0].self_attn.kv_seq_len
```

这样，即使 KV 在物理上被压缩到长度 `M`，逻辑上的“已处理 token 数”仍然是原始的 `kv_seq_len`，从而：
- `input_ids` 只包含“尚未处理”的新 token；
- `position_ids` 与原始序列位置保持一致；
- 与 `docs/method.md` 中“压缩只作用于 KV 存储，不改变模型对位置的感知”相符。

## 3. 全局挂钩：monkeypatch.py

`snapkv/monkeypatch/monkeypatch.py` 提供三个入口：
- `replace_llama()`
- `replace_mistral()`
- `replace_mixtral()`

以 `replace_llama()` 为例：
- 检查 `transformers` 版本是否是 4.37（否则给出 warning）；
- 将：
  - `LlamaForCausalLM.prepare_inputs_for_generation` 替换为自定义的 `prepare_inputs_for_generation_llama_4_37`；
  - `LlamaFlashAttention2.forward` 替换为自定义的 `llama_flash_attn2_forward_4_37`。

调用示例（也写在 `README.md` 中）：

```python
from snapkv.monkeypatch.monkeypatch import replace_llama
replace_llama()
```

之后，再从 `transformers` 加载 LLaMA 模型时，注意力前向与 KV 管理自动切换为带 SnapKV 压缩的版本，无需改动下游推理代码。

## 4. 与论文方法的对应关系小结

结合 `docs/method.md` 可以看到：
- 论文中的 **Observation Window** → 代码里的 `window_size` 与 `query_states[..., -W:, :]`；
- 论文中的 **投票 / hit rate 分析** → 代码中 `attn_weights_sum` 与 1D 池化 + `topk`；
- 论文中的 **“保留重要 prefix KVs + 完整 observation window”** → 代码中的 `k_past_compress` / `k_cur` 拼接；
- 论文中的 **“压缩后 prompt KV 大小固定”** → 代码中的 `max_capacity_prompt` 与最终 `(B, H, M, D)` 形状；
- 论文中的 **“不改变模型对 token 位置的感知”** → 代码中的 `kv_seq_len` 与自定义 `prepare_inputs_for_generation_llama`。

总体上，SnapKV 在代码层面的实现非常贴合论文方法：通过一次性对 prompt KV 做基于观察窗口的 top‑k 压缩，将长上下文的 KV 存储与计算成本从“随长度线性增长”变为“上界固定”，同时保持模型在位置编码和解码逻辑上的一致性。
