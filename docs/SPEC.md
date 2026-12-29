# `Hy4.1-flash` (`Preyazz/Hy4.1-flash-NVFP4-EngramFP8`) — Clean-Room C++/CUDA SM120 Engineering Specification (`SPEC.md`)

> **Status**: Complete, zero-guesswork specification audited directly against canonical `vllm/vllm-openai:hy41-flash` Python/Triton/CUDA source code and all 15 checkpoint safetensors headers (`254,172` tensors, `164,636,190,356` bytes = `153.3294 GiB`).
> **Target Hardware**: Dual-socket x86_64 Linux host (128C/256T, `251 GiB` DDR5 RAM / `232 GiB` available) + `2× NVIDIA RTX 6000D` (`SM120`, `85,651 MiB = 83.6436 GiB` VRAM each, PCIe Gen5 ×16 on NUMA 0; **GPU 0 BAR1 = 128 GiB / ECC On**, **GPU 1 BAR1 = 256 MiB / ECC Off**).
> **Canonical Sources Audited**:
> - Checkpoint: `/path/to/Hy4.1-flash-NVFP4-EngramFP8/{config.json,hf_quant_config.json,generation_config.json,tokenizer_config.json,tokenizer.json,chat_template.jinja,model.safetensors.index.json,*.safetensors}`
> - vLLM image (`vllm/vllm-openai:hy41-flash`): `vllm/models/hy_v4_flash/{configs.py,dfly_config.py,common/{model.py,engram.py,engram_ops.py,indexpool_cache.py},nvidia/{model.py,attention.py,swa.py,sm120.py,compressed_indexer.py,indexpool_ops.py,indexpool_prepare.py,moe.py}}`, `vllm/models/hy_v4/{dfly_config.py,weight_utils.py,common/{mrope.py,dfly_inputs.py,dfly_speculator.py,dfly_target_reuse.py},nvidia/{model.py,attention.py,hc.py,triton_ihc.py,moe.py,dfly.py,flashmla_sparse.py}}`, `vllm/model_executor/layers/quantization/{modelopt.py,utils/nvfp4_emulation_utils.py}`, `vllm/model_executor/layers/fused_moe/{layer.py,runner/moe_runner.py,router/{grouped_topk_router.py,gate_linear.py}}`, `vllm/models/deepseek_v32/common/kernels.py`, `flashinfer/data/include/flashinfer/attention/sparse_mla_sm120/model/kv_cache_traits.cuh`.

---

## 0. Executive Summary — Critical Architectural Surprises & `TVD=0` Gotchas

Before writing a single line of C++/CUDA, every implementer MUST internalize these **12 non-obvious facts** verified directly in the checkpoint and canonical code:

1. **4-Stream Independent Hyper-Connections (`enable_ihc=true, hc_mult=4, hc_magnitude=2.0, hc_eps=1e-6`)**: The backbone does **NOT** use a single `[T, 3072]` residual stream! After `embed_tokens`, layer 0 broadcasts `x` to `[T, 4, 3072]`. Every attention and MLP sub-block is wrapped in `HYV4HCPreLayer` (RMS-normed `[4*3072] → 8` FP32 projection + sigmoid pre/post gates) and `HYV4HCPostLayer` (`post[c] * subblock_out + residual[c]`), and `model.hc_head` merges the 4 streams back to `[T, 3072]` right before `model.norm`.
2. **Sandwich Norm (`sandwich_norm=true`)**: Every attention `o_proj` is followed by `post_proj_norm` (`RMSNorm [3072]`), Dense Layer 0 MLP is followed by `post_fc2_norm` (`RMSNorm [3072]`), and all 41 MoE MLPs are followed by `combine_output_norm` (`RMSNorm [3072]`) — **all BEFORE the iHC post-scatter residual add**.
3. **Elementwise Gated MLA (`gated_mla=true, gating_type="elementwise"`)**: Every MLA layer (all 42 backbone layers AND all 5 DFly layers) projects the pre-attention normalized hidden state through `linear_gate` (`[H * 256, 3072]`) and multiplies `attn_out *= sigmoid(linear_gate(x))` **before** `o_proj`.
4. **Asymmetric Attention Geometry & Dual RoPE Thetas**:
   - **30 SWA layers** (`sliding_window=512`): **`64` heads**, `rope_theta = 10,000`, NO compressed indexer.
   - **12 IndexPool Sparse MLA layers**: **`32` heads**, `rope_theta = 10,000,000`, WITH gated `compressed_indexer`.
5. **Interleaved RoPE (`is_neox_style=false`) on Last 64 Dims**: Both main MLA (`q_pe`, `k_pe` in dims `[192:256]`) and IndexPool (`q_idx`, `k_idx` in dims `[64:128]`) rotate adjacent pairs `(2i, 2i+1)` — **NOT** split-half NeoX! For pure text, all 3 M-RoPE axes (`mrope_section=[12,10,10]`, `mrope_interleaved=true`) carry identical token position `p`, reducing to standard 1D interleaved RoPE.
6. **IndexPool Compressed Indexer Uses Gated Softmax-4 Pooling + 128-pt FWHT + Power-of-2 FP8 + ReLU MQA Scoring**: Keys are grouped by `ratio=4` with FP32 gated softmax pooling + `intra_group_ape [4, 128]`, rotated at group-start position `4*g`, transformed by an orthogonal 128-point Fast Walsh-Hadamard Transform (`1/sqrt(128)`), quantized to FP8 E4M3 with power-of-2 FP32 scale (`132 B/group` on SM120), scored via `ReLU(q·k)` across 16 heads, and top-`511` complete groups (`<= 2044` tokens) are expanded + the current partial group (`4*floor(p/4)..p`, `1..4` tokens) is appended (`2048` slots total). There is **no** extra local-window union.
7. **FP8 Engram Has NO Depthwise Conv & Uses `FLT_EPSILON` (`1.1920929e-7`), NOT `1e-5`**:
   - Config lists 1-based `engram_layer_ids = [2, 12, 22, 32]`, which attach to 0-based decoder layers **`{1, 11, 21, 31}`** (running on the `[T, 4, 3072]` iHC stream *before* `hc_attn_layer.pre`).
   - Canonical token compression table `lookup_table` (`I32[120818]`) is stored directly in the safetensors checkpoint (NOT computed from tokenizer text!).
   - All RMSNorms inside Engram (`lookup_per_head_norms`, `norm_key`, `norm_query`, `unified_pre_gamma`) use `eps = FLT_EPSILON = 2^-23 ≈ 1.1920928955078125e-7`, NOT `rms_norm_eps = 1e-5`!
8. **LatentMoE (`3072 → 1536 → 512 NVFP4 Experts → 1536 → 3072`) + Clamped SwiGLU (`10.0`) on Routed Experts ONLY**:
   - Router `gate` runs on `[T, 3072]` in **FP32** with `sigmoid + e_score_correction_bias`, `top_k=16`, `renormalize=true`, `routed_scaling_factor=3.998`.
   - Routed experts operate in latent width `1536` (`routed_expert_down_proj` / `routed_expert_up_proj` in BF16) with **clamped SwiGLU**: `silu(min(gate, 10.0)) * clamp(up, -10.0, 10.0)`.
   - Dense Layer 0 MLP and all 41 Shared Experts are **NOT clamped**!
9. **Layer 0 Dense MLP `weight_scale_2` Quirk (Crucial for `vLLM` Oracle Parity!)**:
   - Across all 41 shared experts and all 20,992 routed experts, `gate_proj.weight_scale_2 == up_proj.weight_scale_2` identically (`0` mismatches), and all 512 routed experts per layer share identical `w13_input_scale` and `w2_input_scale`.
   - **EXCEPTION — Layer 0 Dense MLP ONLY**: `model.layers.0.mlp.gate_proj.weight_scale_2 = 0.0003923688782379031` whereas `up_proj.weight_scale_2 = 0.0003618513001129031` (`8.43%` lower). Stock vLLM fuses `gate_proj` + `up_proj` into `gate_up_proj` and takes `max(weight_scale_2)` (`0.00039236888`) for **both** halves without rescaling `up_proj.weight_scale`! Implement separate `weight_scale_2` as canonical, with a compile/runtime parity toggle (`--vllm-l0-max-ws2`) when diffing layer-by-layer activations against stock vLLM!
10. **`lm_head.weight` Disk vs Runtime Dtype**: Stored on disk as `F32 [120832, 3072]` (`1.3828 GiB`). Stock vLLM's `ParallelLMHead` loads it into `BF16` (`0.3457 GiB/GPU` on TP=2) and executes `torch.mm(hidden_bf16, lm_head_bf16.T, out_dtype=torch.float32)` for target (`enable_lm_head_fp32=true`) and `BF16` output for DFly (`dfly_enable_lm_head_fp32=false`).
11. **Selective NVFP4 Scope**: ONLY Dense Layer 0 MLP (`3` linears), 41 Shared Experts (`123` linears), and 41×512 Routed Experts (`62,976` linears) are NVFP4 (`U8` + `F8_E4M3` + `F32` scales). ALL attention projections, router gates, latent down/up projections, compressed indexers, iHC weights, Engram projections, DFly layers, `embed_tokens`, and `lm_head` are unquantized (`BF16`/`FP32`).
12. **DFly2.1 Parallel Mask-Token Block Drafter**: `5` single-stream (NO iHC!) dense MLA layers (`intermediate_size=9216`) that **alias the KV caches and reuse top-k snapshots** of target sparse layers `[25, 29, 33, 37, 41]`, inject anchor hidden states into block slots `{0, 1, 2}` (`fuse012`), fill slots `1..N-1` with `MASK=120009`, compute base logits via shared `lm_head`, and apply sequential low-rank (`rank=128`) `logit_correction` + `confidence_head`.

---

## 1. Model Topology, Exact Dimensions, iHC, RMSNorm & RoPE

### 1.1 Core Text Backbone Hyperparameters (`config.json → text_config`)

| Parameter | Exact Value | Notes |
|---|---|---|
| `model_type` | `"hy_v4_flash"` | Top-level arch `HYV4FlashForConditionalGeneration` (text: `HYV4FlashForCausalLM`; `vit.*` omitted in text-only engine) |
| `vocab_size` | `120832` | `tie_word_embeddings = false`; `lm_head.weight` separate |
| `hidden_size` ($D$) | `3072` | Model default compute dtype: `bfloat16` |
| `num_hidden_layers` ($L$) | `42` | 0-indexed: `0 .. 41` |
| `max_position_embeddings` | `1048576` (`1M`) | Target deployment context: `524,288` (`512K`), fits up to `1M` in VRAM |
| `rms_norm_eps` | `1e-5` | Used by ALL backbone/MLA/Indexer/DFly/iHC RMSNorms (**NOT** Engram — see §4) |
| `enable_ihc` | `true` | `hc_mult = 4`, `hc_magnitude = 2.0`, `hc_eps = 1e-6` |
| `sandwich_norm` | `true` | `dsa_skip_attn_post_norm = false` → post-norm enabled on ALL 42 attn + ALL 42 MLP blocks |
| `first_k_dense_replace` | `1` | Layer `0` is Dense MLP (`intermediate_size = 13824`); Layers `1..41` are LatentMoE |
| `n_routed_experts` / `num_experts_per_tok` | `512` / `16` | `routed_expert_hidden_size = 1536`, `moe_intermediate_size = 1536` |
| `n_shared_experts` | `1` | Shared expert `3072 → 1536 → 3072` (unclamped SwiGLU) |
| `routed_scaling_factor` | `3.998` | `moe_router_use_sigmoid = true`, `moe_router_enable_expert_bias = true`, `norm_topk_prob = true`, `n_group = 1`, `topk_group = 1` |
| `swiglu_limit` | `10.0` | Applied to **routed experts ONLY** (NOT Dense L0, NOT Shared Experts, NOT DFly) |
| `q_lora_rank` / `kv_lora_rank` | `1024` / `512` | Shared across all 42 layers & 5 DFly layers |
| `qk_nope_head_dim` / `qk_rope_head_dim` / `v_head_dim` | `192` / `64` / `256` | `qk_head_dim = 256`; identical for SWA and Sparse MLA |
| `num_attention_heads` (Sparse MLA, 12L) | `32` | `16` local heads/GPU at TP=2 |
| `swa_num_attention_heads` (SWA, 30L) | `64` | `32` local heads/GPU at TP=2 |
| `sliding_window` / `window_size` | `512` / `[511, 0]` | Causal window includes current token + 511 preceding tokens (`512` total) |
| `gated_mla` / `gating_type` | `true` / `"elementwise"` | `linear_gate` projects `3072 → num_heads * 256` |
| `learnable_sink` | `true` | Per-head FP32 scalar added to softmax denominator (`exp(sink_h)`) |
| `use_compressed_indexer` | `true` | `compress_ratio=4`, `num_heads=16`, `head_dim=128`, `group_topk=512`, `candidate_topk=2048`, `index_topk=2048`, `key_pooling="gated"`, `skip_fine_select=true` |
| `engram_layer_ids` (1-based config) | `[2, 12, 22, 32]` | **0-based decoder layer indices `{1, 11, 21, 31}`** |
| `enable_lm_head_fp32` | `true` | Target logits computed in FP32 (`head_dtype="float32"`) |

### 1.2 Exact 42-Layer Topology Map (`0`-Indexed)

Pattern summary (`swa_pattern` in `config.json`): layers `0, 1` are Sparse MLA, followed by 10 blocks of `[3× SWA, 1× Sparse MLA]`:
- **12 IndexPool Sparse MLA layers** (`32` heads, `rope_theta = 10,000,000`, has `compressed_indexer`, full-context KV):
  `{0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}`
  - Note: The last 5 sparse layers **`[25, 29, 33, 37, 41]`** are also the DFly2.1 KV & top-k snapshot source layers!
- **30 SWA MLA layers** (`64` heads, `rope_theta = 10,000`, `window = 512`, `FlashWindowIndexer`, circular KV):
  `{2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20, 22, 23, 24, 26, 27, 28, 30, 31, 32, 34, 35, 36, 38, 39, 40}`
- **Dense MLP layer** (`1` layer): `{0}` (`intermediate_size = 13824`, NVFP4, unclamped SwiGLU, `post_fc2_norm`)
- **LatentMoE layers** (`41` layers): `{1 .. 41}` (`512` NVFP4 routed experts + `1` NVFP4 shared expert, `combine_output_norm`)
- **FP8 Engram layers** (`4` layers, 0-indexed):
  - Layer `1` (Sparse MLA, MoE) — 1-based config ID `2`
  - Layer `11` (SWA, MoE) — 1-based config ID `12`
  - Layer `21` (Sparse MLA, MoE) — 1-based config ID `22`
  - Layer `31` (SWA, MoE) — 1-based config ID `32`

### 1.3 End-to-End Forward Dataflow (Per Token $t$, Hidden Dim $D=3072$, iHC $C=4$)

```mermaid
flowchart TD
    A["input_ids [T] -> embed_tokens -> h0 [T, 3072] BF16"] --> B["Broadcast to 4 iHC streams: R [T, 4, 3072] BF16"]
    B --> C{"For L = 0 .. 41"}
    C --> D{"L in {1, 11, 21, 31}?"}
    D -- Yes --> E["FlashEngram(R, hashes[L]) -> R [T, 4, 3072]"]
    D -- No --> F["HYV4HCPreLayer (hc_attn_layer.hc_pre): R -> (x_attn [T, 3072], post_attn [T, 4])"]
    E --> F
    F --> G["input_layernorm (RMSNorm eps=1e-5) -> x_norm"]
    G --> H["HYV4FlashAttention (MLA + IndexPool/SWA + Sink + Gated MLA + o_proj + AllReduce + post_proj_norm)"]
    H --> I["HYV4HCPostLayer: R[c] = post_attn[c] * attn_out + R[c]"]
    I --> J["HYV4HCPreLayer (hc_mlp_layer.hc_pre): R -> (x_mlp [T, 3072], post_mlp [T, 4])"]
    J --> K["post_attention_layernorm (RMSNorm eps=1e-5) -> x_norm"]
    K --> L{"L == 0?"}
    L -- Yes --> M["Dense NVFP4 SwiGLU (unclamped) + AllReduce + post_fc2_norm"]
    L -- No --> N["LatentMoE (FP32 Router + Latent Down + 512 NVFP4 Clamped Experts + Latent Up + Shared NVFP4) + AllReduce + combine_output_norm"]
    M --> O["HYV4HCPostLayer: R[c] = post_mlp[c] * mlp_out + R[c]"]
    N --> O
    O --> C
    C -- Done L=41 --> P["model.hc_head: R [T, 4, 3072] -> h [T, 3072] BF16"]
    P --> Q["model.norm (RMSNorm eps=1e-5) -> h_final [T, 3072] BF16"]
    Q --> R["lm_head (BF16 x BF16 -> FP32) -> logits [T, 120832] FP32"]
```

### 1.4 Exact Independent Hyper-Connections (`iHC`) Math (`hc.py`, `triton_ihc.py`)

Constants: $C = \text{hc\_mult} = 4$, $D = 3072$, $K = C \cdot D = 12288$, $\text{magnitude} = 2.0$, $\epsilon_{\text{hc}} = 10^{-6}$, $\epsilon_{\text{norm}} = 10^{-5}$.
All iHC parameters are **replicated** across TP ranks and stored in **FP32**.

1. **Initialization at Layer 0 entry (`prepare_input`)**:
   Given $h_0 \in \text{BF16}^{T \times D}$, broadcast across $C=4$ streams: $R[t, c, d] = h_0[t, d]$ for $c \in \{0,1,2,3\}$.
2. **`HYV4HCPreLayer` (`hc_attn_layer.hc_pre` and `hc_mlp_layer.hc_pre`)**:
   Weights: `hc_fn` $\in \text{FP32}^{8 \times 12288}$, `hc_scale` $\in \text{FP32}^{2}$, `hc_base` $\in \text{FP32}^{8}$.
   Given $R \in \text{BF16}^{T \times 4 \times 3072}$, flatten to $x_{\text{flat}} \in \text{FP32}^{T \times 12288}$:
   $$\text{rsqrt}[t] = \left(\frac{1}{12288}\sum_{k=0}^{12287} x_{\text{flat}}[t,k]^2 + 10^{-5}\right)^{-1/2}$$
   $$\text{mixes}[t, 0..7] = \left(x_{\text{flat}}[t] \cdot \text{hc\_fn}^T\right) \cdot \text{rsqrt}[t] \quad (\text{FP32})$$
   $$\text{pre}[t, c] = \sigma\!\left(\text{mixes}[t, c] \cdot \text{hc\_scale}[0] + \text{hc\_base}[c]\right) + 10^{-6}, \quad c \in \{0..3\}$$
   $$\text{post}[t, c] = 2.0 \cdot \sigma\!\left(\text{mixes}[t, 4+c] \cdot \text{hc\_scale}[1] + \text{hc\_base}[4+c]\right) + 10^{-6}, \quad c \in \{0..3\}$$
   $$y[t, d] = \operatorname{bf16}\!\left(\sum_{c=0}^{3} \text{pre}[t, c] \cdot \operatorname{fp32}(R[t, c, d])\right)$$
   *(Note: vLLM's fused `ihc_boundary` op keeps `post` in FP32 and fuses the previous `HCPost`, next `HCPre`, and `RMSNorm` into one kernel; note `round_before_norm=True` on `hc_head.fused_post`.)*
3. **`HYV4HCPostLayer`**:
   Given sub-block output $u \in \text{BF16}^{T \times D}$ (post-sandwich-norm), residual $R \in \text{BF16}^{T \times 4 \times D}$, and $\text{post} \in \text{FP32}^{T \times 4}$:
   $$R_{\text{new}}[t, c, d] = \operatorname{bf16}\!\left(\text{post}[t, c] \cdot \operatorname{fp32}(u[t, d]) + \operatorname{fp32}(R[t, c, d])\right)$$
4. **`HYV4HCHeadLayer` (`model.hc_head`, after Layer 41 MLP post-scatter)**:
   Weights: `hc_head_fn` $\in \text{FP32}^{4 \times 12288}$, `hc_head_scale` $\in \text{FP32}^{1}$, `hc_head_base` $\in \text{FP32}^{4}$.
   $$\text{rsqrt}[t] = \left(\frac{1}{12288}\sum_{k=0}^{12287} x_{\text{flat}}[t,k]^2 + 10^{-5}\right)^{-1/2}$$
   $$\text{pre}[t, c] = \sigma\!\left((x_{\text{flat}}[t] \cdot \text{hc\_head\_fn}^T)[c] \cdot \text{rsqrt}[t] \cdot \text{hc\_head\_scale}[0] + \text{hc\_head\_base}[c]\right) + 10^{-6}$$
   $$h_{\text{merged}}[t, d] = \operatorname{bf16}\!\left(\sum_{c=0}^{3} \text{pre}[t, c] \cdot \operatorname{fp32}(R[t, c, d])\right)$$
   Followed immediately by `model.norm` (`RMSNorm`, $\epsilon = 10^{-5}$).

### 1.5 Exact RMSNorm Formula & Placement

Standard RMSNorm (used everywhere **except** Engram, which uses $\epsilon = \text{FLT\_EPSILON} = 2^{-23}$):
$$\operatorname{RMSNorm}(x; \gamma, \epsilon)[d] = \operatorname{bf16}\!\left(\operatorname{fp32}(x[d]) \cdot \left(\frac{1}{N}\sum_{i=0}^{N-1} \operatorname{fp32}(x[i])^2 + \epsilon\right)^{-1/2} \cdot \operatorname{fp32}(\gamma[d])\right)$$

| Norm Tensor | Dim $N$ | $\epsilon$ | Dtype | Placement |
|---|---|---|---|---|
| `input_layernorm` | `3072` | `1e-5` | `BF16` | After `hc_attn_layer.hc_pre`, before `self_attn` |
| `self_attn.q_a_layernorm` | `1024` | `1e-5` | `BF16` | After `q_a_proj`, before `q_b_proj` AND `compressed_indexer.query_projection` |
| `self_attn.kv_a_layernorm` | `512` | `1e-5` | `BF16` | After `kv_a_proj_with_mqa` (first 512 dims), before KV cache & `kv_b_proj` |
| `self_attn.post_proj_norm` | `3072` | `1e-5` | `BF16` | After `o_proj` + TP AllReduce, before `hc_attn_layer.hc_post` (all 42L + 5 DFlyL) |
| `post_attention_layernorm` | `3072` | `1e-5` | `BF16` | After `hc_mlp_layer.hc_pre`, before `mlp` |
| `layers.0.mlp.post_fc2_norm` | `3072` | `1e-5` | `BF16` | After L0 Dense `down_proj` + TP AllReduce, before `hc_mlp_layer.hc_post` |
| `layers.1..41.mlp.combine_output_norm` | `3072` | `1e-5` | `BF16` | After MoE `(routed + shared)` + TP AllReduce, before `hc_mlp_layer.hc_post` |
| `compressed_indexer.token_key_norm` | `128` | `1e-5` | `BF16` | After `token_key_projection`, before tail/group gather |
| `compressed_indexer.key_norm` | `128` | `1e-5` | `FP32` | After gated 4-token pooling (in FP32, then cast to BF16 before RoPE) |
| `model.norm` / `dfly_layers.final_norm` | `3072` | `1e-5` | `BF16` | Before `lm_head` |
| `engram_layer.*` norms | `96` / `3072` | **`FLT_EPSILON` (`1.1920929e-7`)** | `BF16` | See §4.4–4.5! |

### 1.6 Exact RoPE / M-RoPE Specification (`mrope.py`, `configs.py`)

- **Rotary dimension**: $d_{\text{rope}} = 64$ ($32$ frequency pairs $j \in \{0..31\}$).
- **No scaling / No YaRN**: `rope_type = "default"`, no attention factor scaling (`mscale = 1.0`).
- **Dual base frequencies**:
  - **SWA layers (30L)**: $\theta_{\text{SWA}} = 10{,}000.0$
  - **IndexPool Sparse MLA layers (12L) & DFly (5L)**: $\theta_{\text{sparse}} = 10{,}000{,}000.0$
  - Inverse frequencies (FP32): $\omega_j = \theta^{-2j / 64}$ for $j = 0, 1, \dots, 31$.
- **Interleaved Pair Layout (`is_neox_style = False`)**:
  For rotary slice $v[0..63]$ (which is **always the LAST 64 dims**: `[192:256]` of MLA `q_pe`, `[512:576]` of `kv_lora` i.e. `k_pe`, and `[64:128]` of indexer Q/K):
  $$v'[2j] = \operatorname{bf16}\!\left(\operatorname{fp32}(v[2j]) \cos(\phi_j) - \operatorname{fp32}(v[2j+1]) \sin(\phi_j)\right)$$
  $$v'[2j+1] = \operatorname{bf16}\!\left(\operatorname{fp32}(v[2j+1]) \cos(\phi_j) + \operatorname{fp32}(v[2j]) \sin(\phi_j)\right)$$
- **Interleaved 3D M-RoPE (`mrope_section = [12, 10, 10]`, `mrope_interleaved = true`)**:
  Given 3-axis positions `(pos_T, pos_H, pos_W)`:
  - Pair $j$ uses axis `H` if `(j % 3 == 1) && (j < 30)` (10 pairs: `1,4,7,...,28`),
  - axis `W` if `(j % 3 == 2) && (j < 30)` (10 pairs: `2,5,8,...,29`),
  - axis `T` otherwise (12 pairs: `0,3,6,...,27,30,31`).
  - **Text-only simplification**: For pure text tokens, `pos_T == pos_H == pos_W == pos`, so $\phi_j = \text{pos} \cdot \omega_j$ for ALL $j \in \{0..31\}$.

---

## 2. Exact `modelopt_fp4` NVFP4 Weight, Scale & Activation Format

### 2.1 Checkpoint Quantization Config (`hf_quant_config.json`)

- Producer: `modelopt` v`0.49.0`, `quant_algo = "NVFP4"` (**W4A4** — 4-bit FP4 weights + dynamic 4-bit FP4 activations with static per-tensor global input scale), `group_size = 16`, `kv_cache_quant_algo = null`.
- **Excluded (NOT NVFP4)**: `lm_head`, `model.dfly_layers*`, `model.layers.*.self_attn*` (all 42 layers), `model.layers.{1,11,21,31}.engram_layer*`, `model.layers.{1..41}.mlp.gate`, `model.layers.{1..41}.mlp.routed_expert_down_proj`, `model.layers.{1..41}.mlp.routed_expert_up_proj`, `vit*`.
- **Quantized to NVFP4 (ONLY these 3 groups)**:
  1. Layer 0 Dense MLP: `model.layers.0.mlp.{gate_proj, up_proj, down_proj}` (`3` linears)
  2. Layers 1–41 Shared Experts: `model.layers.{1..41}.mlp.shared_experts.{gate_proj, up_proj, down_proj}` (`123` linears)
  3. Layers 1–41 Routed Experts: `model.layers.{1..41}.mlp.experts.{0..511}.{gate_proj, up_proj, down_proj}` (`62,976` linears)

### 2.2 Exact Tensor Naming, Packing & Decoding Equations (`modelopt.py`, `nvfp4_emulation_utils.py`)

For every NVFP4 linear layer of logical shape $[N, K]$ ($K$ divisible by 16):

| Tensor Suffix | Safetensors Dtype | Shape | Meaning |
|---|---|---|---|
| `.weight` | `U8` (`uint8`) | `[N, K / 2]` | Packed E2M1 FP4 weights: **2 values per byte along $K$** |
| `.weight_scale` | `F8_E4M3` (`float8_e4m3fn`) | `[N, K / 16]` | Per-group-of-16 block decode scales (unswizzled linear layout on disk) |
| `.weight_scale_2` | `F32` (0-D scalar `[]`) | `[]` | Global FP32 **decode multiplier** ($\approx \text{amax}_W / (448 \times 6) = \text{amax}_W / 2688$, typical value $\sim 4\times 10^{-5}..4\times 10^{-4}$) |
| `.input_scale` | `F32` (0-D scalar `[]`) | `[]` | Static global FP32 **activation decode scale** ($\approx \text{amax}_X / 2688$, typical value $\sim 2.5\times 10^{-5}..1.3\times 10^{-2}$) |

1. **Nibble Packing Order (Low Nibble = Even $k$, High Nibble = Odd $k$)**:
   For byte $b = \text{weight}[n, \lfloor k/2 \rfloor]$:
   - Even index $k = 2m$: $\text{code} = b \ \& \ \text{0x0F}$ (low nibble)
   - Odd index $k = 2m+1$: $\text{code} = (b \gg 4) \ \& \ \text{0x0F}$ (high nibble)
2. **E2M1 4-Bit Lookup Table (`sign = (code >> 3) & 1`, `mag = code & 7`)**:
   ```
   mag:  0    1    2    3    4    5    6    7
   val: 0.0  0.5  1.0  1.5  2.0  3.0  4.0  6.0   (negated if sign == 1)
   ```
3. **Exact Weight Dequantization Formula** (NOTE: ModelOpt stores `weight_scale_2` as a **direct multiplier**, NOT an inverse — `invert_global_scales=False`!):
   $$W_{\text{fp32}}[n, k] = \operatorname{e2m1}(\text{weight}[n, k]) \times \operatorname{fp32}(\text{weight\_scale}[n, \lfloor k / 16 \rfloor]) \times \text{weight\_scale\_2}$$
4. **Exact W4A4 Dynamic Activation Quantization Formula** (`ref_nvfp4_quant` / SM120 block-scaled MMA):
   Define the **encode global scale** $S_A^{\text{enc}} = 1.0 / \text{input\_scale}$ (large FP32, $\sim 10^3..10^4$). For each 16-element group $g = \lfloor k/16 \rfloor$ of activation row $x[m, 16g..16g+15]$:
   $$v_{\max} = \max_{i=0..15} |x[m, 16g+i]|$$
   $$s_{A,g}^{\text{raw}} = \operatorname{clamp}\!\left(S_A^{\text{enc}} \cdot \frac{v_{\max}}{6.0},\ -448.0,\ 448.0\right), \qquad s_{A,g}^{\text{fp8}} = \operatorname{float8\_e4m3fn}(s_{A,g}^{\text{raw}})$$
   $$q_{A}[m, 16g+i] = \operatorname{round\_e2m1}\!\left(\operatorname{clamp}\!\left(x[m, 16g+i] \cdot \frac{S_A^{\text{enc}}}{\operatorname{fp32}(s_{A,g}^{\text{fp8}})},\ -6.0,\ 6.0\right)\right)$$
   (with $q_A = 0$ when $s_{A,g}^{\text{fp8}} = 0$; E2M1 ties-to-even thresholds: `0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0` where boundaries `0.25, 1.25, 2.5` round to `0.0, 1.0, 2.0`, and `0.75, 1.75, 3.5, 5.0` round to `1.0, 2.0, 4.0, 4.0` — exact match to `_round_to_fp4` in `nvfp4_emulation_utils.py`).
5. **Exact Block-Scaled GEMM Formula (`cuBLASLt` / CUTLASS SM120 / Custom Kernel)**:
   $$Y[m, n] = \alpha \sum_{g=0}^{K/16 - 1} \left(\operatorname{fp32}(s_{A,g}^{\text{fp8}}) \cdot \operatorname{fp32}(s_{W,g}^{\text{fp8}})\right) \sum_{i=0}^{15} \operatorname{e2m1}(q_A[m, 16g+i]) \cdot \operatorname{e2m1}(q_W[n, 16g+i])$$
   where the FP32 epilogue global alpha is:
   $$\alpha = \text{input\_scale} \times \text{weight\_scale\_2}$$
   *(Verification: since $q_A \cdot s_{A,g} / S_A^{\text{enc}} = q_A \cdot s_{A,g} \cdot \text{input\_scale} \approx X$ and $q_W \cdot s_{W,g} \cdot \text{weight\_scale\_2} = W$, the product equals $X W^T$.)*
6. **Hardware Scale Factor Swizzle Layout (for `cuBLASLt` `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3` & CUTLASS `Sm1xxBlockScaledConfig`)**:
   On disk, `weight_scale` is row-major `[M, K/16]`. Hardware Tensor Core block-scaled MMA expects 128×4 tiles swizzled as:
   `linear[m_tile*128 + r32 + r4*32, k_tile*4 + k4]` → `swizzled[m_tile, k_tile, r32, r4, k4]` where `r32 = row % 32`, `r4 = (row % 128) / 32`, `k4 = k_blk % 4` (rows padded to multiple of 128, `K/16` padded to multiple of 4).
   *(Note: for custom decode GEMV kernels unpacking E2M1+E4M3 directly in registers, linear row-major scales can be read directly without swizzling — or swizzled once at load time if shared with prefill cuBLASLt/CUTLASS!)*

### 2.3 Scale Consistency Audit Across All 254,172 Checkpoint Tensors

Direct scan across all 15 shards verified:
- **Layer 0 Dense MLP**:
  - `gate_proj.input_scale == up_proj.input_scale == 0.000648135261144489` (identical)
  - **`gate_proj.weight_scale_2 = 0.0003923688782379031` ≠ `up_proj.weight_scale_2 = 0.0003618513001129031`** (`+8.43%` difference!)
  - `down_proj.input_scale = 2.507e-5`, `down_proj.weight_scale_2 = 0.00029064`.
  - **vLLM quirk**: Stock vLLM merges `gate_proj` + `up_proj` into `gate_up_proj` and sets `weight_global_scale = max(ws2_gate, ws2_up) = 0.00039236888` for both halves (`modelopt.py:2938`). Our engine MUST support matching this exact behavior for `TVD=0` validation against vLLM oracle, while optionally supporting exact separate `ws2`.
- **All 41 Shared Experts (`layers.1..41`)**: `0` mismatches in `gate_proj` vs `up_proj` `weight_scale_2` and `0` mismatches in `input_scale`.
- **All 41×512 = 20,992 Routed Experts (`layers.1..41`)**:
  - `0` mismatches between `gate_proj.weight_scale_2` and `up_proj.weight_scale_2` within any expert (`[512]` distinct expert `w13_weight_scale_2` and `[512]` distinct `w2_weight_scale_2` per layer).
  - **`0` layers with distinct per-expert `input_scale`**: within every MoE layer $L$, ALL 512 experts share **one single scalar `w13_input_scale[L]`** and **one single scalar `w2_input_scale[L]`**! (Massive win: activation quantization of $X_{\text{latent}}$ into NVFP4 happens **once per token** before expert routing dispatch, NOT 16× per token!)

### 2.4 Complete Exact Checkpoint Tensor Inventory (All 254,172 Tensors, Zero Unmatched)

| Component | Exact Tensor Pattern | Dtype | Shape | Count | Total Bytes |
|---|---|---|---|---:|---:|
| **Embeddings** | `model.embed_tokens.weight` | `BF16` | `[120832, 3072]` | 1 | `742,391,808` |
| **LM Head** | `lm_head.weight` | `F32` | `[120832, 3072]` | 1 | `1,484,783,616` |
| **Final Norm** | `model.norm.weight` | `BF16` | `[3072]` | 1 | `6,144` |
| **iHC Head** | `model.hc_head.{hc_head_fn, hc_head_base, hc_head_scale}` | `F32` | `[4, 12288]`, `[4]`, `[1]` | 3 | `196,628` |
| **iHC Layer** | `model.layers.{0..41}.hc_{attn,mlp}_layer.hc_pre.{hc_fn, hc_base, hc_scale}` | `F32` | `[8, 12288]`, `[8]`, `[2]` | 252 | `33,033,504` |
| **Layer Norms** | `model.layers.{0..41}.{input,post_attention}_layernorm.weight` | `BF16` | `[3072]` | 84 | `516,096` |
| **MLA Shared (42L)** | `self_attn.{q_a_proj, kv_a_proj_with_mqa, q_a_layernorm, kv_a_layernorm, post_proj_norm}.weight` | `BF16` | `[1024,3072]`, `[576,3072]`, `[1024]`, `[512]`, `[3072]` | 210 | `413,263,872` |
| **MLA Sparse (12L)** | `self_attn.{q_b_proj, kv_b_proj, linear_gate, o_proj}.weight` | `BF16` | `[8192,1024]`, `[14336,512]`, `[8192,3072]`, `[3072,8192]` | 48 | `1,585,446,912` |
| **MLA Sparse Sink** | `self_attn.learnable_sink_param` (12 sparse layers) | `F32` | `[32]` | 12 | `1,536` |
| **MLA SWA (30L)** | `self_attn.{q_b_proj, kv_b_proj, linear_gate, o_proj}.weight` | `BF16` | `[16384,1024]`, `[28672,512]`, `[16384,3072]`, `[3072,16384]` | 120 | `7,927,234,560` |
| **MLA SWA Sink** | `self_attn.learnable_sink_param` (30 SWA layers) | `F32` | `[64]` | 30 | `7,680` |
| **IndexPool (12L)** | `compressed_indexer.{query_projection, token_key_projection, token_key_norm, head_weight_projection}.weight` | `BF16` | `[2048,1024]`, `[128,3072]`, `[128]`, `[16,3072]` | 48 | `60,951,552` |
| **IndexPool FP32 (12L)** | `compressed_indexer.{key_value_projection.weight, key_gate_projection.weight, key_norm.weight, intra_group_ape}` | `F32` | `[128,128]`, `[128,128]`, `[128]`, `[4,128]` | 48 | `1,603,584` |
| **L0 Dense NVFP4** | `layers.0.mlp.{gate,up,down}_proj.{weight, weight_scale, weight_scale_2, input_scale}` | `U8`/`F8`/`F32` | `[13824,1536]`/`[3072,6912]` + scales | 12 | `71,663,640` |
| **L0 Post-FC2 Norm** | `layers.0.mlp.post_fc2_norm.weight` | `BF16` | `[3072]` | 1 | `6,144` |
| **MoE Router & Latent (41L)** | `mlp.{gate.weight, gate.e_score_correction_bias, routed_expert_down_proj.weight, routed_expert_up_proj.weight}` | `BF16`/`F32` | `[512,3072]`, `[512]`, `[1536,3072]`, `[3072,1536]` | 164 | `902,907,904` |
| **MoE Post-Norm (41L)** | `layers.{1..41}.mlp.combine_output_norm.weight` | `BF16` | `[3072]` | 41 | `251,904` |
| **MoE Shared NVFP4 (41L)** | `shared_experts.{gate,up,down}_proj.{weight, weight_scale, weight_scale_2, input_scale}` | `U8`/`F8`/`F32` | `[1536,1536]`/`[3072,768]` + scales | 492 | `326,468,568` |
| **MoE Routed NVFP4 (41L×512E)** | `experts.{0..511}.{gate,up,down}_proj.{weight, weight_scale, weight_scale_2, input_scale}` | `U8`/`F8`/`F32` | `[1536,768]`, `[1536,96]`, `[]`, `[]` | 251,904 | `83,576,205,312` |
| **Engram Tables (4L)** | `layers.{1,11,21,31}.engram_layer.multi_head_embedding.embedding.{weight, weight_scale_inv}` | `F8_E4M3`/`BF16` | `[N_L, 96]`, `[N_L]` ($N_L \approx 1.65\times 10^8$) | 8 | `64,680,628,768` |
| **Engram Proj/Norms/Map (4L)** | `engram_layer.{key_projs.0..3, value_proj, lookup_per_head_norms.0..15, norm_key.0..3, norm_query.0..3, unified_per_hc_scales.0..3, unified_pre_gamma, lookup_table}` | `BF16`/`I32` | See §4 | 160 | `191,131,424` |
| **DFly2.1 Drafter (5L)** | `model.dfly_layers.*` (5 layers + `mtp_fusion` + `logit_correction` + `confidence_head` + `final_norm`) | `BF16` | See §6 | 91 | `1,704,230,480` |
| **Vision Tower (skipped)** | `vit.*` (27 ViT layers + `perceive` projector) | `BF16` | Not loaded for text-only engine | 441 | `933,258,720` |
| **TOTAL** | **All 15 safetensors shards** | — | — | **254,172** | **`164,636,190,356` (`153.3294 GiB`)** |

---

## 3. Exact MLA + Gated MLA + `learnable_sink` + SWA + `IndexPool` + `fp8_ds_mla` KV Math

### 3.1 MLA Projections, Absorption & Gated Output (`hy_v4_flash/nvidia/attention.py`)

Let $H = 32$ on Sparse MLA layers and $H = 64$ on SWA layers ($H_{\text{local}} = H / \text{TP}$). Input is $x = \text{input\_layernorm}(h_{\text{pre}}) \in \text{BF16}^{T \times 3072}$.

1. **Q/KV LoRA Down-Projections (Replicated on all TP ranks)**:
   - $q_{\text{raw}} = x W_{q\_a}^T \in \text{BF16}^{T \times 1024}$ (`q_a_proj`), $kv_{\text{raw}} = x W_{kv\_a}^T \in \text{BF16}^{T \times 576}$ (`kv_a_proj_with_mqa`). *(Fusable as one `[1600, 3072]` GEMM.)*
   - Split $kv_{\text{raw}} = [kv_c \ (512),\ k_{\text{pe}} \ (64)]$.
   - $q_c = \operatorname{RMSNorm}(q_{\text{raw}}; \gamma_{q\_a}, 10^{-5}) \in \text{BF16}^{T \times 1024}$ (**also fed into `compressed_indexer.query_projection`!**).
   - $c_{KV} = \operatorname{RMSNorm}(kv_c; \gamma_{kv\_a}, 10^{-5}) \in \text{BF16}^{T \times 512}$.
2. **Q Up-Projection (Column-Parallel across TP)**:
   - $q = (q_c W_{q\_b}^T).\text{view}(T, H_{\text{local}}, 256)$, split into $q_{\text{nope}} \in \text{BF16}^{T \times H_{\text{local}} \times 192}$ and $q_{\text{pe}} \in \text{BF16}^{T \times H_{\text{local}} \times 64}$.
   - Apply **interleaved RoPE** (§1.6) with layer's $\theta$ (`10000` for SWA, `10000000` for Sparse) to $q_{\text{pe}}$ and $k_{\text{pe}}$ (`[T, 1, 64]`).
3. **KV Cache Write (`fp8_ds_mla`, 656 Bytes/Token)**:
   Write `(c_KV, k_pe)` into the layer's paged KV cache (§3.5).
4. **Weight Absorption (`kv_b_proj`, Column-Parallel across TP)**:
   `kv_b_proj.weight` has shape $[H_{\text{local}} \cdot (192 + 256),\ 512] = [H_{\text{local}} \cdot 448,\ 512]$.
   Reshape per head $h \in \{0..H_{\text{local}}-1\}$ into:
   - $W_{UK}[h] \in \text{BF16}^{192 \times 512}$ (first 192 rows of head $h$'s 448-row block)
   - $W_{UV}[h] \in \text{BF16}^{256 \times 512}$ (last 256 rows of head $h$'s 448-row block)
   - **Absorbed MQA Query**: $q_{\text{abs}}[t, h, 0..511] = q_{\text{nope}}[t, h, 0..191] \cdot W_{UK}[h] \in \text{BF16}^{512}$ (via batched GEMM `BMM`), concatenated with $q_{\text{pe}}[t, h, 0..63]$ to form $Q_{\text{mqa}} \in \text{BF16}^{T \times H_{\text{local}} \times 576}$.
   *(Equivalently during unabsorbed MHA prefill: expand $k_{\text{nope}} = c_{KV} W_{UK}^T$, $v = c_{KV} W_{UV}^T$; both are algebraically identical up to BF16 rounding! Note: stock vLLM ALWAYS forces absorbed MQA on `Hy4.1-flash` via `_force_sparse_mqa()` because dense MHA backends lacked `learnable_sink`, so absorbed MQA over `fp8_ds_mla` KV matches vLLM bit-for-bit, while tiled multi-query absorbed MQA gives high prefill throughput with `TVD=0`!)*
5. **Softmax Scale & Exact `learnable_sink` Attention Formula**:
   - Softmax scale: $s = 1 / \sqrt{256} = 0.0625$ (exact power of 2: $2^{-4}$!).
   - Per-head sink parameter: $\text{sink}_h = \text{learnable\_sink\_param}[h] \in \text{FP32}$ (`[32]` on Sparse, `[64]` on SWA, sharded per TP rank).
   - Let $I(t)$ be the set of valid (non-`-1`) key indices selected for query token $t$ (from `FlashWindowIndexer` for SWA, or `FlashCompressedIndexer` for Sparse).
   - For each head $h$ and key $j \in I(t)$, let $\ell_{t,h,j} = s \cdot \left(\langle q_{\text{abs}}[t,h], \hat{c}_{KV}[j] \rangle + \langle q_{\text{pe}}[t,h], k_{\text{pe}}[j] \rangle\right) \in \text{FP32}$.
   - **Exact Online-Softmax + Sink Formula** (verified in both `flashmla_sparse.py:63` and `rocm_aiter_mla_sparse.py:2828-2840` and FlashInfer SM120 `decode.cuh:391-400`):
     $$m_{t,h} = \max\!\left(\max_{j \in I(t)} \ell_{t,h,j},\ \text{sink}_h\right)$$
     $$Z_{t,h} = \sum_{j \in I(t)} \exp(\ell_{t,h,j} - m_{t,h}) + \exp(\text{sink}_h - m_{t,h})$$
     $$O_{\text{latent}}[t, h, 0..511] = \frac{1}{Z_{t,h}} \sum_{j \in I(t)} \exp(\ell_{t,h,j} - m_{t,h}) \cdot \hat{c}_{KV}[j]$$
     - **Sign check**: $+\text{sink}_h$ (positive sign; e.g. observed checkpoint values range `[-7.77, +6.03]`). The sink acts as a virtual token with logit $+\text{sink}_h$ and **zero** value vector! When $I(t) = \emptyset$, $O_{\text{latent}} = 0$.
     - **Applied on BOTH**: all 30 SWA layers, all 12 IndexPool Sparse layers, AND all 5 DFly layers!
6. **Value Up-Projection (`W_UV`), Elementwise Gate, `o_proj` & Sandwich Norm**:
   - $O_{\text{head}}[t, h, 0..255] = O_{\text{latent}}[t, h, 0..511] \cdot W_{UV}[h]^T \in \text{BF16}^{256}$. Flatten to $O_{\text{attn}} \in \text{BF16}^{T \times (H_{\text{local}} \cdot 256)}$.
   - **Elementwise Gated MLA**:
     $$g = x W_{\text{linear\_gate}}^T \in \text{BF16}^{T \times (H_{\text{local}} \cdot 256)} \quad (\text{ColParallel on } x = \text{input\_layernorm output!})$$
     $$O_{\text{gated}} = \operatorname{bf16}\!\left(\operatorname{fp32}(O_{\text{attn}}) \cdot \sigma(\operatorname{fp32}(g))\right)$$
   - **Output Projection (Row-Parallel) + TP AllReduce + Sandwich Norm**:
     $$O_{\text{partial}} = O_{\text{gated}} W_o^T \in \text{BF16}^{T \times 3072}$$
     $$O_{\text{attn\_final}} = \operatorname{RMSNorm}\!\left(\operatorname{AllReduce}_{\text{sum}}(O_{\text{partial}});\ \gamma_{\text{post\_proj}}, 10^{-5}\right)$$

### 3.2 Exact `FlashWindowIndexer` (30 SWA Layers, `swa.py`)

For every SWA layer (no learned indexer weights), query at logical sequence position $p \ge 0$ attends to exact causal sliding window of width $W = 512$:
$$I_{\text{SWA}}(p) = \{\, j \in \mathbb{Z} \mid \max(0,\, p - 511) \le j \le p \,\}$$
- Count of valid keys: $\min(p + 1, 512)$.
- In vLLM's `_window_indices_kernel`, indices are written to `topk_indices_buffer` of width `round_up(512, 128) = 512` as `index = p - 511 + col` (for `col = 0..511`), masked to `-1` when `index < 0`.
- **Native Engine Advantage**: Because $I_{\text{SWA}}(p)$ is purely deterministic and contiguous $[p-511, p]$, our custom SM120 tiled multi-query SWA prefill kernel needs **zero** index table materialization and tiles across $Q_{\text{tile}} = 16/32/64$ queries sharing KV blocks in SMEM!

### 3.3 Exact `IndexPool` Compressed Indexer (`compressed_indexer.py`, `indexpool_ops.py`, `indexpool_prepare.py`)

Present on the **12 sparse layers** `{0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}`. All indexer weights are **replicated** on all TP ranks.
Constants: compression ratio $R = 4$, heads $H_I = 16$, dim $D_I = 128$, rotary tail $d_{\text{rope}} = 64$, `group_budget` $= 512 - 1 = 511$, `index_topk` $= 2048$, $\epsilon = 10^{-5}$, $\theta = 10{,}000{,}000$.

#### Step A — Per-Token Raw Indexer Key & Tail Ring Buffer
For every input token $t$ with normalized hidden state $x = \text{input\_layernorm}(h_{\text{pre}}) \in \text{BF16}^{3072}$:
$$k_{\text{tok}}[t] = \operatorname{bf16}\!\left(\operatorname{RMSNorm}(x[t] W_{\text{token\_key}}^T;\ \gamma_{\text{tok\_key}}, 10^{-5})\right) \in \text{BF16}^{128}$$
- Uncommitted tokens at the tail of each sequence (not yet forming a complete 4-token group, plus speculative lookback safety) are retained in a tiny per-request circular `tail_cache` of size `ring = 4 * next_pow2(ceil((4 + num_spec) / 4))` (e.g. `ring = 8` for `num_spec=0`, `ring = 16` for `num_spec=5..7`), storing `131` FP32 values per slot (`128` key dims + `3` M-RoPE position coordinates).

#### Step B — Gated 4-Token Group Pooling (Runs Whenever Complete Group $g = \{4g, 4g+1, 4g+2, 4g+3\}$ Completes)
Gather the 4 raw token keys $K_{\text{raw}}[0..3] \in \text{FP32}^{4 \times 128}$ (cast from BF16 `k_tok` / `tail_cache`):
1. **FP32 Value & Gate Projections**:
   $$V_r = K_{\text{raw}}[r] \cdot W_{\text{key\_val}}^T \in \text{FP32}^{128}, \qquad G_r = K_{\text{raw}}[r] \cdot W_{\text{key\_gate}}^T \in \text{FP32}^{128} \quad (r \in \{0,1,2,3\})$$
   *(Weights `key_value_projection.weight` `[128, 128]` and `key_gate_projection.weight` `[128, 128]` are stored in **FP32**!)*
2. **Elementwise Softmax-4 Gated Pooling with `intra_group_ape` (`FP32 [4, 128]`)**:
   For each channel $c \in \{0..127\}$ independently:
   $$a[r, c] = G_r[c] + \text{intra\_group\_ape}[r, c], \qquad w[r, c] = \frac{\exp(a[r, c] - \max_{r'} a[r', c])}{\sum_{r'=0}^3 \exp(a[r', c] - \max_{r''} a[r'', c])}$$
   $$\text{pooled}[c] = \sum_{r=0}^{3} w[r, c] \cdot V_r[c] \in \text{FP32}$$
3. **FP32 RMSNorm + BF16 Rounding**:
   $$k_{\text{grp}}[c] = \operatorname{bf16}\!\left(\text{pooled}[c] \cdot \left(\frac{1}{128}\sum_{i=0}^{127} \text{pooled}[i]^2 + 10^{-5}\right)^{-1/2} \cdot \gamma_{\text{key\_norm}}[c]\right)$$
   *(Note `key_norm.weight` is FP32 `[128]`, result is explicitly rounded to **BF16** before RoPE!)*

#### Step C — Shared `_rotate_fwht_quantize` Transform (Identical for Group Keys & Query Heads!)
Applied to:
- **Group key** $u = k_{\text{grp}} \in \text{BF16}^{128}$ at the group's **FIRST token position** $p_{\text{grp}} = \text{pos}(4g)$!
- **Each query head** $u = q_{\text{idx}}[t, h] \in \text{BF16}^{128}$ (`query_projection(q_c)` reshaped to `[T, 16, 128]` BF16) at the query token's own position $p = \text{pos}(t)$!

Exact operations (cast BF16 lanes to FP32):
1. **Deinterleave + Interleaved RoPE on Last 64 Lanes (`[64:128]`)**:
   - $a_0[j] = u[j]$, $a_1[j] = u[32 + j]$ for $j = 0..31$.
   - $\text{even}[j] = u[64 + 2j]$, $\text{odd}[j] = u[65 + 2j]$ for $j = 0..31$.
   - Compute $\phi_j = p \cdot 10000000^{-2j/64}$ (or 3-axis M-RoPE per §1.6):
     $$r_0[j] = \operatorname{fp32}(\operatorname{bf16}(\text{even}[j] \cos\phi_j - \text{odd}[j] \sin\phi_j))$$
     $$r_1[j] = \operatorname{fp32}(\operatorname{bf16}(\text{odd}[j] \cos\phi_j + \text{even}[j] \sin\phi_j))$$
2. **128-Point Fast Walsh-Hadamard Transform (FWHT) with Exact Radix-2 Butterfly Order**:
   - Apply 32-point unnormalized FWHT (`strides 1, 2, 4, 8, 16`) independently to $a_0, a_1, r_0, r_1$:
     `A0 = FWHT32(a0), A1 = FWHT32(a1), R0 = FWHT32(r0), R1 = FWHT32(r1)`.
   - Combine across the 4 blocks (strides 32 & 64) and normalize by $1/\sqrt{128} = \text{0.08838834764831845f}$:
     $$c_0 = A_0 + A_1,\quad c_1 = A_0 - A_1,\quad d_0 = R_0 + R_1,\quad d_1 = R_0 - R_1$$
     $$y[0..31] = (c_0 + d_0) \cdot \tfrac{1}{\sqrt{128}}, \quad y[32..63] = (c_1 + d_1) \cdot \tfrac{1}{\sqrt{128}}$$
     $$y[64..95] = (c_0 - d_0) \cdot \tfrac{1}{\sqrt{128}}, \quad y[96..127] = (c_1 - d_1) \cdot \tfrac{1}{\sqrt{128}}$$
   *(Note: Because $r_0$ holds the 32 even rotary lanes and $r_1$ the 32 odd rotary lanes for BOTH Q and K, this permutation + FWHT is an exact orthogonal linear transform $H P$ satisfying $(H P q) \cdot (H P k) = q \cdot k$ while preventing FP8 quantization outliers!)*
3. **Power-of-Two FP8 E4M3FN Quantization**:
   $$\text{amax} = \max_{c=0..127} |y[c]|, \qquad \text{scale} = 2^{\lceil \log_2(\max(\text{amax},\, 10^{-4}) / 448.0) \rceil} \in \text{FP32}$$
   $$\hat{y}[c] = \operatorname{float8\_e4m3fn}\!\left(\operatorname{clamp}(y[c] / \text{scale},\ -448.0,\ 448.0)\right) \quad (c = 0..127)$$

#### Step D — `IndexPoolCache` Memory Layout on SM120
- Page size: `POOL_PAGE_SIZE = 64` groups per page (covering `64 × 4 = 256` tokens per page).
- **SM120 scale format**: `mqa_logits_use_mx_scales()` is **`false`** on SM120 (only true on SM100). Therefore each 64-group page occupies `64 × 132 = 8,448` bytes, laid out **split by field** (NOT interleaved per group!):
  - Bytes `[0 : 8192)`: `[64, 128]` `float8_e4m3fn` quantized group keys (`row * 128 + col`).
  - Bytes `[8192 : 8448)`: `[64]` `float32` group scales (`8192 + row * 4`).
- Effective storage: **`132` bytes per 4 tokens = `33` bytes/token/layer**.

#### Step E — ReLU MQA Group Scoring, Top-511 Selection & Token Expansion
1. **Per-Head Scoring Weights**:
   $$w_{\text{raw}}[t, 0..15] = x[t] W_{\text{head\_weight}}^T \in \text{BF16}^{16} \quad (\text{input } x = \text{input\_layernorm output})$$
   $$w_{\text{eff}}[t, h] = \operatorname{fp32}(w_{\text{raw}}[t, h]) \cdot \left(16^{-1/2} \cdot 128^{-1/2}\right) \cdot q\_\text{scale}[t, h] = \frac{\operatorname{fp32}(w_{\text{raw}}[t, h]) \cdot q\_\text{scale}[t, h]}{\sqrt{2048}}$$
2. **Group Score $L(t, g)$** for every strictly earlier complete group $g \in \{0, \dots, \text{upper}(t) - 1\}$ where $\text{upper}(t) = \lfloor \text{pos}(t) / 4 \rfloor$:
   $$L(t, g) = k\_\text{scale}[g] \cdot \sum_{h=0}^{15} w_{\text{eff}}[t, h] \cdot \operatorname{ReLU}\!\left(\sum_{c=0}^{127} \operatorname{fp32}(q_{\text{fp8}}[t, h, c]) \cdot \operatorname{fp32}(k_{\text{fp8}}[g, c])\right)$$
   *(Columns $g \ge \text{upper}(t)$ are masked out / excluded from top-k.)*
3. **Top-511 Group Selection + Ascending Sort + Current Partial Group Append (`_expand_groups_kernel`)**:
   - Let $B = \text{group\_budget} = 511$. Select the top $k_g = \min(B, \text{upper}(t))$ group indices from $[0, \text{upper}(t))$ by descending $L(t, g)$.
   - **Sort** the selected group indices $g_0 < g_1 < \dots < g_{k_g - 1}$ in **ascending** order.
   - Expand each selected group $g_i$ to its 4 contiguous token indices: $\{4 g_i, 4 g_i + 1, 4 g_i + 2, 4 g_i + 3\}$ (at most `511 × 4 = 2044` tokens).
   - **Always append the current partial group** (tail tokens): $\{4 \cdot \text{upper}(t),\ \dots,\ \text{pos}(t)\}$ (`1` to `4` tokens, inclusive of self!).
   - Pad remaining slots up to `2048` with `-1`.
   - **Causal guarantee**: Every selected token satisfies $j \le \text{pos}(t)$ automatically (`4*(upper-1)+3 < 4*upper <= pos(t)`). When $\text{pos}(t) < 2048$, ALL causal tokens $0..\text{pos}(t)$ are selected (exact dense causal attention!).

### 3.4 Exact `fp8_ds_mla` KV Cache Byte Packing Format (656 Bytes/Token)

Used on **all 42 layers** (both 30 SWA and 12 Sparse MLA, and aliased by DFly2.1). Verified in `flashmla_sparse.py:113-122`, `deepseek_v32/common/kernels.py:359-388`, and `flashinfer/.../kv_cache_traits.cuh:66-100`:

| Byte Range | Size | Dtype | Contents |
|---|---:|---|---|
| `[0 : 512)` | `512 B` | `float8_e4m3fn[512]` | Quantized `kv_c_normed` (`4` tiles of `128` elements) |
| `[512 : 528)` | `16 B` | `float32[4]` | `4` inline power-of-two FP32 scales (`pow2_fp32`), one per 128-dim tile of `kv_c_normed` |
| `[528 : 656)` | `128 B` | `bfloat16[64]` | Unquantized post-RoPE `k_pe` (interleaved pairs `(r1, r2)`) |
| **Total** | **`656 B`** | — | **1 token KV entry (64-row pages = `41,984 B/page`)** |

**Exact Per-Tile Quantization Formula** (tile $\tau \in \{0, 1, 2, 3\}$, elements $c \in [128\tau,\, 128\tau + 127]$):
$$\text{amax}_\tau = \max_{c} |c_{KV}[c]|, \qquad \text{scale}_\tau = 2^{\lceil \log_2(\max(\text{amax}_\tau / 448.0,\ 10^{-4})) \rceil} \in \text{FP32}$$
$$q_{KV}[c] = \operatorname{float8\_e4m3fn}\!\left(\operatorname{fp32}(c_{KV}[c]) / \text{scale}_\tau\right)$$
**Exact Dequantization**: $\hat{c}_{KV}[128\tau + i] = \operatorname{fp32}(q_{KV}[128\tau + i]) \cdot \text{scale}_\tau$.
*(On SM120 FlashInfer block-scaled MMA, `scale_to_ue8m0(scale_tau)` extracts the exact IEEE-754 FP32 exponent byte `(float_as_uint(scale_tau) >> 23) & 0xFF` directly with zero rounding error because `scale_tau` is an exact power of 2!)*

---

## 4. Exact FP8 Engram Math (`hy_v4_flash/common/{engram.py, engram_ops.py}`)

### 4.1 Layer Placement & Execution Point

- `config.json`: `engram_layer_ids = [2, 12, 22, 32]` (1-based).
- **0-based decoder layers**: **`{1, 11, 21, 31}`** (checkpoint prefix `model.layers.{1,11,21,31}.engram_layer.*`).
- Execution point: at the **very beginning** of layer $L \in \{1, 11, 21, 31\}$, **after** layer $L-1$'s `hc_mlp_layer.post` finishes updating the 4-stream iHC residual `R [T, 4, 3072]` and **before** layer $L$'s `hc_attn_layer.pre`!
- **NO depthwise short convolution**: `Hy4.1-flash` does NOT have a `short_conv` module.

### 4.2 Canonical Token Map, Exact Multipliers & Exact Prime Table Sizes

1. **Frozen Token Compression Map (`lookup_table`)**:
   - Stored verbatim in checkpoint as `model.layers.{1,11,21,31}.engram_layer.lookup_table` (`I32[120818]`, identical across all 4 layers).
   - Verified checkpoint statistics:
     - `len = 120818`, `min = 0`, `max = 92619` → **`compressed_vocab_size = 92620`**.
     - `engram_pad_id = 120002` → **`pad_id = lookup_table[120002] = 91804`**.
     - Extended to `vocab_size = 120832` by padding indices `120818..120831` with `pad_id = 91804`.
2. **Exact Deterministic `int64` Hash Multipliers**:
   Formula (`engram.py:72-80`):
   `bound = max(1, (INT64_MAX // 92620) // 2) = 49791470723681`
   `multipliers[layer_id_1based] = np.random.default_rng(0 + 10007 * layer_id_1based).integers(0, bound, size=3, dtype=np.int64) * 2 + 1`
   Verified exact `int64` values (PCG64, bit-exact across NumPy):

   | 0-Based Layer | 1-Based ID | `mult[shift=0]` ($x_t$) | `mult[shift=1]` ($x_{t-1}$) | `mult[shift=2]` ($x_{t-2}$) |
   |---:|---:|---:|---:|---:|
   | `1` | `2` | `81853575799317` | `39690085502883` | `24229915018165` |
   | `11` | `12` | `19457948045719` | `44729556510419` | `84779352922315` |
   | `21` | `22` | `72974230057307` | `21530602121221` | `55998057243097` |
   | `31` | `32` | `29128509562787` | `16745155128523` | `22474588302733` |

3. **Exact Hash Columns, Per-Head Prime Sizes & Flat Table Row Counts**:
   - `engram_max_ngram_size = 3` → **2 orders**: `n=2` (`shift=1`, cols `0..7`) and `n=3` (`shift=2`, cols `8..15`).
   - `engram_n_head_per_ngram = 8` → **`16` total hash columns** per layer, each head dim `96` (`768 / 8 = 96`; total width `16 × 96 = 1536`).
   - Exact primes (`config.json → engram_layer_head_vocab_sizes`) & cumulative `offsets[col] = sum(primes[:col])`:

   | 0-Based Layer | Order | 8 Per-Head Prime Bucket Counts (`primes`) | Total Rows $N_L$ | TP=2 Split (`head_range`) |
   |---:|---|---|---:|---|
   | **Layer 1** (`"2"`) | 2-gram (cols 0..7) | `10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147` | `164,994,380` | Rank 0: cols `0..7` (`82,496,618` rows)<br>Rank 1: cols `8..15` (`82,497,762` rows) |
   | | 3-gram (cols 8..15) | `10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259` | | |
   | **Layer 11** (`"12"`) | 2-gram (cols 0..7) | `10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409, 10312453` | `164,999,008` | Rank 0: cols `0..7` (`82,498,736` rows)<br>Rank 1: cols `8..15` (`82,500,272` rows) |
   | | 3-gram (cols 8..15) | `10312457, 10312483, 10312507, 10312513, 10312531, 10312543, 10312567, 10312571` | | |
   | **Layer 21** (`"22"`) | 2-gram (cols 0..7) | `10312613, 10312619, 10312633, 10312657, 10312681, 10312699, 10312723, 10312747` | `165,004,086` | Rank 0: cols `0..7` (`82,501,372` rows)<br>Rank 1: cols `8..15` (`82,502,714` rows) |
   | | 3-gram (cols 8..15) | `10312759, 10312789, 10312811, 10312823, 10312867, 10312873, 10312889, 10312903` | | |
   | **Layer 31** (`"32"`) | 2-gram (cols 0..7) | `10312909, 10312919, 10312927, 10312957, 10312979, 10313011, 10313021, 10313057` | `165,008,942` | Rank 0: cols `0..7` (`82,503,780` rows)<br>Rank 1: cols `8..15` (`82,505,162` rows) |
   | | 3-gram (cols 8..15) | `10313063, 10313117, 10313123, 10313129, 10313161, 10313179, 10313189, 10313201` | | |

### 4.3 Exact N-Gram Hash Function (`_ngram_hash_kernel`)

For token at sequence position $p$ with raw token ID $\text{id}[p]$ (and lookback history $\text{id}[p-1], \text{id}[p-2]$):
- **Skip condition**: If $\text{id}[p] < 0$ or $\text{id}[p] \ge 120832$ or $\text{id}[p] \in \{120002\}$ (plus visual pad token IDs `{120120, 120124}` in VL mode), ALL 16 buckets are set to `-1` (token passes through Engram untouched).
- **Rolling signed `int64` XOR hash** (for layer $\ell \in \{0,1,2,3\}$):
  ```cpp
  int64_t rolling = 0;
  bool blocked = false;
  for (int shift = 0; shift < 3; ++shift) {
      int64_t hist_pos = p - shift;
      int64_t src = PAD_ID; // 91804
      if (hist_pos < 0) {
          blocked = true;
      } else {
          int64_t raw = token_at(hist_pos); // from current batch or request history
          if (raw < 0 || raw >= 120832) {
              blocked = true;
          } else {
              src = token_map[raw];
          }
      }
      int64_t val = blocked ? PAD_ID : src;
      rolling ^= (val * multipliers[ell][shift]); // signed 64-bit multiply (no overflow since val < 92620, mult < INT64_MAX/92620)
      if (shift > 0) {
          for (int h = 0; h < 8; ++h) {
              int col = (shift - 1) * 8 + h;
              int64_t P = primes[ell][col];
              int64_t rem = rolling % P;
              if (rem < 0) rem += P; // mathematical non-negative modulo!
              out_bucket[ell][t][col] = skip ? -1 : int32_t(rem + offsets[ell][col]);
          }
      }
  }
  ```
  *(Note: When `p == 0`, `shift=0` uses `token_map[id[0]]`, `shift=1` has `hist_pos=-1 → blocked=true → val=91804`, `shift=2` has `blocked=true → val=91804`! Position 0 STILL hashes with `pad_id` rather than being skipped!)*

### 4.4 Exact FP8 Embedding Lookup & Per-Head RMSNorm (`_lookup_norm_kernel`)

Tables live in **pinned Host DDR5 RAM** (`60.2385 GiB` total across 4 layers):
- `embedding.weight`: `float8_e4m3fn[N_L, 96]` (`96` bytes/row)
- `embedding.weight_scale_inv`: `bfloat16[N_L]` (`2` bytes/row)

For each token $t$ and hash column $c \in \{0..15\}$ (at TP=2: Rank 0 handles $c \in \{0..7\}$, Rank 1 handles $c \in \{8..15\}$):
1. Let $b = \text{out\_bucket}[t, c]$. If $b < 0$ (or outside local shard), $x[0..95] = 0$.
2. Otherwise, **dequantize** (NOTE: despite the name `weight_scale_inv`, the kernel **MULTIPLIES** by `weight_scale_inv` — `engram_ops.py:39`!):
   $$x[d] = \operatorname{fp32}(\text{weight}[b, d]) \times \operatorname{fp32}(\text{weight\_scale\_inv}[b]) \quad (d = 0..95)$$
3. **Per-Head 96-Dim RMSNorm with `eps = FLT_EPSILON = 1.1920928955078125e-7`** (`torch.finfo(torch.float32).eps`):
   $$\text{rstd} = \left(\frac{1}{96}\sum_{d=0}^{95} x[d]^2 + 2^{-23}\right)^{-1/2}$$
   $$e[t, c, d] = \operatorname{bf16}\!\left(x[d] \cdot \text{rstd} \cdot \operatorname{fp32}(\text{lookup\_per\_head\_norms}[c][d])\right)$$
4. Concatenate local heads to $E_{\text{local}} \in \text{BF16}^{T \times 768}$ (full width $16 \times 96 = 1536$).

### 4.5 Exact Multi-Stream Projection & 4-Stream iHC Gated Update (`FlashEngram.forward`, `_gated_update_kernel`)

1. **Row-Parallel Multi-Stream Linear Projection (5 matrices stacked)**:
   Stack `key_projs.{0..3}.weight` and `value_proj.weight` → $W_{\text{proj}} \in \text{BF16}^{15360 \times 1536}$ (TP=2 slices columns `[0:768]` on Rank 0, `[768:1536]` on Rank 1; bias `proj_bias [15360]` added on **Rank 0 ONLY**, zeros on Rank 1):
   $$\text{proj} = \operatorname{AllReduce}_{\text{sum}}\!\left(E_{\text{local}} W_{\text{proj,local}}^T + \mathbb{I}[\text{rank}=0] \cdot b_{\text{proj}}\right) \in \text{BF16}^{T \times 15360}$$
   Split $\text{proj}[t]$ into $K_0, K_1, K_2, K_3, V \in \text{BF16}^{3072}$.
2. **4-Stream Gated Residual Update** (for each token $t$ and iHC channel $c \in \{0, 1, 2, 3\}$, with $\epsilon = \text{FLT\_EPSILON} = 2^{-23}$, $D = 3072$, rounding at the exact BF16 boundaries of `_gated_update_kernel`!):
   - Let $Q_c = R[t, c] \in \text{BF16}^{3072}$.
   - $\hat{K}_c = \operatorname{bf16}\!\left(\operatorname{RMSNorm}(K_c;\ \text{norm\_key}[c],\ 2^{-23})\right)$
   - $\hat{Q}_c = \operatorname{bf16}\!\left(\operatorname{RMSNorm}(Q_c;\ \text{norm\_query}[c],\ 2^{-23})\right)$
   - $\text{dot}_0 = \operatorname{fp32}\!\left(\operatorname{bf16}\!\left(\sum_{d=0}^{3071} \operatorname{fp32}(\operatorname{bf16}(\hat{K}_c[d] \cdot \hat{Q}_c[d]))\right)\right)$
   - $\text{dot} = \operatorname{fp32}\!\left(\operatorname{bf16}(\text{dot}_0 / \sqrt{3072})\right)$
   - $\text{mag} = \operatorname{fp32}\!\left(\operatorname{bf16}(\sqrt{\max(|\text{dot}|,\ 10^{-6})})\right)$
   - $g_c = \operatorname{fp32}\!\left(\operatorname{bf16}(\sigma(\operatorname{sgn}(\text{dot}) \cdot \text{mag}))\right) \in (0, 1)$ (scalar per token & iHC channel, where $\operatorname{sgn}(0) = 0$)
   - Value RMSNorm (stays FP32!):
     $$\text{signal}[d] = \operatorname{fp32}(\text{unified\_pre\_gamma}[d]) \cdot \operatorname{fp32}(V[d]) \cdot \left(\frac{1}{3072}\sum_{i=0}^{3071} \operatorname{fp32}(V[i])^2 + 2^{-23}\right)^{-1/2}$$
   - Per-stream scale + residual add (if $\exists\,\text{col}$ with $\text{hash}[t,\text{col}] \ge 0$, else pass $Q_c$ unchanged):
     $$\text{update}_c[d] = \operatorname{bf16}\!\left((g_c + \operatorname{fp32}(\text{unified\_per\_hc\_scales}[c][d])) \cdot \text{signal}[d]\right)$$
     $$R_{\text{out}}[t, c, d] = \operatorname{bf16}\!\left(\operatorname{fp32}(Q_c[d]) + \operatorname{fp32}(\text{update}_c[d])\right)$$

---

## 5. Exact LatentMoE Math, Dense Layer 0 MLP & TP=2 Sharding Boundaries

### 5.1 Dense Layer 0 MLP (`layers.0.mlp`, `HYV4FlashFeedForward`)

Input: $x = \text{post\_attention\_layernorm}(h_{\text{pre}}) \in \text{BF16}^{T \times 3072}$.
- `gate_proj` (`[13824, 3072]` NVFP4, ColParallel → `[6912, 3072]`/GPU)
- `up_proj` (`[13824, 3072]` NVFP4, ColParallel → `[6912, 3072]`/GPU)
- **Unclamped SwiGLU**: $a = \operatorname{bf16}(\operatorname{silu}(\operatorname{fp32}(\text{gate})) \cdot \operatorname{fp32}(\text{up})) \in \text{BF16}^{T \times 6912}$
- `down_proj` (`[3072, 13824]` NVFP4, RowParallel → `[3072, 6912]`/GPU)
- **AllReduce + Sandwich Norm**: $y = \operatorname{RMSNorm}(\operatorname{AllReduce}_{\text{sum}}(a W_{\text{down}}^T);\ \gamma_{\text{post\_fc2}},\ 10^{-5})$.
- *(Reminder §2.3: check L0 `gate_proj.weight_scale_2` vs `up_proj.weight_scale_2` parity flag!)*

### 5.2 Exact LatentMoE Math (`layers.1..41.mlp`, `HYV4FlashMoE` + `HYV4MoEFused`)

Input: $x = \text{post\_attention\_layernorm}(h_{\text{pre}}) \in \text{BF16}^{T \times 3072}$.

1. **FP32 Router Gate (`GateLinear`, Replicated)**:
   - Checkpoint stores `mlp.gate.weight` as `BF16 [512, 3072]` and `mlp.gate.e_score_correction_bias` as `F32 [512]`.
   - `HYV4MoEFused` constructs `GateLinear(..., params_dtype=torch.float32, out_dtype=torch.float32)`: weight is upcast to **FP32** at load, input $x$ cast to FP32, producing FP32 router logits:
     $$z = \operatorname{fp32}(x) \cdot W_{\text{gate,fp32}}^T \in \text{FP32}^{T \times 512}$$
2. **Sigmoid + Bias Top-16 Routing (`grouped_topk`, `n_group=1, topk_group=1`)**:
   - Unbiased sigmoid probabilities: $s_e = \sigma(z_e) = \frac{1}{1 + e^{-z_e}} \in \text{FP32}^{512}$.
   - Selection scores (biased): $\tilde{s}_e = s_e + \text{e\_score\_correction\_bias}[e]$.
   - Select top-16 expert indices $E(t) = \{e_0, \dots, e_{15}\} = \operatorname{TopK}_{16}(\tilde{s})$ (since `n_group = topk_group = 1`, group selection is a no-op!).
   - Gather **unbiased** scores $w_k = s_{e_k}$ for $k = 0..15$.
   - Renormalize + scale (`norm_topk_prob = true`, `routed_scaling_factor = 3.998`):
     $$\hat{w}_k = \frac{w_k}{\sum_{j=0}^{15} w_j} \times 3.998 \in \text{FP32}$$
3. **Latent Down-Projection (`routed_expert_down_proj`, BF16, Replicated)**:
   $$x_{\text{lat}} = x \cdot W_{\text{lat\_down}}^T \in \text{BF16}^{T \times 1536} \qquad (W_{\text{lat\_down}} \in \text{BF16}^{1536 \times 3072})$$
4. **512 NVFP4 Routed Experts in Latent Space (`1536 → 1536 → 1536`, Clamped SwiGLU!)**:
   For each selected expert $e \in E(t)$ (under TP=2, intermediate dim `1536` splits to `768`/GPU; under EP=2, `256` experts live on each GPU with full `1536` intermediate):
   - $g_e = \operatorname{NVFP4\_GEMM}(x_{\text{lat}}, W_{1,e}) \in \text{BF16}^{I_{\text{local}}}$, $u_e = \operatorname{NVFP4\_GEMM}(x_{\text{lat}}, W_{3,e}) \in \text{BF16}^{I_{\text{local}}}$ (both share the layer's single `w13_input_scale` and expert's `w13_weight_scale_2`!).
   - **Clamped SwiGLU (`swiglu_limit = 10.0`)**:
     $$g_e^{\text{clamped}} = \min(\operatorname{fp32}(g_e),\ 10.0), \qquad u_e^{\text{clamped}} = \operatorname{clamp}(\operatorname{fp32}(u_e),\ -10.0,\ +10.0)$$
     $$a_e = \operatorname{bf16}\!\left(\operatorname{silu}(g_e^{\text{clamped}}) \cdot u_e^{\text{clamped}}\right)$$
   - $o_e = \operatorname{NVFP4\_GEMM}(a_e, W_{2,e}) \in \text{BF16}^{1536}$ (uses the layer's single `w2_input_scale` and expert's `w2_weight_scale_2`).
   - Weighted sum in latent space:
     $$y_{\text{lat,local}}[t] = \sum_{k=0}^{15} \hat{w}_k \cdot o_{e_k}[t] \in \text{BF16}^{1536}$$
5. **Latent Up-Projection (`routed_expert_up_proj`, BF16, Replicated) + Shared Expert (`NVFP4`, Unclamped) + Single Fused AllReduce + Sandwich Norm**:
   - **Shared expert** runs on full $x \in \text{BF16}^{T \times 3072}$ (TP-sharded `1536 → 768`/GPU, `reduce_results=False`, **UNCLAMPED SwiGLU**):
     $$y_{\text{shared,local}} = \operatorname{NVFP4\_GEMM}\!\left(\operatorname{silu}(x W_{\text{sh,gate}}^T) \odot (x W_{\text{sh,up}}^T),\ W_{\text{sh,down}}\right) \in \text{BF16}^{T \times 3072}$$
   - **Commutative Latent Up-Projection (`LatentUpProjection`)**: Because $W_{\text{lat\_up}} \in \text{BF16}^{3072 \times 1536}$ is linear, bias-free, and unquantized, it **commutes with TP AllReduce** AND accumulates directly onto `y_shared_local` in one GEMM epilogue (`y_shared_local.addmm_(y_lat_local, W_lat_up.T)`):
     $$y_{\text{local}} = y_{\text{shared,local}} + y_{\text{lat,local}} W_{\text{lat\_up}}^T \in \text{BF16}^{T \times 3072}$$
   - **Single AllReduce + `combine_output_norm`**:
     $$y_{\text{mlp}} = \operatorname{RMSNorm}\!\left(\operatorname{AllReduce}_{\text{sum}}(y_{\text{local}});\ \gamma_{\text{combine\_out}},\ 10^{-5}\right)$$

### 5.3 Complete TP=2 Sharding Matrix (Zero Ambiguity)

| Module / Weight | Sharding Strategy (TP=2) | Local Shape per GPU | Collective After |
|---|---|---|---|
| `embed_tokens.weight` | VocabParallel (row-sharded) or Replicated | `[60416, 3072]` (or `[120832, 3072]`) | AllReduce (if VocabParallel) |
| `engram_layer.multi_head_embedding.*` | **Host Pinned RAM**, split by hash head (`0..7` / `8..15`) | `~82.5M × 96` FP8 + `BF16` scale | — |
| `engram_layer.{key_projs, value_proj}.weight` | RowParallel along 1536 (`[0:768]` / `[768:1536]`) | `5 × [3072, 768]` (bias on rank 0 only) | **AllReduce** (`[T, 15360]`) |
| `engram_layer.lookup_per_head_norms.{0..15}` | Split by hash head (`0..7` / `8..15`) | `8 × [96]` | None |
| `hc_{attn,mlp}_layer.*`, `hc_head.*`, all `RMSNorm`s | **Replicated** | Full shape | None |
| `self_attn.{q_a_proj, kv_a_proj_with_mqa}` | **Replicated** | `[1024, 3072]`, `[576, 3072]` | None |
| `self_attn.compressed_indexer.*` (12L) | **Replicated** | Full shape | None |
| `self_attn.{q_b_proj, kv_b_proj, linear_gate}` | **ColumnParallel** (by heads: `16` Sparse / `32` SWA) | Half rows | None |
| `self_attn.learnable_sink_param` | **Head-sharded** | `[16]` Sparse / `[32]` SWA | None |
| `self_attn.o_proj` | **RowParallel** (by heads) | `[3072, 4096]` Sparse / `[3072, 8192]` SWA | **AllReduce** (`[T, 3072]`) + `post_proj_norm` |
| `layers.0.mlp.{gate,up}_proj` / `down_proj` | **ColParallel** / **RowParallel** (`13824 → 6912`) | `[6912, 1536]` U8 / `[3072, 3456]` U8 | **AllReduce** (`[T, 3072]`) + `post_fc2_norm` |
| `mlp.{gate, routed_expert_down_proj, routed_expert_up_proj}` | **Replicated** | Full shape | None (up-proj commutes with AR!) |
| `mlp.shared_experts.{gate,up}` / `down` | **ColParallel** / **RowParallel** (`1536 → 768`) | `[768, 1536]` U8 / `[3072, 384]` U8 | Fused w/ routed AR |
| `mlp.experts.{0..511}.{gate,up}` / `down` | **TP=2**: Col/Row (`1536→768`, 512E/GPU)<br>*(or **EP=2**: 256E/GPU, full `1536`)* | `512 × [768, 768]` U8 / `[1536, 384]` U8 | **1× AllReduce** (`[T, 3072]`, shared+routed) + `combine_output_norm` |
| `lm_head.weight` | **ColumnParallel** (vocab-sharded) | `[60416, 3072]` BF16 | **AllGather** (or local argmax + 2-scalar exchange for greedy!) |
| `KV Cache` + `IndexPoolCache` | **Replicated** (MLA has 1 KV head!) | Full `656 B/tok` + `132 B/4tok` | None |

**TP=2 AllReduces per Decoder Layer**: Exactly **2** (`[T, 3072]` after attention `o_proj`, `[T, 3072]` after MLP `routed_up + shared`) — plus `1` extra `[T, 15360]` on the 4 Engram layers `{1, 11, 21, 31}` (`88` AllReduces per forward pass total!).

---

## 6. Exact `DFly2.1` 5-Layer Drafter Math & `hy_v4` Special Tokens

### 6.1 `DFly2.1` Architecture & Exact Tensor Inventory (`91` BF16 Tensors, `1.5872 GiB`)

Config (`config.json`):
- `dfly_num_hidden_layers = 5`, `dfly_mlp_type = "dense"`, `dfly_intermediate_size = 9216`, `dfly_enable_ihc = false`, `dfly_attn_causal = true`, `dfly_attn_post_proj_norm = true`, `dfly_rms_norm_eps = 1e-5`.
- `dfly_target_kv_layers = [25, 29, 33, 37, 41]`, `dfly_target_index_layer = [25, 29, 33, 37, 41]`, `dfly_target_index_topk = 2048`, `dfly_context_local_window = null` (`0`).
- `dfly_block_size = 8`, `dfly_mask_token_id = 120009`, `dfly_sample_from_anchor = true`, `dfly_mtp_fusion = "fuse012"` (`dfly_use_mtp_fuse012 = true`).
- `dfly_has_own_lm_head = false`, `dfly_enable_lm_head_fp32 = false`, `dfly_enable_hidden_correction = false`.
- `dfly_enable_logit_correction = true`, `dfly_logit_correction_rank = 128`, `dfly_logit_correction_intermediate_size = 3072`, `dfly_logit_correction_num_slots = 7`.
- `dfly_enable_confidence_head = true`, `dfly_confidence_head_with_lc = true`.

Exact checkpoint tensors under `model.dfly_layers.` (ALL `BF16`):
- **MTP Fusion (`fuse012`)**: `mtp_fusion.{enorm.weight [3072], hnorm.weight [3072], eh_proj.weight [3072, 6144], gate [3072], gate1 [3072], gate2 [3072]}`.
- **5 Decoder Layers (`0..4`)**:
  - `input_layernorm.weight [3072]`, `post_attention_layernorm.weight [3072]`
  - MLA (`32` heads, sparse RoPE $\theta = 10{,}000{,}000$, interleaved, NO indexer): `q_a_proj [1024, 3072]`, `q_a_layernorm [1024]`, `q_b_proj [8192, 1024]`, `kv_a_proj_with_mqa [576, 3072]`, `kv_a_layernorm [512]`, `kv_b_proj [14336, 512]`, `linear_gate [8192, 3072]`, `o_proj [3072, 8192]`, `post_proj_norm [3072]`, `learnable_sink_param [32]` (**BF16 on disk, cast to FP32 at load!**).
  - Dense SwiGLU MLP (**unclamped**, NO post-MLP sandwich norm): `mlp.{gate_proj [9216, 3072], up_proj [9216, 3072], down_proj [3072, 9216]}`.
- **Final Norm**: `final_norm.weight [3072]`.
- **Logit Correction (`rank=128`, `7` slots)**: `logit_correction.{hidden_norm.weight [3072], embed_norm.weight [3072], gate_proj.weight [3072, 6144], up_proj.weight [3072, 6144], down_proj.weight [128, 3072], out_proj.weight [120832, 128], slot_scale [7]}`.
- **Confidence Head**: `confidence_head.proj.{weight [1, 3200], bias [1]}` (`3200 = 3072 + 128`).

### 6.2 Exact `DFly2.1` Speculation Step Math (`dfly.py`, `dfly_speculator.py`, `dfly_inputs.py`)

Suppose target verification just accepted up to position `anchor - 1` (`source_row` in target batch), sampled bonus token `bonus_id`, and produced target final hidden state $h_{\text{target}} \in \text{BF16}^{3072}$ (output of target `model.norm`). We propose $N \in \{1..7\}$ draft tokens (e.g., $N = 5$ or $7$; `query_width = N` since `sample_from_anchor = true`):

1. **Query Block Construction**:
   - Token IDs: $\text{ids}[0..N-1] = [\text{bonus\_id},\ 120009,\ \dots,\ 120009]$ (`MASK = 120009`).
   - Positions: $\text{pos}[q] = \text{anchor} + q$ for $q = 0..N-1$.
   - Embed via shared target `embed_tokens`: $B[q] = \operatorname{embed}(\text{ids}[q]) \in \text{BF16}^{3072}$.
2. **MTP `fuse012` Injection**:
   $$f = \operatorname{eh\_proj}\!\left([\operatorname{RMSNorm}(B[0]; \gamma_{\text{enorm}}, 10^{-5})\ \Vert\ \operatorname{RMSNorm}(h_{\text{target}}; \gamma_{\text{hnorm}}, 10^{-5})]\right) \in \text{BF16}^{3072}$$
   $$B[0] \leftarrow B[0] + \text{gate} \odot f, \qquad B[1] \leftarrow B[1] + \text{gate1} \odot f\ (N>1), \qquad B[2] \leftarrow B[2] + \text{gate2} \odot f\ (N>2)$$
   *(Slots $q \ge 3$ stay pure `embed(120009)`.)*
3. **5-Layer Single-Stream Transformer Forward with Target KV/Index Aliasing**:
   - Standard single residual stream (`residual = h; h = residual + attn(norm(h)); h = h + mlp(norm(h))`, NO iHC!).
   - Draft layer $d \in \{0..4\}$ **aliases** target layer $T_d = [25, 29, 33, 37, 41][d]$'s `fp8_ds_mla` KV cache! It writes its $N$ query-block KV entries into slots `anchor .. anchor + N - 1` of target layer $T_d$'s KV cache (which will be cleanly overwritten by target layer $T_d$ during verification!).
   - **Reused Attention Indices** (`_build_dfly_reuse_indices_kernel`, padded width `round_up(2048 + N, 128) = 2176`):
     For query offset $q \in \{0..N-1\}$ at draft layer $d$:
     - Columns `0..2047`: target layer $T_d$'s top-k snapshot captured at `source_row`, filtered to `0 <= idx < anchor` (invalid → `-1`).
     - Columns `2048..2048+q`: causal self-block positions `anchor, anchor + 1, ..., anchor + q`.
     - Columns `2048+q+1 .. 2175`: `-1`.
   - After layer 4: $H_{\text{draft}}[0..N-1] = \operatorname{RMSNorm}(h + \text{residual};\ \gamma_{\text{dfly\_final}}, 10^{-5})$.
4. **Parallel Base Logits + Sequential Low-Rank Logit Correction + Confidence Head**:
   - Base logits via shared target `lm_head` in **BF16** (`dfly_enable_lm_head_fp32 = false`):
     $\text{base\_logits}[0..N-1] = H_{\text{draft}}[0..N-1] \cdot W_{\text{lm\_head,bf16}}^T \in \text{BF16}^{N \times 120832}$.
   - Set $\text{prev\_id} = \text{bonus\_id}$. For `step = 0 .. N - 1`:
     $$c_{\text{in}} = \left[\operatorname{RMSNorm}(H_{\text{draft}}[\text{step}]; \gamma_{\text{lc\_h}}, 10^{-5})\ \Vert\ \operatorname{RMSNorm}(\operatorname{embed}(\text{prev\_id}); \gamma_{\text{lc\_e}}, 10^{-5})\right] \in \text{BF16}^{6144}$$
     $$\text{low} = \operatorname{down\_proj}\!\left(\operatorname{silu}(c_{\text{in}} W_{\text{lc\_gate}}^T) \odot (c_{\text{in}} W_{\text{lc\_up}}^T)\right) \cdot \text{slot\_scale}[\text{step}] \in \text{BF16}^{128}$$
     $$\text{logits}[\text{step}] = \text{base\_logits}[\text{step}] + \text{low} \cdot W_{\text{lc\_out}}^T \in \text{BF16}^{120832}$$
     $$\text{conf}[\text{step}] = \sigma\!\left(\text{confidence\_head.proj}\!\left([H_{\text{draft}}[\text{step}] \Vert \text{low}]\right)\right) \in (0, 1)$$
     Sample $\text{draft\_token}[\text{step}]$ from $\text{logits}[\text{step}]$ (argmax for greedy), set $\text{prev\_id} = \text{draft\_token}[\text{step}]$.
   *(In TP=2, `lc.gate_up_proj` is ColParallel `3072→1536`, `lc.down_proj` is RowParallel `1536→128` + AllReduce, `lc.out_proj` is ColParallel `120832→60416` matching vocab-sharded `base_logits`!)*

### 6.3 Exact `hy_v4` Special Tokens, Stop Tokens & Chat Template Delimiters

Verified directly from `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, and `chat_template.jinja`:

| Token ID | Exact String | `special` | Role |
|---:|---|---:|---|
| `120000` | `<｜hy_start:opensource｜>` | `true` | BOS / turn start |
| `120001` | `<｜hy_middle:opensource｜>` | `true` | Role / content separator |
| `120002` | `<｜hy_pad:opensource｜>` | `true` | PAD token (`engram_pad_id`, skipped by Engram) |
| `120003..120005` | `<｜hy_fim▁hole｜>`, `<｜hy_fim▁begin｜>`, `<｜hy_fim▁end｜>` | `true` | FIM delimiters |
| `120008` | `<｜hy_EOT｜>` | `true` | End-of-text marker |
| **`120009`** | `<｜hy_place▁holder▁no▁120009｜>` | `true` | **`dfly_mask_token_id`** (DFly2.1 mask token!) |
| **`120025`** | `<｜hy_end:opensource｜>` | `true` | **EOS / Stop token (`eos_token_id = 120025`)** |
| **`120029`** | `<think:opensource>` | `false` | **Thinking begin delimiter** (NOTE `:opensource` suffix!) |
| **`120030`** | `</think:opensource>` | `false` | **Thinking end delimiter** |
| **`120033`** | `<tool_call:opensource>` | `false` | Single tool call begin (`<tool_call:opensource>{fn_name}...`) |
| **`120034`** | `</tool_call:opensource>` | `false` | Single tool call end |
| **`120035`** | `<tool_calls:opensource>` | `false` | Tool calls block begin |
| **`120036`** | `</tool_calls:opensource>` | `false` | Tool calls block end |
| **`120037`** | `<tool_response:opensource>` | `true` | Tool response begin |
| **`120038`** | `</tool_response:opensource>` | `true` | Tool response end |
| **`120039`** | `<｜reasoning_mode:opensource｜>` | `true` | Appended to system prompt: `<｜reasoning_mode:opensource｜>reasoning_effort:{high\|no_think}` |
| **`120040`** | `<arg_key:opensource>` | `false` | Tool argument key begin |
| **`120041`** | `</arg_key:opensource>` | `false` | Tool argument key end |
| **`120042`** | `<arg_value:opensource>` | `false` | Tool argument value begin |
| **`120043`** | `</arg_value:opensource>` | `false` | Tool argument value end |
| `120118..120124` | `<｜hy_{image,video}▁{start,end,pad,newline}:opensource｜>` | `true` | Multimodal vision tokens (`120120` image pad, `120124` video pad) |

- **Chat Turn Format** (`chat_template.jinja`):
  - System (synthesized if absent): `<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>{tools}{system_content}<｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜>`
  - User: `<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>{content}<｜hy_end:opensource｜>`
  - Generation prompt (`reasoning_effort="high"`): `<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>`
  - Generation prompt (`reasoning_effort="no_think"`): `<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>`
- **Tool Call Format**:
  `<tool_calls:opensource><tool_call:opensource>{name}<arg_key:opensource>{k1}</arg_key:opensource><arg_value:opensource>{v1}</arg_value:opensource></tool_call:opensource></tool_calls:opensource>`
- **Generation Defaults** (`generation_config.json`): `bos=120000`, `eos=120025`, `pad=120002`, `temperature=0.9`, `top_p=1.0`, `top_k=-1`.

---

## 7. Exact TP=2 VRAM & Host RAM Budget (`2× RTX 6000D` + `251 GiB` DDR5)

All byte totals below are verified against all 15 checkpoint safetensors headers (`diff = 0 bytes` across all `254,172` tensors).

### 7.1 Per-GPU VRAM Breakdown (`RTX 6000D = 85,651 MiB = 83.6436 GiB` each)

| Category | Total Checkpoint Bytes | TP=2 Rule | Per-GPU Bytes | Per-GPU GiB |
|---|---:|---|---:|---:|
| Routed Experts NVFP4 (41L × 512E) | `83,576,205,312` | Sharded ÷2 (TP or EP) | `41,788,102,656` | `38.9182` |
| Shared Experts NVFP4 (41L) | `326,468,568` | Sharded ÷2 | `163,234,284` | `0.1520` |
| Layer 0 Dense MLP NVFP4 | `71,663,640` | Sharded ÷2 | `35,831,820` | `0.0334` |
| MLA/SWA Sharded (`q_b`, `kv_b`, `gate`, `o`, `sink`) | `9,512,690,688` | Sharded ÷2 | `4,756,345,344` | `4.4297` |
| `embed_tokens` (BF16) | `742,391,808` | Sharded ÷2 | `371,195,904` | `0.3457` |
| `lm_head` (cast F32→BF16 matching vLLM) | `1,484,783,616` (F32 disk) | Sharded ÷2 (BF16) | `371,195,904` | `0.3457` |
| Engram Projections & Per-Head Norms (4L) | `188,755,968` | Sharded ÷2 | `94,377,984` | `0.0879` |
| MLA Replicated (`q_a`, `kv_a`, norms) | `413,263,872` | Replicated ×1 | `413,263,872` | `0.3849` |
| IndexPool Compressed Indexer (12L) | `62,555,136` | Replicated ×1 | `62,555,136` | `0.0583` |
| MoE Router (upcast BF16→FP32) + Latent Down/Up | `902,907,904` (+`128,974,848`) | Replicated ×1 | `1,031,882,752` | `0.9610` |
| iHC Weights (42L + `hc_head`, FP32) | `33,230,132` | Replicated ×1 | `33,230,132` | `0.0309` |
| Other Norms & Engram Replicated Biases/Norms/Map | `3,155,744` | Replicated ×1 | `3,155,744` | `0.0029` |
| **Subtotal — Text Backbone Weights (42L)** | — | — | **`49,124,371,536`** | **`45.7506`** |
| **DFly2.1 5-Layer Drafter** (`1.5061/2 + 0.0811`) | `1,704,230,480` | Sharded+Rep | **`895,647,152`** | **`0.8341`** |
| **Subtotal — All Model Weights (Backbone + DFly)** | — | *(+0.3457 if F32 `lm_head`)* | **`50,020,018,688`** | **`46.5848`** |
| **Sparse MLA KV Cache — `512K` (`524,288` tok, 12L)** | `12 × 524,288 × 656 B` | Replicated (`fp8_ds_mla`) | `4,127,195,136` | `3.8438` |
| **IndexPool Key Cache — `512K` (`131,072` grps, 12L)** | `12 × 131,072 × 132 B` | Replicated (`132 B/grp`) | `207,618,048` | `0.1934` |
| **SWA MLA KV Cache — Circular (`64` reqs × `1024` tok, 30L)** | `30 × 65,536 × 656 B` | Replicated (`fp8_ds_mla`) | `1,289,748,480` | `1.2012` |
| **DFly2.1 KV Cache** | `0` | Aliases Target `[25,29,33,37,41]` | `0` | `0.0000` |
| **TOTAL Weights + `512K` FP8 KV + IndexPool** | — | — | **`55,644,580,352`** | **`51.8231`** |
| **FREE VRAM HEADROOM PER GPU** | — | Out of `83.6436 GiB` | **`34,167,138,816`** | **`31.8205`** |

*(Alternative KV points for reference:
- **Naive non-evicted 512K SWA** (`30 × 524,288 × 656 B = 9.6094 GiB`): total `60.2313 GiB` → `23.41 GiB` free headroom.
- **Full `1M` (`1,048,576` tok) Sparse FP8 KV + IndexPool** (`8.0742 GiB`) + 64×1K SWA (`1.2012 GiB`): total `55.8602 GiB` → `27.78 GiB` free headroom!
- **Lossless BF16 KV (`1152 B/tok`) @ 512K** (12L Sparse `6.7500 GiB` + 64×1K SWA `2.1094 GiB` + IndexPool `0.1934 GiB`): total `55.6375 GiB` → `28.01 GiB` free headroom!)*

### 7.2 Host DDR5 RAM & BAR1 Budget (`251 GiB` Total / `232 GiB` Available)

| Host RAM Component | Exact Bytes | GiB | Notes |
|---|---:|---:|---|
| FP8 Engram Tables (`layers.{1,11,21,31}`, `weight` + `weight_scale_inv`) | `64,680,628,768` | `60.2385` | **Single NUMA-0 pinned host allocation** (`30.12 GiB` per TP half, or shared host buffer) |
| Engram Async `uint4` Pinned Mailbox Buffers (4L × 2 GPUs × 8K max chunk) | `~100,663,296` | `0.0938` | `8192 × 768 × 2 B` per layer/rank — eliminates UVA random-read stalls! |
| Vision Tower (`vit.*`) | `0` | `0.0000` | Skipped in text-only engine (`0.8692 GiB` on disk) |
| Host Metadata, Tokenizer, Staging & OS Headroom | `~1,073,741,824` | `1.0000` | — |
| **TOTAL Host RAM Used** | **`~65.86 GB`** | **`~61.33 GiB`** | **`~170.7 GiB` Host DDR5 RAM still free (`26%` of avail)!** |

> **GPU 1 `256 MiB BAR1` Hardware Constraint**: GPU 1 (`0000:61:00.0`) exposes only `256 MiB` BAR1 aperture (vs GPU 0's `128 GiB`). Therefore:
> 1. **NEVER** map large VRAM tensors over PCIe P2P BAR1 (`cudaDeviceEnablePeerAccess` direct loads across full activations/weights will exhaust 256 MiB BAR1). Use small fixed-size (`<= 32–64 MiB`) ring/staging buffers or host-staged NCCL/SHM collectives.
> 2. **NEVER** use CUDA UVA direct GPU-thread random reads into the `60.24 GiB` Engram host tables when CPU gather + DMA mailbox transfer fits in `< 16 MiB` pinned H2D staging buffers per layer!
