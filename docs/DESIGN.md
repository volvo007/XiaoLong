# XiaoLong — Hy4.1-flash SM120 Clean-Room C++/CUDA Inference Engine Architecture & Kernel Design (`DESIGN.md`)

**Target Model**: `Tencent-Hunyuan/Hy4.1-flash` (`Preyazz/Hy4.1-flash-NVFP4-EngramFP8`, `153.3294 GiB`, `15` safetensors shards, `254,172` tensors)  
**Target Hardware**: Dual-socket x86_64 Linux host (128C/256T AVX-512, `251 GiB` DDR5 RAM / `232 GiB` avail) + **`2× NVIDIA RTX 6000D` (`SM120`, `83.6436 GiB` VRAM each, `300W` power cap, PCIe Gen5 ×16, both on NUMA Node 0; GPU 0 BAR1 = `128 GiB` / ECC On, GPU 1 BAR1 = `256 MiB` / ECC Off)**  
**Canonical Math Specification**: [`docs/SPEC.md`](SPEC.md) — reconciled 1:1 across all equations, 4-stream iHC, sandwich norms, gated MLA, IndexPool FWHT + top-511+partial selection, `FLT_EPSILON` Engram, L0 `ws2` parity, DFly2.1 parallel mask-token drafter, and VRAM/RAM budgets.  
**Verified Baseline Metadata**: Checkpoint `config.json`, `hf_quant_config.json` & 15 safetensors headers

---

## 1. Executive Performance Targets & Verified Baseline Gap

Stock `vLLM` Config B (`vllm/vllm-openai:hy41-flash`, `TP=2`, `fp8_ds_mla`, `DFly N=5`, `300W` cap) established our measured ground-truth baseline on this exact dual-SM120 hardware:

| Metric | Stock `vLLM` (Config B, `300W`) | `XiaoLong` Target (`300W`) | Primary Architectural Levers |
|---|---:|---:|---|
| **Cold Prefill `64K`** | `9,745 tok/s` (`6.54 s`) | **`30,000–42,000 tok/s`** (`1.5–2.1 s`) | Tiled SM120 SWA (`30L`) + Zero-JIT `WF-RegQ16` IndexPool + Replicated-Dense SP2 (`7.4×` less PCIe) + PTX NVFP4 Grouped MoE |
| **Cold Prefill `256K`** | `8,782 tok/s` (`29.1 s`) | **`28,000–38,500 tok/s`** (`6.6–9.1 s`) | Zero DeepGEMM `nvcc` JIT (`81 → 0`), L2-slab `WF-RegQ16` FP8 indexer, SP2 |
| **Cold Prefill `490K`** | `7,835 tok/s` (`62.5 s`) | **`25,000–34,500 tok/s`** (`14.2–19.6 s`) | Same + streaming top-511 compaction (zero `4 GiB` logits buffer!) |
| **Warm `64K` Prefix-Hit TTFT** | `198 ms` | **`12–30 ms` (`< 50 ms`)** | C++20 zero-Python scheduler, Radix `64`-tok KV tree, circular SWA snapshot |
| **Decode `C=1` (`M=1` pure / `DFly N=5`)** | `160–190 tok/s` (`DFly N=5`) | **`145–165` (`M=1`) / `280–360+ tok/s` (`DFly N=5`)** | Custom SM120 NVFP4 Warp-GEMV + TP2 half-read Attention + `M<=8` Fused MLA + `5 µs` BAR1-safe P2P + Multi-Segment CUDA Graphs |
| **Cold Engine Startup** | `4m 31s` (`271 s`) | **`< 15 s`** | Zero-copy `mmap` safetensors + parallel NUMA-0 Engram load + zero runtime JIT |
| **GPU 1 BAR1 Usage** | Unbounded IPC risk | **`<= 28 MiB` (`< 11%` of `256 MiB`)** | Fixed P2P staging rings; weights & KV cache are **never** P2P/IPC-mapped |

---

## 2. Blackwell SM120/SM121 Kernel & Runtime Design Principles

Every critical subsystem is implemented cleanly in standalone C++17/CUDA for `Hy4.1-flash`:

### 2.1 Blackwell SM120/SM121 Block-Scaled Kernel Patterns
1. **Blackwell SM120/SM121 Hardware Safety Gates**:
   - **Zero odd-UR `LDGSTS`**: NEVER attach `.L2::cache_hint` 64-bit descriptors to `cp.async`; `ptxas` allocates odd uniform register descriptors (`LDGSTS ... desc[UR<odd>]`) that trigger Blackwell faults. Always emit plain `cp.async.cg.shared.global [%0], [%1], 16;`, and restrict `createpolicy.fractional.L2::evict_{first,last}` to regular `ld.global.nc.L2::cache_hint` loads.
   - **Strict `0 LOCAL / 0 STACK` SASS spill gate**: Run `cuobjdump --dump-resource-usage` + `cuobjdump --dump-sass` in CI (`make audit_sass`) to enforce zero register spills and zero odd-UR `LDGSTS` across every active kernel.
   - **Immutable `cublasLtMatmulDesc_t` cache + 16× 4 MiB rotating workspace slices**: Never mutate `A_SCALE_POINTER`/`B_SCALE_POINTER` on an in-flight descriptor (causes `Xid 13` races). Key an immutable open-addressed cache on `(kind, d_W_swz_sc, d_A_swz_sc)`, disable `CUBLASLT_REDUCTION_SCHEME_INPLACE` for bit-determinism, autotune Top-16 heuristics **once at boot**, and rotate across `16 × 4 MiB` slices of a `64 MiB` workspace to eliminate Blackwell PDL workspace aliasing.
   - **Exact `128×4` `VEC16_UE4M3` Scale-Factor Swizzle** (`np4_swizzle_scales_kernel`): Pre-swizzle NVFP4 `weight_scale` tensors at load time into `[ceil(N/128), ceil((K/16)/4), 512]` (`dst_off = (rt * kb_pad_4 + kt) * 512 + r_lane * 16 + r_grp * 4 + k_in`).
2. **Custom SM120 NVFP4 Warp-GEMV (`M = 1..12`)**:
   - `ntc_cvt_e2m1x2_f16`: Single-instruction Blackwell hardware unpack `cvt.rn.f16x2.e2m1x2 %0, b;` (zero SMEM LUT bank conflicts).
   - `ntc_gemv_nvfp4_fp8_multi_kernel`: 4 warps/CTA (1 warp/output row), 1 lane loads `uint2` (`8 B = 16` E2M1 nibbles) + `1 B` linear `UE4M3` scale = **exact 1 NVFP4 group-16 block per lane**, `L2::evict_first` on weights, `__hfma2` inner loop + FP32 outer `fmaf` per group-16 block.
3. **Zero-Host-Sync GPU CSR + Expert-Level LPT + Persistent PTX Block-Scaled MoE**:
   - `np4_moe_build_csr_chunks_kernel`: Single-CTA GPU histogram → CSR offsets + 5-tier Expert-Level LPT chunked worklist (heaviest experts first, sibling chunks adjacent for L2 multicast; separates heavy chunks `cnt > 64` from thin chunks `cnt <= 64`).
   - Dual-tile grouped W1+W3+Clamped-SwiGLU(`limit=10.0`)+NVFP4-Requant (`256×64` heavy + `64×64` 3-CTA/SM thin) + register-hoisted resident W2 (`np4_moe_resw2_mxfp8_fp4_256n_kernel`) with `red.global.add.noftz.v4.bf16x2` (or associative SWAR 2×28-bit `red.global.add.u64`).
4. **`WF-RegQ16` 16-Warp Q-in-Registers Indexer & Single-CTA Exact 3-Level Radix Top-K**:
   - `wf_idx_q16_regq_mxfp8_top512_kernel`: 16 warps (`512` threads) each hold one query permanently in registers while 2-stage `cp.async` streams 64-key tiles into SMEM (`16×` K-multicast, `< 28 KiB` SMEM, zero score-matrix SMEM).
   - `nr_top512_radix_exact_kernel`: Single-CTA 3-pass radix histogram (`11+11+10 = 32` bits over IEEE-754 order-preserving `u32` keys) + smallest-index tie-breaking + canonical ascending bitonic sort (`0` spills, `12 KiB` SMEM) — parameterized for `K = 511` complete IndexPool groups!
5. **Tiled MQA/MLA with `attn_sink` & Stage-Then-Commit SWA Ring**:
   - Exact online-softmax sink init: `rm = attn_sink[h] * kLog2E; rl = 1.0f;` with `ex2.approx.ftz.f32` and `nr_safe_inv_l` denominator guard.
   - Race-free 2-stage circular SWA ring update: quantize current chunk → attend over `(ring_prev ∪ cur)` → commit trailing rows to ring (`nr_swa_kv_commit_staged_batch_kernel`).
6. **Zero-Copy Direct HF `*.safetensors` Loader & Streaming Tool Parser**:
   - Direct `mmap(..., MAP_PRIVATE)` of unmodified HF shards (`madvise(MADV_SEQUENTIAL)` during load, `MADV_DONTNEED` after upload), plus zero-latency lookahead streaming `<think:opensource>` / `<tool_call:opensource>` parser.

### 2.2 BAR1-Safe Sentinel P2P Collective Patterns
1. **BAR1-Safe Fixed-Footprint 3-Stage `0xFFFFFFFF`-Sentinel P2P Collective**:
   - Fixed `8 MiB` 3-stage P2P ring using `st.relaxed.sys.global.v4.u32` + `ld.volatile.global.v4.u32` + `__nanosleep(64)` + `0xFFFFFFFF → 0x7FFF7FFF` sentinel sanitization (`dirty_stage = (stage + 2) % 3`).
   - **Zero NCCL host thread, 100% CUDA-Graph-capture-safe, 0-ULP exact-BF16**, and fuses post-AllReduce sandwich RMSNorm + iHC post-scatter (`p2p_bf2_burst_mhc_fused_kernel`).
2. **Canonical CUDA Graph Buckets & Multi-Slot Batching**:
   - Fixed canonical token buckets `CANON_M = {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64}` with dummy pad slot; FNV-1a `cache_salt`/`prompt_cache_key` prefix isolation.

### 2.3 Vectorized `uint4` Async Host Mailbox Patterns
1. **Vectorized `uint4` Mapped-Host Mailbox**:
   - 64B cache-line separated `DoorbellLine` / `DoneLine` / `AbortLine`, `st.release.sys.global.u64` / `ld.acquire.sys.global.u64`, `%globaltimer` timeout watchdog, and 16B `uint4` vectorized staging (`502 ms → 3.55 ms` on PCIe Gen5!).
2. **SM120 PCIe Gen5 DMA & Precision Gate Lessons**:
   - NUMA-0 pinned Copy Engine DMA sustains **`57.5 GB/s` (`93.4%` PCIe Gen5 ×16 line rate)**; hard precision gate (`ΔNLL <= 0.005`) for any opt-in FP8 attention-projection turbo path.

---

## 3. Verified Dual-SM120 Hardware, Toolchain & NVFP4 GEMM Strategy

### 3.1 Verified Hardware & Toolchain Matrix

| Dimension | Linux Host (`/usr/local/cuda-12.8`) | Container (`vllm/vllm-openai:hy41-flash`) | Design Implication |
|---|---|---|---|
| **CPU & RAM** | Dual-socket x86_64 (128C/256T, AVX-512 `bf16/vbmi/vnni`), `251 GiB` DDR5 (`232 GiB` avail) | Shared host | Pin Engram tables + gather pool strictly to **NUMA Node 0** (`CPUs 0-63, 128-191`) |
| **GPU 0 (`41:00.0`)** | RTX 6000D (`SM120`, `83.6436 GiB`, `300W`, ECC On, **BAR1 `128 GiB`**, NUMA 0) | Same | Full BAR1; hosts Rank-0 Vision (if enabled later) |
| **GPU 1 (`61:00.0`)** | RTX 6000D (`SM120`, `83.6436 GiB`, `300W`, ECC Off, **BAR1 `256 MiB`**, NUMA 0) | Same | **HARD CONSTRAINT**: total P2P-mapped VRAM per GPU **`<= 28 MiB`**! |
| **GPU 0 ↔ GPU 1 Link** | **`NODE`** (same Socket-0 root complex, PCIe Gen5 ×16, ~55 GB/s/dir) | Same | Direct P2P over Socket-0 PCIe without crossing UPI/xGMI |
| **Compiler & CUDA** | `nvcc 12.8.93` (`-arch=sm_120a`), `g++ 12.3.0`, `cmake 3.22`, `ninja`, `make` | **`nvcc 13.0.88`** (`-arch=sm_120a`), `g++ 13.3.0`, `make` (**no `cmake`**) | Primary build system = **standalone GNU `Makefile`** (works bare-metal CUDA 12.8 AND CUDA 13.0 container!) |
| **`cuBLASLt` NVFP4** | `libcublasLt.so.12.8.4.1`: `CUDA_R_4F_E2M1=33`, `VEC16_UE4M3=1`, `A_SCALE_MODE=31` | `libcublasLt.so.13`: identical NVFP4 enums + newer SM120 heuristics | Prefer building/running with CUDA 13.0 `libcublasLt.so.13` (fallback compatible with host CUDA 12.8!) |
| **NCCL & CUTLASS** | **No host `libnccl`**, no standalone CUTLASS | `libnccl.so.2` in Python site-packages, no `/usr/local/include/cutlass` | **Zero CUTLASS dependency, zero hard NCCL dependency!** Custom BAR1-safe P2P + custom PTX NVFP4 kernels |

### 3.2 Exact `Hy4.1-flash` Weight Inventory, iHC/Sandwich/Gated Topology & NVFP4 Scope (`SPEC.md` §1–2)

Per `SPEC.md` (audited across all `254,172` checkpoint tensors, `0 B` unmatched):
- **4-Stream `iHC` Backbone (`[T, 4, 3072]` BF16)**: Initialized by broadcasting `embed_tokens` across `4` streams. Every layer wraps attention in `hc_attn_layer.hc_pre` → `input_layernorm` → `self_attn` → **`post_proj_norm`** → `hc_post`, and wraps MLP in `hc_mlp_layer.hc_pre` → `post_attention_layernorm` → `mlp` → **`post_fc2_norm` (L0) / `combine_output_norm` (L1..41)** → `hc_post`. After Layer 41, `model.hc_head` merges `[T, 4, 3072] → [T, 3072]` before `model.norm` and `lm_head`. All `iHC` weights are **FP32** (`hc_magnitude = 2.0`, `hc_eps = 1e-6`, norm `eps = 1e-5`).
- **Elementwise Gated MLA (`gated_mla=true`)**: All 42 backbone layers AND all 5 DFly layers compute `attn_out *= sigmoid(linear_gate(x_norm))` (`[H * 256, 3072]` BF16) immediately before `o_proj`.
- **Selective NVFP4 Scope (`hf_quant_config.json`)**: **ONLY** Layer 0 Dense MLP (`3` linears, `0.0667 GiB`), 41L Shared Experts (`123` linears, `0.3040 GiB`), and 41L×512 Routed Experts (`62,976` linears, `77.8364 GiB`) are NVFP4 (`W4A4` group-16, low nibble = even `k`, `weight_scale_2` is direct decode multiplier). ALL 42L `self_attn*` (`9.2443 GiB`), `compressed_indexer` (`0.0583 GiB`), router + latent down/up (`0.8409 GiB`, router upcast to FP32), iHC (`0.0309 GiB`), Engram proj (`0.1780 GiB`), DFly2.1 (`1.5872 GiB`), `embed_tokens` (`0.6914 GiB`), and `lm_head` (`1.3828 GiB` F32 on disk, loaded **BF16** by vLLM for `BF16×BF16→FP32` target / `BF16` DFly) are unquantized!
- **Critical `TVD=0` NVFP4 & SwiGLU Invariants (`SPEC.md` §2.3 & §5)**:
  1. **Single per-layer MoE `input_scale`**: All 512 routed experts in layer $L$ share one identical `w13_input_scale[L]` and one `w2_input_scale[L]`, and `gate_proj.ws2 == up_proj.ws2` for every shared and routed expert (`0` mismatches). Thus `X_lat` is quantized to NVFP4 **once per token** before expert routing dispatch!
  2. **Layer 0 Dense MLP `ws2` quirk**: `layers.0.mlp.gate_proj.weight_scale_2 = 0.0003923688782379031` ≠ `up_proj.weight_scale_2 = 0.0003618513001129031` (`+8.43%`). Stock vLLM fuses `gate_up` using `max(ws2_gate, ws2_up)`. Our engine supports exact separate `ws2` AND a `--vllm-l0-max-ws2` (`EngineOptions::vllm_l0_max_ws2`) parity toggle for exact layer-by-layer oracle debugging!
  3. **Clamped SwiGLU (`10.0`) on Routed Experts ONLY**: `silu(min(g, 10.0)) * clamp(u, -10.0, 10.0)` applies **only** to the 512 routed experts; Dense L0, 41L Shared Experts, and 5L DFly2.1 use **unclamped** SwiGLU!
  4. **Alignment Gift**: Under TP2 (`N_local = 768`, `K = 1536`), every NVFP4 dim (`13824, 6912, 3072, 1536, 768`) is an **exact multiple of `128`**, matching `cuBLASLt` `VEC16_UE4M3` (`N % 128 == 0, K % 64 == 0`) and PTX `m16n8k64` with zero padding waste!

### 3.3 Chosen NVFP4 (`W4A4`) & BF16 GEMM Path Decision Table

| Regime & Operation | Matrix Dimensions (Per GPU) | Selected Fastest / Lowest-Risk Path | Why Alternatives Were Rejected |
|---|---|---|---|
| **Dense NVFP4 Prefill** (`M >= 16`: L0 MLP, 41L Shared Experts) | `N ∈ {768, 1536, 6912, 13824}`, `K ∈ {1536, 3072, 6912, 13824}` | **`cuBLASLt` Block-Scaled NVFP4** (`CUDA_R_4F_E2M1` + `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`) with immutable desc cache + 16× 4 MiB WS ring + `128×4` pre-swizzled scales + `alpha = input_scale * weight_scale_2` | Zero CUTLASS dependency; ~90%+ SM120 FP4 Tensor Core peak on CUDA 12.8 & 13.0 |
| **Routed MoE NVFP4 Prefill** (`41L × 512E`, `M_chunk = 4096..8192`) | Per-expert fused `W13 [1536, 1536]` (`N_local=768×2`), `W2 [1536, 768]` | **Phase 1**: Active-expert `cuBLASLt` loop (`TVD=0` oracle). **Phase 2**: **Zero-Host-Sync GPU CSR + Expert-LPT + Custom SM120 PTX `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`** persistent dual-tile kernels (`1` launch all 512 experts `W13+ClampedSwiGLU+Requant`, `1` launch `W2+WeightedAccum`)! | Per-expert `cuBLASLt` = `41,984` launches/chunk (`>130 ms` overhead + host sync); CUTLASS not installed. PTX `mxf4nvf4` packs 4 UE4M3 scales/K=64 into one `u32` reg! |
| **NVFP4 Decode (`M = 1..8`)** (L0 MLP, Shared, Routed MoE) | Bandwidth-bound (`3.5–15 FLOP/B` << `600 FLOP/B` ridge) | **Custom SM120 NVFP4 Warp-GEMV / Small-M Kernel** (`cvt.rn.f16x2.e2m1x2` register unpack + `UE4M3` group-16 + `L2::evict_first` + fused `W1+W3+SwiGLU(clamped?10.0:inf)`), zero `cuBLASLt` overhead, 100% CUDA-Graph-safe | `cuBLASLt` launch + scale-swizzle overhead dominates at `M<=8`; warp-GEMV hits ~90% GDDR7 peak (`~1.5 TB/s`) |
| **BF16/FP32 Linear Prefill** (42L `self_attn*`, Latent Down/Up, FP32 Router, Engram Proj) | `M_sp = 4096`, `N, K ∈ [512..28672]` | **`cuBLASLt` BF16→BF16/FP32** (and FP32×FP32 for `mlp.gate` router & `iHC` `hc_fn`). Opt-in `--attn-proj-fp8` (`MXFP8`/`FP8` on `linear_gate`/`o_proj`/`q_b`/`kv_b`, gated `ΔNLL <= 0.002`) lifts 64K prefill `~31.8K → ~42.2K tok/s` | Exact BF16/FP32 guarantees `TVD=0` vs golden oracle in Phase 1–2; opt-in FP8 cleanly unlocks `40K+` tier |
| **BF16/FP32 Linear Decode (`M = 1..8`)** (`self_attn*`, DFly2.1, `lm_head`) | `M = 1..8` bandwidth-bound | **Custom BF16 Warp-GEMV (`uint4` 16B loads, `L2::evict_first`)** + fused Dual-`q_a/kv_a` & fused `linear_gate` (`cuBLASLt` for `M > 8`); `lm_head` BF16→FP32 (target) / BF16→BF16 (DFly) matching `SPEC.md` §0.10 | Cuts launch count `2×` and achieves `> 90%` GDDR7 bandwidth inside CUDA Graphs |

---

## 4. The 4 Core Performance Breakthroughs

```mermaid
flowchart LR
    subgraph Host["Host DDR5 (NUMA Node 0, 251 GiB)"]
        ENGRAM["FP8 Engram Tables\n60.24 GiB mlock\n4L x 165M x 96B + BF16 inv_scale"]
        CPUW["NUMA-0 AVX-512 Workers\n(CPUs 0..15)\nExact Hash + Gather -> uint4 Mailbox"]
        HTTP["C++20 epoll HTTP/SSE\nRadix Prefix Cache + Batcher"]
        ENGRAM --> CPUW
    end

    subgraph GPU0["GPU 0: RTX 6000D (SM120, BAR1=128 GiB, NUMA 0)"]
        G0_ATTN["Prefill SP2: All 64/32 Heads (M/2)\nDecode TP2: 32/16 Heads\nFlashSWA-2 + WF-RegQ16 FWHT + SparseMLA\n+ 4-Stream iHC + GatedMLA + SandwichNorm"]
        G0_MOE["LatentMoE TP2 (N/2=768)\nPTX mxf4nvf4 Prefill / Warp-GEMV Decode"]
        G0_KV["fp8_ds_mla KV (656B/tok) + IndexPool (132B/4tok)\n+ 30L Circular SWA-512 Rings"]
        G0_P2P["Fixed 28 MiB P2P Staging Ring\n(8M Dec + 16M Pref + 4M Ctrl)"]
    end

    subgraph GPU1["GPU 1: RTX 6000D (SM120, BAR1=256 MiB, NUMA 0)"]
        G1_ATTN["Prefill SP2: All 64/32 Heads (M/2)\nDecode TP2: 32/16 Heads\nFlashSWA-2 + WF-RegQ16 FWHT + SparseMLA\n+ 4-Stream iHC + GatedMLA + SandwichNorm"]
        G1_MOE["LatentMoE TP2 (N/2=768)\nPTX mxf4nvf4 Prefill / Warp-GEMV Decode"]
        G1_KV["fp8_ds_mla KV (656B/tok) + IndexPool (132B/4tok)\n+ 30L Circular SWA-512 Rings"]
        G1_P2P["Fixed 28 MiB P2P Staging Ring\n(< 11% of 256 MiB BAR1!)"]
    end

    CPUW -->|"Async PCIe Gen5 uint4 H2D\n(99.9% overlapped L-1..L-10)"| G0_ATTN
    CPUW -->|"Async PCIe Gen5 uint4 H2D"| G1_ATTN
    G0_P2P <-->|"NODE PCIe Gen5 x16 (~55 GB/s/dir)\nSP2: 672 MiB/8K (7.4x < vLLM)\nDecode: 5 us sentinel P2P"| G1_P2P
    HTTP --> G0_ATTN
```

### 4.1 Breakthrough 1 — Native SM120 Tiled Multi-Query SWA (`window=512`, `H=64`) + `learnable_sink` + `gated_mla` Prefill

**Root Problem in Stock `vLLM`**: Because `learnable_sink=True`, vLLM forces `supports_dense_mha_prefill = False`, trapping all **30 SWA layers** (`H = 64` heads, $\theta = 10{,}000$, `window = [511, 0]`) in `q_len=1` decode MQA (`flashinfer_trtllm_batch_decode_with_kv_cache_mla(q.unsqueeze(1))`). Each of `8,192` prefill queries re-reads `512` FP8 KV rows (`41.4 GB` wasted per chunk) plus `_window_indices_kernel` materialization.

**Dual-Regime SM120 Architecture**:
1. **Prefill Regime (`M_sp > 256`): Unabsorbed Tiled `FlashSWA-2` (`D_qk = 256, D_v = 256`, `64` Heads + Exact `learnable_sink` + Fused `gated_mla`)**:
   - **Why Unabsorbed Wins by `1.60×` Fewer FLOPs**: Expanding `K_nope, V` via one `cuBLASLt` BF16 GEMM (`[N_kv, 512] × [512, 28672]`) costs `29.4M FLOPs/tok` (`~0.40 ms`), reducing attention core FLOPs from `71.3M` (`D=576/512` absorbed) to `33.6M` (`D=256/256`, **`2.13×` less attention compute**, total `63.0M` vs `100.7M = 1.60×` faster!). Sub-chunking `M_sub = 2048` caps transient `K, V` scratch at `<= 140 MiB`.
   - **Exact Prefix Continuity**: Any `<= 512` prefix tokens in the slot's circular `fp8_ds_mla` SWA ring are dequantized (using exact 4× pow2 FP32 scales per 128-dim tile, `SPEC.md` §3.4) into leading rows `[0..n_prev)` before `kv_b_proj`, ensuring `TVD=0` between cold and prefix-hit chunks.
   - **Tile Geometry (`swa_prefill_fa2_sink_sm120_kernel`)**:
     - Grid: `(ceil(M_sub / 64), H_local)` (`H_local = 64` in SP2), Block: `256` threads (`8` warps → `Q_TILE = 64, K_TILE = 64`), SMEM `64 KiB` XOR-swizzled (`0` spills, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`).
     - Softmax scale `s = 0.0625f` (`1/sqrt(256)` exact power of 2!), interleaved RoPE on last 64 dims (`[192:256]`, $\theta = 10{,}000$).
     - **O(1) Sliding-Window Tile Skipping**: Only loops KV tiles overlapping `[max(0, q_block_start - 511), q_block_end]` (`8–9` KV tiles per Q-block regardless of context length; zero index buffer!).
     - **Exact `+sink_h` Online Softmax Init**: `m_i = learnable_sink_param[h] * kLog2E; l_i = 1.0f;` (`ex2.approx.ftz.f32`, `SPEC.md` §3.1.5 — positive sign `+sink_h`, zero value vector, `0` extra branches!).
     - **Fused Elementwise `gated_mla` Epilogue**: Multiplies `bf16(fp32(O_acc / l_i) * sigmoid(fp32(linear_gate[m,h,d])))` directly on store before `o_proj` → `post_proj_norm` → `hc_attn_layer.hc_post`, eliminating a `[M_sub, 16384]` BF16 DRAM round-trip per SWA layer!
     - **2-Stage Race-Free Circular SWA Ring Commit**: Quantizes current chunk's `(c_kv[512], k_pe[64])` to `656 B/tok` `fp8_ds_mla` and commits into the slot's circular `1024`-token SWA ring buffer (`64` reqs × `1024` tok × `30L` × `656 B = 1.2012 GiB/GPU`, matching `SPEC.md` §7.1!).
2. **Short-Prefill / Decode Regime (`M <= 256`): Absorbed Multi-Query SWA (`D_qk = 576, D_v = 512`)**:
   - Reads `fp8_ds_mla` (`656 B/tok`) directly without expanding `512` prefix rows via `kv_b_proj`; `Q_TILE = 16` queries share `97.1%` identical keys across all `64` heads (`1,024×` KV reuse!).
   - **Projected SWA Prefill Time (`30L`, `8,192` tok across 2 GPUs)**: **`~28.5 ms`** (vs `>200 ms` in stock vLLM — **`~7×` speedup**!).

### 4.2 Breakthrough 2 — Zero-JIT Tiled `IndexPool` Compressed Indexer (Gated Softmax-4 + 128-pt FWHT + `WF-RegQ16`) + Single-CTA Exact Radix Top-511 + Tiled Sparse MLA (`+sink`)

**Root Problem in Stock `vLLM`**: DeepGEMM templates `sm120_paged_mqa_logits_metadata<kBatchSize, ...>`, triggering **`81` live `nvcc` compiles (`~76 s`)** across `256K–490K` contexts and requiring a **`4 GiB` logits buffer** (`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=4096`).

**Zero-JIT 4-Stage Pipeline Across the 12 Sparse Layers (`{0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}`, `H=32`, $\theta = 10{,}000{,}000$) — 100% Aligned with `SPEC.md` §3.3**:
1. **Stage A — Per-Token Key + Tail Ring + Fused Ratio-4 Gated Softmax Pooling + 128-pt FWHT (`hy_idx_pool_fwht_quant_kernel`)**:
   - Computes `k_tok = RMSNorm(x @ W_tok_key^T; eps=1e-5)` (`[128]` BF16) and updates the per-request circular `tail_cache` (`ring = 16` slots × `131` FP32 = `128` dims + `3` M-RoPE coords).
   - For every newly completed 4-token group $g = \{4g, 4g+1, 4g+2, 4g+3\}$:
     - Runs FP32 `V_r = K_raw[r] W_key_val^T` and `G_r = K_raw[r] W_key_gate^T` (`[128, 128]` FP32 weights), channel-wise `softmax_r(G_r + intra_group_ape[r])` weighted sum → FP32 `key_norm` (`eps=1e-5`) → **explicit BF16 round** (`SPEC.md` §3.3 Step B.3!).
     - Immediately executes **`_rotate_fwht_quantize` in registers** (`1` warp = `32` lanes × `4` elements = `128` dims!):
       - Interleaved RoPE at **group-start position `pos(4g)`** on lanes `[64:128]` (`r0` even, `r1` odd, BF16 rounded).
       - Exact radix-2 128-point **orthogonal FWHT** (`FWHT32` via 5 `__shfl_xor_sync` butterfly stages on `[a0, a1, r0, r1]` + 2 cross-block combine steps × `1/sqrt(128)` — **`0` SMEM, `0` spills, `~25` cycles!**).
       - Power-of-2 FP8 E4M3FN quantization (`scale = 2^ceil(log2(max(amax, 1e-4)/448.0))`), writing directly into SM120's **field-split 64-group `IndexPoolCache` page** (`8,448 B/page`: `[0:8192)` `FP8[64, 128]`, `[8192:8448)` `FP32[64]` → `132 B/group = 33 B/tok`!).
   - Query heads `q_idx [T, 16, 128]` (from `query_projection(q_c)`) execute the **exact same register-resident `_rotate_fwht_quantize` kernel** at `pos(t)`, outputting `q_fp8 [T, 16, 128]` + `q_scale [T, 16]` FP32 and `w_eff[t, h] = head_w[t, h] * q_scale[t, h] / sqrt(2048)`!
2. **Stage B — `WF-RegQ16` Zero-JIT Tiled FP8 Indexer + Single-CTA Exact Radix Top-511 (`hy_idx_regq16_top511_kernel`)**:
   - **16-head SM120 FP8 MMA Q-in-registers design** (`16` query heads × `128` FWHT dims)!
   - `512` threads (`16` warps = `Q_TILE = 16` queries/CTA). Each warp holds its entire `q_fp8[16, 128]` in **ONLY `16` `u32` registers/lane** (`0` spills!), while 2-stage plain `cp.async.cg.shared.global` streams 64-group tiles from `IndexPoolCache` pages (`16 KiB` FP8 + `256 B` FP32 scales per stage, `< 26 KiB` total SMEM, `16×` K-multicast!).
   - Evaluates exact `L(t, g) = k_scale[g] * sum_{h=0..15} w_eff[t, h] * ReLU(q_fp8[t,h] · k_fp8[g])` over strictly earlier complete groups `g ∈ [0, floor(pos(t)/4))` via SM120 FP8 MMA (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`).
   - **Zero `4 GiB` Logits Buffer & Zero JIT**:
     - Prefill streams directly with running threshold `my_tau` + CTA-collaborative bitonic-512 compaction to emit **top-`511` complete group IDs sorted ascending** (`[M, 511] int32`, fixed `~16 MiB` scratch even at `512K` context, arbitrary `M = 1..8192` with **`0` `nvcc` template compiles!**).
     - Decode / `c_len <= 32,768` runs **`hy_top511_radix_exact_kernel`** (single-CTA 3-level `11+11+10` IEEE-754 radix histogram + ascending-index tie-break + canonical ascending bitonic sort — `1` CTA/query, `0` spills, `~15 µs`!).
3. **Stage C — Zero-Expansion Group + Partial Tail Address Resolution**:
   - At Sparse MLA CTA entry, pre-resolve the **sorted `<= 511` complete groups** (`<= 2,044` tokens: `[4g..4g+3]` inside `pg = page_table[g >> 4]`) **PLUS the mandatory current partial group `[4 * floor(pos/4) .. pos]` (`1..4` tokens, inclusive of self!)** into `sm_grp_eidx[512]` (`2 KiB` SMEM) — exact 1:1 match to `SPEC.md` §3.3 Step E (total `<= 2048` KV tokens, no separate local-window union, zero `[M, 2048]` Triton buffer!).
   - Note: For the 5 DFly target layers `[25, 29, 33, 37, 41]`, save the final token's `[511]` sorted group snapshot (+ `pos`) into a tiny per-slot DFly snapshot buffer (`5 × 512 × 4 B = 10 KiB/slot`) for zero-cost DFly2.1 reuse!
4. **Stage D — Tiled 32-Head Absorbed Sparse MLA (`+sink`, `fp8_ds_mla`) Prefill Kernel (`hy_sparse_mla_prefill_sm120_kernel`)**:
   - `1 CTA = 1 query × ALL 32 heads` (`256` threads = `8` warps), reading `fp8_ds_mla` (`656 B/tok`: `512B` FP8 + `16B` 4× pow2 FP32 scales + `128B` BF16 `k_pe`) in contiguous 4-token group bursts with `L2::evict_last` (adjacent prefill queries share `75–90%` of top-511 groups in RTX 6000D's L2 cache!).
   - Exact `s = 0.0625f`, `m_i = sink_h * kLog2E, l_i = 1.0f`, FP32 accum → `O_latent [M, 32, 512]` → `cuBLASLt` batched `W_UV` (`[32, 512, 256]`) → fused `sigmoid(linear_gate)` → `o_proj` → `post_proj_norm` → `hc_attn_layer.hc_post`.
   - Short-prefix fast path (`pos < 2048`): skips top-511 completely (all causal tokens `0..pos` selected) via multi-query `Q_TILE = 16` dense absorbed MLA.

### 4.3 Breakthrough 3 — GPU 1 `256 MiB BAR1`-Safe Hybrid Replicated-Dense / TP2 / SP2 Communication

**Hardware Reality (`lspci` + `nvidia-smi topo -m`)**: Both RTX 6000Ds sit on **NUMA Node 0** (`NODE` PCIe Gen5 ×16, `~55 GB/s` full-duplex each direction). GPU 0 has `128 GiB` BAR1, while **GPU 1 exposes only `256 MiB` BAR1** (`VGA compatible controller`).

#### 1. Strict Fixed `28 MiB` P2P BAR1 Budget Per GPU (`< 11%` of GPU 1's `256 MiB`)
We enable P2P ONLY for **three tiny, pre-allocated contiguous staging slabs** (and assert `bar1_used_mib(gpu1) < 64` including driver baseline at boot and in CI):

| P2P Staging Slab (Per GPU) | Size | Purpose & Protocol | CUDA Graph Safe? |
|---|---:|---|:---:|
| **`p2p_dec_ring`** (3-stage `0xFFFFFFFF`-sentinel) | **`8.0 MiB`** | Decode & small-batch (`M <= 64`) TP2 AllReduce (`[M, 3072]` or `[M, 1536]` BF16, or Phase 1 Engram `[M, 15360]`). 3 stages × `2.67 MiB`. Direct `st.relaxed.sys.global.v4.u32` + `ld.volatile.global.v4.u32` + `__nanosleep(64)`. **`~4–6 µs` latency!** | **YES (100%)** |
| **`p2p_pref_pipe`** (4-slot × `4 MiB` pipeline) | **`16.0 MiB`** | Prefill SP2 KV/IndexPool exchange & LatentMoE NVFP4-AG / BF16-RS. Streams arbitrary payloads in `<= 4 MiB` pipelined chunks via async Copy Engine (`cudaMemcpyPeerAsync` on `comm_stream`) + device release/acquire flags. | N/A (eager prefill) |
| **`p2p_ctrl_slab`** (flags, epochs, argmax/top-k) | **`4.0 MiB`** | Monotonic epoch counters, release/acquire sync flags, TP2 `lm_head` argmax & Top-64 logits exchange. | **YES (100%)** |
| **TOTAL P2P-Mapped VRAM / GPU** | **`28.0 MiB`** | **`10.9%` of GPU 1's `256 MiB` BAR1!** Weights, KV cache, and scratch are **NEVER** IPC-exported or P2P-mapped! | — |

*(Fallback: compile-time `HY41_COMM_SHM_FALLBACK` bounces identical `4 MiB` chunks through a NUMA-0 pinned host DDR5 staging ring at `~50 GB/s` if a driver update ever restricts GPU 1 peer mapping.)*

#### 2. Dual-Mode Weight Layout: Replicated Dense for **SP2 Prefill** + Half-Read **TP2 Decode** (`+4.65 GiB` VRAM buys `7.4×` less Prefill PCIe!)
- **Phase 1 (`TP2` Pure Oracle Mode, `46.58 GiB` weights/GPU — exact 1:1 with `SPEC.md` §5.3 & §7.1)**: Shards attention/L0/shared/engram/lm_head by 2, running `88` exact AllReduces (`[T, 3072]` after attention `o_proj` and after fused `y_shared + y_lat @ W_lat_up^T`, plus `[T, 15360]` on the 4 Engram layers) so `M=1` verification matches `vLLM` bit-for-bit (`TVD=0`).
- **Phase 2–3 (`Dual-Mode Replicated-Dense SP2 + Half-Read TP2 Decode`, `51.23 GiB` weights/GPU = `+4.65 GiB`)**: Replicates the compact non-expert weights (`self_attn`, `shared_experts`, `L0 dense`, `engram_proj`, `embed_tokens`) on both GPUs while keeping **Routed Experts (`38.92 GiB/GPU`)** and **`lm_head` (`0.35 GiB/GPU`)** strictly TP2-sharded:
  - **Prefill (`SP2`, `M = 8192` → `M_sp = 4096` tok/GPU)**:
    - **Engram (`4L`)**: **`0 MiB`** PCIe collective (replicated `[15360, 1536]` proj; each GPU receives all 16 cols for its `4096` tokens from NUMA-0 mailbox — **deletes `960 MiB` AllReduce!**).
    - **SWA (`30L`)**: **`9.9 MiB`** total (`30 × 512 × 656 B = 336 KiB/L` GPU0→GPU1 boundary halo; **deletes `1,440 MiB` `o_proj` AllReduce!**).
    - **Sparse MLA (`12L`)**: **`32.2 MiB`** total (`12 × 4096 × (656 + 33) B = 2.68 MiB/L` compressed KV + IndexPool-K sync so both GPUs hold identical full KV; **deletes `576 MiB` `o_proj` AllReduce!**).
    - **LatentMoE (`41L`, TP2 inside `1536`-dim latent space)**: NVFP4 `X_lat` AllGather (`4096 × 864 B = 3.375 MiB`/dir) + TP2 grouped MoE (`N_local=768`, perfect 50/50 load balance) + BF16 `Y_lat` ReduceScatter (`4096 × 1536 × 2 B = 12.0 MiB`/dir) → replicated `routed_expert_up_proj` + `shared_experts` + `combine_output_norm` + `hc_mlp_layer.hc_post` (`41 × 15.375 = 630.4 MiB`).
    - **Total Prefill PCIe per `8K` Chunk**: **`672.5 MiB`** (`~12–14 ms` full-duplex) vs stock vLLM's **`~5,000 MiB`** (**`7.4×` reduction!**).
  - **Decode (`M = 1..8`, Half-Read `TP2`)**: GPU 0 reads ONLY heads `[0..H/2)` and GPU 1 reads ONLY heads `[H/2..H)` (`4.43 GiB/GPU` instead of `8.86 GiB`, saving **`~3.1 ms/step`**!), followed by fused `6 KiB` (`M=1`) / `36 KiB` (`M=6`) sentinel P2P AllReduce + `post_proj_norm` (`~5 µs`); LatentMoE uses commutative `y_shared_local + y_lat_local @ W_lat_up^T` → 1 single `6 KiB` P2P AllReduce + `combine_output_norm`!

### 4.4 Breakthrough 4 — NUMA-0 Host-RAM Async `uint4` Engram Mailbox + `M<=8` Fused MLA Decode + `DFly2.1` + CUDA Graphs

#### 1. Zero-UVA-Stall NUMA-0 Async `uint4` Engram Mailbox (Aligned with `SPEC.md` §4)
- **NO short conv; `eps = FLT_EPSILON = 2^-23` (`1.1920928955078125e-7`) on ALL Engram RMSNorms!**
- At boot, load all 4 Engram FP8 shards (`60.2385 GiB`: `weight F8_E4M3[N_L, 96]` + `weight_scale_inv BF16[N_L]`) + frozen `lookup_table[120818]` (`compressed_vocab=92620, pad_id=91804`) into a **single NUMA-0 `mlock`'d hugepage host allocation** (`mbind(..., MPOL_BIND, node0)`).
- **16 AVX-512 NUMA-0 worker threads (`CPUs 0..15`)**:
  1. Execute exact signed `int64` rolling XOR hash (`SPEC.md` §4.2–4.3: 4×3 exact PCG64 odd multipliers + 64 per-head primes, `rem < 0 ? rem + P : rem`, skip only `id < 0 || id >= 120832 || id == 120002` — position `0` STILL hashes with `pad_id=91804`!).
  2. Gather `8` cols/rank (Phase 1 TP2: cols `0..7` R0 / `8..15` R1) or all `16` cols (Phase 2 SP2) straight from local DDR5 (`~0.18 ms` @ `M=8`, `~2.5 ms` @ `M_sp=4096`) into contiguous pinned `uint4`-aligned staging buffers (`96B` FP8 + `2B` BF16 `weight_scale_inv` per head).
  3. Push via async `cudaMemcpyAsync` on `engram_copy_stream` (or direct `uint4` mapped-host mailbox for `M<=8` inside CUDA Graphs!) **1–10 layers ahead**: Layer `1` overlaps embed+L0; Layers `11, 21, 31` overlap 10 full transformer layers (**99.9% hidden**!).
- **Fused GPU Engram Kernels (`src/kernels/engram.cu`)**:
  - `engram_dequant_perhead_norm_kernel`: **multiplies** `fp32(fp8) * fp32(weight_scale_inv)` (exact `SPEC.md` §4.4!) + 96-dim RMSNorm with **`eps = FLT_EPSILON`**.
  - Stacked `[15360, 1536]` BF16 projection (`key_projs[0..3]` + `value_proj`, bias on Rank 0 in TP2 / both in SP2) → `engram_gated_ihc_update_kernel` (`1` CTA/token, `uint4` vectorized over `[T, 4, 3072]` with exact `FLT_EPSILON` norms, BF16-rounded signed `sqrt(max(|dot|/sqrt(3072), 1e-6))` sigmoid gate, FP32 `unified_pre_gamma` value norm, and `unified_per_hc_scales[0..3]`!).

#### 2. `M <= 8` 1-Pass Fused MLA Decode & `DFly2.1` Parallel Mask-Token Drafter (`SPEC.md` §6)
- **1-Pass `M <= 8` Fused MLA Kernel (`hy_mla_decode_m8_sm120_kernel`)**: Processes all `M <= 8` speculative verify tokens (`DFly N=5` + 1 bonus/anchor = `M=6`, up to `M=8`) × `16/32` local heads in **1 single pass** over `fp8_ds_mla` KV (`656 B/tok`), with exact intra-batch causal masking (`kv_pos <= q_pos[m]`), `+sink_h`, and deterministic Split-4 combine (`~6×` less KV bandwidth than `q_len=1` loops!).
- **Native `DFly2.1` 5-Layer Drafter (`src/model/dfly.cpp`)**:
  - Constructs parallel mask-token block `[bonus_id, 120009, ..., 120009]` (`N ∈ {1..7}`, `dfly_mask_token_id = 120009`).
  - Runs **`mtp_fusion` (`fuse012`)**: `eh_proj([RMSNorm(embed(bonus)), RMSNorm(h_target)])` injected via `gate / gate1 / gate2` into slots `{0, 1, 2}`.
  - Runs **5 single-stream BF16 dense MLA layers** (`NO iHC`, `H=32`, `intermediate=9216`, unclamped SwiGLU, `linear_gate`, `post_proj_norm`, `learnable_sink_param` BF16→FP32) that **alias target KV caches (`[25, 29, 33, 37, 41]`, `0 B` extra KV!)** and reuse their saved `[511]` top-k group snapshots + causal self-block positions `anchor..anchor+q` (padded width `2176`).
  - Computes parallel BF16 `base_logits` via shared `lm_head`, then runs sequential **rank-128 `logit_correction`** (`slot_scale[7]`, `out_proj [120832, 128]` TP2 vocab-sharded) + **`confidence_head.proj [1, 3200]`** early-stop inside a dedicated **DFly CUDA Graph (`~1.6–1.9 ms/round`)**!
- **Single-Launch Full-42L CUDA Graph Decode (`src/runtime/cuda_graph.cpp`)**: Captures canonical buckets `M ∈ {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64}` including in-graph `p2p_dec_ring` sentinel AllReduces and mapped-host `M<=8` Engram mailbox waits — **zero CPU-GPU syncs across all 42 layers**!

---

## 5. Exact TP2 VRAM & Host RAM Budget (Reconciled 1:1 with `SPEC.md` §7)

### 5.1 Per-GPU VRAM Ledger (`RTX 6000D = 85,651 MiB = 83.6436 GiB` Each)

| Allocation Bucket | Phase 1 Pure TP2 (`SPEC.md` §7.1 Exact) | Phase 2–3 Dual-Mode SP2 + Half-Read TP2 | Exact Math / Notes |
|---|---:|---:|---|
| **Routed Experts NVFP4 (`41L × 512E`, TP2)** | `38.9182 GiB` | `38.9182 GiB` | `41,788,102,656 B` (U8 + `128×4` swizzled E4M3 + F32) |
| **MLA/SWA Attention (`42L`, BF16)** | `4.8146 GiB` | `9.2443 GiB` | Pure TP2: `4.4297` sharded + `0.3849` repl; SP2 replicates `+4.4297 GiB` |
| **Shared NVFP4 + L0 Dense NVFP4 + Engram Proj + Embed** | `0.6190 GiB` | `1.2380 GiB` | SP2 replicates `+0.6190 GiB` (`0` Engram/L0/Shared AR in prefill!) |
| **Router (FP32) + Latent Down/Up + IndexPool + iHC + Norms** | `1.0531 GiB` | `1.0531 GiB` | Always replicated (`SPEC.md` §7.1: `0.9610 + 0.0583 + 0.0309 + 0.0029`) |
| **`lm_head` (TP2, BF16 matching vLLM)** | `0.3457 GiB` | `0.3457 GiB` | `[60416, 3072]` BF16 (`+0.3457 GiB` if `--lm-head-fp32-weights`) |
| **DFly2.1 5-Layer Drafter (`5L`, BF16, TP2)** | `0.8341 GiB` | `0.8341 GiB` | `895,647,152 B` (0 extra KV — aliases `[25,29,33,37,41]`) |
| **Subtotal — All Model Weights** | **`46.5848 GiB`** | **`51.6335 GiB`** | Exact `SPEC.md` parity (`+5.05 GiB` unlocks `7.4×` less prefill PCIe!) |
| **512K KV Baseline (`1× 512K` Sparse + `64×1K` SWA)** | **`5.2383 GiB`** | **`5.2383 GiB`** | `12L` Sparse `3.8438` + `12L` IndexPool `0.1934` + `30L` SWA `1.2012` |
| **Production KV Pool (`3.20× 512K = 1.68M` Sparse + `64×1K` SWA)** | *(or `14.12 GiB`)* | **`14.1200 GiB`** | `3.20×` (`3.8438 + 0.1934`) + `1.2012` SWA (`1.68M` hot sparse tokens!) |
| **Fixed BAR1-Safe P2P Staging Slabs** | **`0.0273 GiB`** | **`0.0273 GiB`** | **`28.0 MiB` exact** (`< 11%` of GPU 1's `256 MiB` BAR1!) |
| **Activations (`4×3072` iHC + `16384` gate + `140M` SWA exp) + `64M` LT WS + Graphs** | **`3.2000 GiB`** | **`4.6000 GiB`** | Includes `11` canonical CUDA Graphs (`~1.2 GiB`), GPU CSR buffers |
| **Free Safety / Driver Headroom** | **`28.59 GiB`** *(512K)* | **`13.26 GiB`** *(1.68M KV)* | Zero OOM risk at `490K` + `C=64` (even `1M` Sparse KV fits with `> 20 GiB`!) |
| **TOTAL** | **`83.6436 GiB`** | **`83.6436 GiB`** | — |

### 5.2 Host DDR5 RAM Ledger (`251 GiB` Total / `232 GiB` Available — Exact `SPEC.md` §7.2)
- **NUMA-0 Pinned FP8 Engram Tables (`4L`)**: **`60.2385 GiB`** (`64,680,628,768 B`, `mlock`/hugepages).
- **Engram Async `uint4` Pinned Mailboxes (`4L × 2 GPUs × 8K`) + Tokenizer + HTTP**: **`~1.10 GiB`**.
- **Remaining Free Host DDR5 RAM**: **`~170.7 GiB`** (`Swap: 0B`, zero UVA stalls).

---

## 6. Clean Modular File Layout & Build System

### 6.1 Directory Tree (`XiaoLong/`)

```text
XiaoLong/
├── Makefile                        # Primary zero-dep build (Host CUDA 12.8 & Container CUDA 13.0, -arch=sm_120a)
├── README.md                       # Overview, verified benchmarks, build & OpenAI server quickstart
├── docs/
│   ├── SPEC.md                     # Canonical math & format spec
│   └── DESIGN.md                   # Architecture & SM120 kernel design
├── include/hy41/
│   ├── config.h                    # Exact Hy41Config POD (iHC, SWA/Sparse maps, RoPE, Engram primes, special tokens)
│   ├── types.h                     # Status, DType, TensorView, Nvfp4WeightView, StreamBundle
│   ├── comm.h                      # BAR1-safe TP2/SP2 P2P collective interface (28 MiB hard cap)
│   ├── engram.h                    # NUMA-0 Host-RAM FP8 Engram table & async uint4 mailbox interface
│   ├── kernels.h                   # Complete SM120 CUDA kernel & cuBLASLt dispatch declarations (1:1 SPEC.md)
│   └── engine.h                    # Top-level Hy41Engine, KvPool, DFly2.1 & Scheduler public API
├── src/
│   ├── core/
│   │   ├── config.cpp              # Zero-dep JSON parser for config.json & hf_quant_config.json
│   │   ├── cuda_check.cpp          # Error macros, device/BAR1/NUMA audit at boot, L2 policies
│   │   └── arena.cpp               # Deterministic bump/slab VRAM & NUMA-0 pinned host allocators
│   ├── weights/
│   │   ├── safetensors.cpp         # Zero-copy mmap HF safetensors index + shard reader
│   │   └── loader.cpp              # Multi-GPU TP2/replicated upload + 128x4 NVFP4 scale swizzle + L0 ws2 toggle
│   ├── kernels/
│   │   ├── ptx_sm120.cuh           # SM120 PTX primitives (mxf4nvf4, cvt e2m1x2, ldmatrix, red.v4, 0 odd-UR cp.async)
│   │   ├── cublaslt_nvfp4.cu       # Immutable desc cache, 16x4MiB WS ring, VEC16_UE4M3 / BF16 / FP32 GEMMs
│   │   ├── nvfp4_gemv.cu           # M=1..8 custom NVFP4 & BF16 Warp-GEMV + clamped/unclamped fused W13+SwiGLU
│   │   ├── moe_grouped_nvfp4.cu    # GPU CSR + Expert-LPT + PTX mxf4nvf4 grouped MoE W13 & W2 (Phase 2)
│   │   ├── norm_rope_ihc.cu        # RMSNorm (1e-5 & FLT_EPSILON), sandwich norms, 4-stream iHC pre/post/head, interleaved mRoPE, gated_mla
│   │   ├── swa_prefill.cu          # Breakthrough 1: Tiled FlashSWA-2 (+sink, +gated_mla) & Absorbed SWA + circular ring
│   │   ├── indexer_topk.cu         # Breakthrough 2: Ratio-4 gated softmax pool + 128-pt FWHT + WF-RegQ16 + exact radix top-511 + partial group
│   │   ├── sparse_mla.cu           # Breakthrough 2 & 4: Absorbed 32H Sparse MLA prefill + M<=8 fused decode (fp8_ds_mla 656B/tok)
│   │   ├── engram.cu               # GPU-side mailbox wait, FP8*inv_scale + FLT_EPSILON per-head norm + 4-stream iHC gated update
│   │   ├── p2p_comm.cu             # Breakthrough 3: 28 MiB BAR1-safe sentinel P2P ring & 4 MiB SP2 DMA pipe
│   │   └── lm_head_sample.cu       # BF16->FP32 TP2 lm_head + DFly logit_correction + distributed argmax / Top-64 / Gumbel-Max
│   ├── model/
│   │   ├── hy41_layer.cpp          # Single-layer forward (Engram -> iHC_pre -> Attn+Gate+PostNorm -> iHC_post -> MLP+PostNorm -> iHC_post)
│   │   ├── hy41_model.cpp          # 42-layer backbone + embed->4-stream + hc_head + model.norm + lm_head
│   │   └── dfly.cpp                # DFly2.1 5L parallel mask-token drafter + fuse012 + KV/topk alias + logit_correction + confidence_head
│   ├── runtime/
│   │   ├── kv_pool.cpp             # Paged fp8_ds_mla KV (656B/tok, 64-tok pages), SM120 IndexPoolCache (8448B/page), circular SWA-1024 rings, Radix tree
│   │   ├── engram_host.cpp         # NUMA-0 mlock 60.24 GiB FP8 tables + lookup_table[120818] + 16-thread AVX-512 exact int64 hash/gather
│   │   ├── cuda_graph.cpp          # Canonical M-bucket CUDA Graph capture/replay (42L decode + 5L DFly2.1)
│   │   ├── scheduler.cpp           # Continuous batching (C=1..64), chunked SP2 prefill (8K), DFly verify/rollback
│   │   └── tokenizer.cpp           # Fast C++ BPE + exact hy_v4 chat_template + streaming <think:opensource>/<tool_call:opensource> parser
│   └── server/
│       ├── http_server.cpp         # Zero-dep POSIX/epoll HTTP/1.1 + SSE (/v1/chat/completions, /v1/models, /health, /metrics)
│       └── main.cpp                # CLI (`hy41-serve`, `hy41-bench`, `hy41-verify-oracle`)
└── tests/
    ├── test_nvfp4_parity.cu        # cuBLASLt VEC16_UE4M3 vs PTX mxf4nvf4 vs Warp-GEMV vs FP32 ref (incl. L0 ws2 quirk!)
    ├── test_swa_mla_sink.cu        # FlashSWA-2 + Absorbed MLA + learnable_sink + 128-pt FWHT + radix top-511+partial
    ├── test_p2p_bar1.cu            # Dual-GPU P2P correctness + BAR1 watermark audit (< 64 MiB total / <= 28 MiB slabs on GPU 1!)
    ├── test_engram_mailbox.cpp     # NUMA-0 exact int64 hash + FP8*inv_scale + FLT_EPSILON 4-stream iHC gate parity
    └── test_oracle_tvd0.cpp        # End-to-end TVD=0 check vs golden_greedy.json & golden_layers.npz
```

### 6.2 Build System (`Makefile` Primary — Works in Host CUDA 12.8 & Container CUDA 13.0)
- Auto-detects `CUDA_HOME` (`/usr/local/cuda` → CUDA 13.0 in container, CUDA 12.8 on host).
- Flags: `NVCCFLAGS = -O3 -std=c++20 -arch=sm_120a --use_fast_math=false -Xptxas -v,-warn-spills --expt-relaxed-constexpr -lineinfo` (strict IEEE rounding for `TVD=0`!).
- Libraries: `-lcudart -lcublasLt -lcuda -lpthread -lnuma` (**zero third-party deps**).
- Built-in CI gate `make audit-sass`: runs `cuobjdump --dump-resource-usage` + `cuobjdump --dump-sass`, failing build on any `> 0` local/stack spill or odd-UR `LDGSTS`.

---

## 7. Exact Frozen Core C++ Header Interfaces (`include/hy41/`, 1:1 with `SPEC.md`)

Parallel Phase 1–3 coders program strictly against these frozen POD/handle contracts:

### 7.1 `include/hy41/config.h` — Canonical Model Constants & Special Tokens (`SPEC.md` §1, §4, §6)
```cpp
#pragma once
#include <cstdint>

namespace hy41 {

// Core Text Backbone Dimensions
static constexpr int   kVocabSize             = 120832;
static constexpr int   kHiddenSize            = 3072;
static constexpr int   kNumLayers             = 42;
static constexpr int   kHcMult                = 4;       // 4-stream iHC [T, 4, 3072]
static constexpr float kHcMagnitude           = 2.0f;
static constexpr float kHcEps                 = 1e-6f;
static constexpr float kRmsNormEps            = 1e-5f;
static constexpr float kEngramRmsEps          = 1.1920928955078125e-7f; // FLT_EPSILON = 2^-23!

// MLA / SWA / IndexPool Geometry
static constexpr int   kQLoraRank             = 1024;
static constexpr int   kKvLoraRank            = 512;
static constexpr int   kQkNopeDim             = 192;
static constexpr int   kQkRopeDim             = 64;      // Interleaved pairs (2i, 2i+1), last 64 dims
static constexpr int   kQkHeadDim             = 256;
static constexpr int   kVHeadDim              = 256;
static constexpr float kAttnSoftmaxScale      = 0.0625f; // 1 / sqrt(256) exact power of 2
static constexpr int   kSparseHeads           = 32;      // 12 IndexPool Sparse layers
static constexpr int   kSwaHeads              = 64;      // 30 SWA layers
static constexpr int   kSwaWindow             = 512;     // [p-511 .. p] inclusive
static constexpr float kRopeThetaSwa          = 10000.0f;
static constexpr float kRopeThetaSparse       = 10000000.0f;
static constexpr int   kFp8DsMlaBytesPerTok   = 656;     // 512B FP8 + 16B (4x pow2 F32) + 128B BF16 k_pe
static constexpr int   kKvPageTokens          = 64;      // 41,984 B/page

// IndexPool Compressed Indexer (12 Sparse Layers: {0,1,5,9,13,17,21,25,29,33,37,41})
static constexpr int   kIdxCompressRatio      = 4;
static constexpr int   kIdxNumHeads           = 16;
static constexpr int   kIdxHeadDim            = 128;     // 128-pt orthogonal FWHT (1/sqrt(128))
static constexpr int   kIdxGroupBudget        = 511;     // Top-511 complete groups + current partial group (1..4 tok)
static constexpr int   kIdxTopkTokens         = 2048;    // 511*4 + 4 = 2048 max slots
static constexpr int   kIdxPoolPageGroups     = 64;      // 8,448 B/page = [64,128] FP8 | [64] FP32
static constexpr int   kIdxPoolBytesPerPage   = 8448;
static constexpr bool  kIsSparseLayer[42]     = {
    true,  true,  false, false, false, true,  false, false, false, true,  false, false, false, true,
    false, false, false, true,  false, false, false, true,  false, false, false, true,  false, false,
    false, true,  false, false, false, true,  false, false, false, true,  false, false, false, true
};

// Dense L0 & LatentMoE (Layers 1..41)
static constexpr int   kDenseL0Intermediate   = 13824;   // Unclamped SwiGLU
static constexpr int   kMoeNumExperts         = 512;
static constexpr int   kMoeTopK               = 16;
static constexpr int   kMoeLatentSize         = 1536;    // routed_expert_down/up_proj width
static constexpr int   kMoeIntermediate       = 1536;    // Clamped SwiGLU (limit=10.0) on routed ONLY
static constexpr float kMoeRoutedScale        = 3.998f;
static constexpr float kMoeSwigluLimit        = 10.0f;

// FP8 Engram (0-based layers {1, 11, 21, 31}, NO short conv)
static constexpr int     kEngramNumLayers       = 4;
static constexpr int     kEngramLayerIds[4]     = {1, 11, 21, 31};
static constexpr int     kEngramHeadsTotal      = 16;    // 2 orders (n=2,3) x 8 heads
static constexpr int     kEngramHeadDim         = 96;    // 16 * 96 = 1536
static constexpr int     kEngramLookupTableLen  = 120818;
static constexpr int32_t kEngramCompressedPadId = 91804;
static constexpr int64_t kEngramMultipliers[4][3] = {
    {81853575799317LL, 39690085502883LL, 24229915018165LL}, // Layer 1  (1-based 2)
    {19457948045719LL, 44729556510419LL, 84779352922315LL}, // Layer 11 (1-based 12)
    {72974230057307LL, 21530602121221LL, 55998057243097LL}, // Layer 21 (1-based 22)
    {29128509562787LL, 16745155128523LL, 22474588302733LL}  // Layer 31 (1-based 32)
};

// DFly2.1 5-Layer Drafter (Single-Stream BF16, NO iHC)
static constexpr int   kDflyNumLayers         = 5;
static constexpr int   kDflyIntermediate      = 9216;    // Unclamped SwiGLU
static constexpr int   kDflyTargetKvLayers[5] = {25, 29, 33, 37, 41};
static constexpr int   kDflyLogitCorrRank     = 128;
static constexpr int   kDflyLogitCorrSlots    = 7;

// Canonical hy_v4 Special Token IDs (SPEC.md §6.3)
static constexpr int32_t kTokBos              = 120000;  // <｜hy_start:opensource｜>
static constexpr int32_t kTokMiddle           = 120001;  // <｜hy_middle:opensource｜>
static constexpr int32_t kTokPad              = 120002;  // <｜hy_pad:opensource｜> (Engram skip)
static constexpr int32_t kTokDflyMask         = 120009;  // <｜hy_place▁holder▁no▁120009｜>
static constexpr int32_t kTokEos              = 120025;  // <｜hy_end:opensource｜>
static constexpr int32_t kTokThinkStart       = 120029;  // <think:opensource>
static constexpr int32_t kTokThinkEnd         = 120030;  // </think:opensource>
static constexpr int32_t kTokToolCallStart    = 120033;  // <tool_call:opensource>
static constexpr int32_t kTokToolCallEnd      = 120034;  // </tool_call:opensource>
static constexpr int32_t kTokToolCallsStart   = 120035;  // <tool_calls:opensource>
static constexpr int32_t kTokToolCallsEnd     = 120036;  // </tool_calls:opensource>
static constexpr int32_t kTokReasoningMode    = 120039;  // <｜reasoning_mode:opensource｜>

struct Hy41Config {
    int   vocab_size           = kVocabSize;
    int   hidden_size          = kHiddenSize;
    int   num_layers           = kNumLayers;
    int   max_position_emb     = 1048576;
    bool  vllm_l0_max_ws2      = false; // True matches vLLM's fused max(gate.ws2, up.ws2) on L0
    bool  lm_head_fp32_weights = false; // False loads BF16 (matching vLLM); GEMM still outputs FP32!
    int64_t engram_primes[4][16];
    int64_t engram_offsets[4][16];
    int64_t engram_total_rows[4];
};

int load_hy41_config(const char* model_dir, Hy41Config* out_cfg);

} // namespace hy41
```

### 7.2 `include/hy41/comm.h` — BAR1-Safe TP2/SP2 Collective Contract (`<= 28 MiB/GPU`)
```cpp
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace hy41 {

static constexpr size_t kBar1DecRingBytes  =  8ULL << 20; // 8 MiB: 3-stage 0xFFFFFFFF sentinel ring
static constexpr size_t kBar1PrefPipeBytes = 16ULL << 20; // 16 MiB: 4 x 4 MiB pipelined SP2 DMA ring
static constexpr size_t kBar1CtrlSlabBytes =  4ULL << 20; // 4 MiB: flags, epochs, argmax/top-k
static constexpr size_t kBar1TotalCapBytes = 28ULL << 20; // HARD CAP <= 28 MiB (<11% of GPU1 256 MiB!)

enum class CommMode : uint8_t { P2pDirect = 0, HostPinnedBounce = 1 };

struct P2pContext {
    int        world_size;          // 2 (GPU 0 & GPU 1)
    int        rank;                // 0 or 1
    int        peer_rank;           // rank ^ 1
    CommMode   mode;
    void*      dec_ring[2];         // [rank] 8 MiB P2P-accessible sentinel ring
    void*      pref_pipe[2];        // [rank] 16 MiB P2P-accessible 4x4 MiB DMA pipeline
    uint32_t*  ctrl_flags[2];       // [rank] 4 MiB P2P-accessible flags/epochs/argmax slab
    uint32_t*  d_epoch;             // local device monotonic epoch counter (CUDA-Graph safe)
    void*      h_bounce_numa0;      // optional 16 MiB NUMA-0 pinned fallback slab
};

int comm_init_tp2(P2pContext ctx[2], const int device_ids[2]); // Audits GPU1 BAR1 used < 64 MiB!
void comm_destroy_tp2(P2pContext ctx[2]);

// Decode M<=64: CUDA-Graph-safe, 0-ULP exact-BF16, ~4-6 us via dec_ring (zero host sync!)
int comm_allreduce_bf16_small(P2pContext& c, const void* in_bf16, void* out_bf16,
                              int num_elems, cudaStream_t stream);

// Decode M<=64: Fused TP2 AllReduce + Sandwich RMSNorm (post_proj_norm / post_fc2_norm / combine_output_norm)
int comm_allreduce_bf16_sandwich_norm(P2pContext& c, const void* in_bf16, const void* norm_w_bf16,
                                      void* out_bf16, int M, int H, float eps, cudaStream_t stream);

// Prefill SP2: Streams arbitrary payload in <=4 MiB chunks via pref_pipe (BAR1-safe!)
int comm_allgather_pipelined(P2pContext& c, const void* local_src, void* full_dst,
                             size_t bytes_per_rank, cudaStream_t stream, cudaStream_t comm_stream);
int comm_reducescatter_bf16_pipelined(P2pContext& c, const void* full_partial_bf16,
                                      void* local_out_bf16, int M_sp, int D,
                                      cudaStream_t stream, cudaStream_t comm_stream);

// Prefill SP2 SWA: GPU0 -> GPU1 unidirectional 512-token boundary halo (336 KiB/layer)
int comm_send_swa_halo(P2pContext& c, const void* gpu0_tail_kv, void* gpu1_halo_kv,
                       size_t bytes, cudaStream_t comm_stream);

// Decode TP2 lm_head: Reduce local (max_val, token_id) across 2 ranks -> global argmax on both
int comm_argmax_tp2(P2pContext& c, const float* local_val, const int32_t* local_id,
                    int32_t* out_global_id, int M, cudaStream_t stream);

} // namespace hy41
```

### 7.3 `include/hy41/engram.h` — NUMA-0 Host-RAM Async `uint4` Mailbox Contract (`SPEC.md` §4)
```cpp
#pragma once
#include "config.h"
#include <cuda_runtime.h>
#include <cstdint>

namespace hy41 {

struct alignas(64) EngramMailboxHeader {
    uint64_t doorbell_seq;  // GPU/Host increments to trigger NUMA-0 worker gather
    uint64_t done_seq;      // Worker release-stores == doorbell_seq when uint4 staging is ready
    uint32_t abort_flag;    // Non-zero on timeout/shutdown
    uint32_t layer_slot;    // 0..3 -> layers {1, 11, 21, 31}
    uint32_t num_tokens;    // M (decode) or M_sp (prefill)
    uint32_t head_begin;    // TP2: 0 (R0) or 8 (R1); SP2 replicated: 0
    uint32_t head_count;    // TP2: 8; SP2 replicated: 16
    uint32_t rank;          // 0 or 1
};

struct EngramHostRuntime;

// Loads 60.24 GiB FP8 Engram tables + lookup_table[120818] into NUMA-0 mlock'd RAM + spawns AVX-512 pool
int engram_host_init(EngramHostRuntime** out_rt, const char* model_dir, const Hy41Config& cfg,
                     const int* cpu_cores_numa0, int num_workers);
void engram_host_destroy(EngramHostRuntime* rt);

// Async prefetch for layer_slot in {0..3} on rank in {0,1}:
//   - Exact int64 rolling XOR hash over (id[p], id[p-1], id[p-2]) with skip mask & pad_id=91804
//   - Gathers [M, head_count, 96] F8_E4M3 + [M, head_count] BF16 weight_scale_inv + [M] valid_mask
//   - Launches async PCIe Gen5 uint4 H2D on copy_stream + records ready_ev
int engram_prefetch_async(EngramHostRuntime* rt, int rank, int layer_slot,
                          int head_begin, int head_count,
                          const int32_t* h_ctx_tokens, // [M * 3]: (id[p-2], id[p-1], id[p]); <0 => before BOS
                          int M, uint8_t* d_dst_fp8, uint16_t* d_dst_scale_bf16,
                          uint8_t* d_dst_valid_mask,   // [M]: 1 if any hash col >= 0, else 0
                          cudaStream_t copy_stream, cudaEvent_t ready_ev);

// CUDA-Graph-safe mapped-host mailbox pointer for M<=8 decode (zero host callback in graph!)
EngramMailboxHeader* engram_get_decode_mailbox(EngramHostRuntime* rt, int rank, int layer_slot,
                                               uint8_t** out_h_fp8_devptr,
                                               uint16_t** out_h_scale_devptr,
                                               uint8_t** out_h_valid_devptr);

} // namespace hy41
```

### 7.4 `include/hy41/kernels.h` — SM120 Kernel & `cuBLASLt` Dispatch Contract (`SPEC.md` §1–6)
```cpp
#pragma once
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdint>

namespace hy41 {

struct Nvfp4WeightView {
    const uint8_t* data_e2m1;      // [N, K/2] packed uint8 (low nibble = even k)
    const uint8_t* scale_linear;   // [N, K/16] row-major UE4M3 (decode warp-GEMV & PTX MoE)
    const uint8_t* scale_swizzled; // [ceil(N/128), ceil(K/64), 512] UE4M3 (cuBLASLt VEC16_UE4M3)
    float          weight_scale_2; // Direct FP32 decode multiplier (invert_global_scales=false)
    float          input_scale;    // Static FP32 activation decode scale (S_A_enc = 1/input_scale)
    int            N, K;
};

struct CublasLtContext; // Owns cublasLtHandle_t + immutable desc cache + 16x4 MiB rotating WS ring

// 1. cuBLASLt & NVFP4 / BF16 / FP32 Linear Dispatch
int lt_ctx_create(CublasLtContext** out, int device_id, size_t ws_bytes /*64 MiB*/);
void lt_ctx_destroy(CublasLtContext* ctx);
int launch_bf16_gemm(CublasLtContext* ctx, const void* W_bf16, const void* X_bf16, void* Y_out,
                     int M, int N, int K, bool out_fp32, float beta, cudaStream_t stream);
int launch_fp32_gemm(CublasLtContext* ctx, const float* W_f32, const void* X_bf16_or_f32, float* Y_f32,
                     int M, int N, int K, bool x_is_bf16, cudaStream_t stream); // Router gate & iHC hc_fn
int launch_nvfp4_quant_act(const void* X_bf16, float input_scale, uint8_t* out_e2m1,
                           uint8_t* out_sc_lin, uint8_t* out_sc_swz, int M, int K, cudaStream_t s);
int launch_nvfp4_dense_gemm(CublasLtContext* ctx, const Nvfp4WeightView& W, const void* X_bf16,
                            void* Y_bf16, void* scratch, int M, float beta, cudaStream_t stream);
int launch_nvfp4_warp_gemv_smallm(const Nvfp4WeightView& W, const void* X_bf16, void* Y_bf16,
                                  int M, float beta, cudaStream_t stream); // M <= 8
int launch_swiglu_bf16(const void* gate_bf16, const void* up_bf16, void* out_bf16,
                       int M, int I, bool clamp_10, cudaStream_t s); // clamp_10=false for L0/Shared/DFly!

// 2. 4-Stream iHC, Sandwich RMSNorm, Interleaved mRoPE & Gated MLA (SPEC.md §1.4-1.6, §3.1)
int launch_rmsnorm_bf16(const void* x_bf16, const void* w_bf16, void* y_bf16,
                        int M, int D, float eps, cudaStream_t s);
int launch_ihc_broadcast_init(const void* h0_bf16, void* R_h4_bf16, int M, int D, cudaStream_t s);
int launch_ihc_pre_collapse_norm(const void* R_h4_bf16, const float* hc_fn_f32, const float* hc_sc_f32,
                                 const float* hc_base_f32, const void* norm_w_bf16,
                                 void* X_norm_bf16, float* out_post_f32, int M, cudaStream_t s);
int launch_ihc_post_scatter(void* R_h4_bf16, const void* sub_out_bf16, const float* post_f32,
                            int M, cudaStream_t s);
int launch_ihc_head_merge_norm(const void* R_h4_bf16, const float* hc_head_fn_f32,
                               const float* hc_head_sc_f32, const float* hc_head_base_f32,
                               const void* final_norm_w_bf16, void* h_final_bf16, int M, cudaStream_t s);
int launch_interleaved_rope_qk(void* q_pe_bf16, void* k_pe_bf16, const int32_t* positions,
                               int M, int H_q, float rope_theta, cudaStream_t s);
int launch_gated_mla_sigmoid_mul(void* attn_out_bf16, const void* linear_gate_bf16,
                                 int M, int H_local_x_256, cudaStream_t s);

// 3. LatentMoE (512 Experts, Top-16, Clamped SwiGLU 10.0 on Routed Only, SPEC.md §5.2)
int launch_moe_router_sigmoid_top16(const float* logits_f32, const float* e_score_bias_f32,
                                    int32_t* topk_ids, float* topk_weights,
                                    int M, int E, int topk, float routed_scale, cudaStream_t s);
int launch_moe_nvfp4_decode_smallm(const void* X_lat_bf16, const int32_t* topk_ids,
                                   const float* topk_w, const Nvfp4WeightView* experts_w13_w2,
                                   void* Y_lat_bf16, void* scratch, int M, cudaStream_t s);
int launch_moe_nvfp4_prefill_grouped(const uint8_t* X_lat_fp4, const uint8_t* X_lat_sc,
                                     const int32_t* topk_ids, const float* topk_w,
                                     const void* packed_experts_gpu, void* Y_lat_bf16,
                                     void* csr_scratch, int M, cudaStream_t s);

// 4. Breakthrough 1, 2 & 4: fp8_ds_mla KV, SWA-512, IndexPool (FWHT + Top-511+Partial), Sparse MLA
int launch_kv_quant_write_fp8_ds_mla(const void* c_kv_bf16, const void* k_pe_bf16,
                                     uint8_t* paged_kv_656b, const int32_t* slot_mapping,
                                     int M, cudaStream_t s);
int launch_swa_prefill_fa2_sink(const void* Q_bf16, const void* K_bf16, const void* V_bf16,
                                const float* sink_f32, const void* linear_gate_bf16, void* O_bf16,
                                int M, int H, int kv_prefix_len, float scale, cudaStream_t s);
int launch_idx_pool_4to1_fwht_quant(const void* tok_k_bf16, const float* ape_f32,
                                    const float* w_gate_f32, const float* w_val_f32,
                                    const float* key_norm_f32, const int32_t* grp_start_pos,
                                    uint8_t* paged_idx_pool_8448b, const int32_t* idx_page_table,
                                    int first_grp_id, int num_new_groups, cudaStream_t s);
int launch_idx_q_fwht_quant(const void* q_idx_bf16, const void* head_w_bf16,
                            const int32_t* positions, uint8_t* out_q_fp8, float* out_w_eff_f32,
                            int M, cudaStream_t s);
int launch_idx_regq16_top511(const uint8_t* q_fp8, const float* w_eff_f32,
                             const uint8_t* paged_idx_pool_8448b, const int32_t* idx_page_table,
                             const int32_t* positions, int32_t* out_top511_sorted_groups,
                             void* scratch, int M, cudaStream_t s);
int launch_sparse_mla_prefill_sink(const void* Q_abs_bf16, const uint8_t* paged_kv_656b,
                                   const int32_t* kv_page_table, const int32_t* top511_groups,
                                   const int32_t* positions, const float* sink_f32,
                                   void* O_lat_bf16, int M, int H, float scale, cudaStream_t s);
int launch_mla_decode_m8_fused(const void* Q_abs_bf16, const uint8_t* kv_pool_or_swa_ring,
                               const int32_t* kv_page_table, const int32_t* top511_or_dfly_reuse,
                               const int32_t* positions, const float* sink_f32,
                               void* O_lat_bf16, void* split_scratch,
                               int M, int H, bool is_swa, bool is_dfly_reuse,
                               float scale, cudaStream_t s);

// 5. Engram GPU Fuse (FLT_EPSILON, 4-Stream iHC) & DFly2.1 (fuse012 + logit_correction + conf)
int launch_engram_dequant_perhead_norm(const uint8_t* rx_fp8, const uint16_t* rx_inv_scale_bf16,
                                       const void* per_head_norms_bf16, void* out_e_bf16,
                                       int M, int head_begin, int head_count, cudaStream_t s);
int launch_engram_gated_ihc_update(void* R_h4_bf16, const void* proj_15360_bf16,
                                   const uint8_t* valid_mask, const void* norm_k_4x3072,
                                   const void* norm_q_4x3072, const void* pre_gamma_3072,
                                   const void* hc_scales_4x3072, int M, cudaStream_t s);
int launch_dfly_mtp_fuse012(void* block_emb_bf16, const void* h_target_bf16,
                            const void* enorm_w, const void* hnorm_w, const void* eh_proj_w,
                            const void* gate0, const void* gate1, const void* gate2,
                            CublasLtContext* lt, void* scratch, int N_draft, cudaStream_t s);
int launch_dfly_logit_correction_step(const void* h_draft_row, const void* prev_emb_row,
                                      const void* base_logits_shard, void* out_logits_shard,
                                      float* out_conf_f32, const void* dfly_lc_weights,
                                      int step_idx, CublasLtContext* lt, P2pContext& comm,
                                      void* scratch, cudaStream_t s);

} // namespace hy41
```

### 7.5 `include/hy41/engine.h` — Top-Level Engine, Oracle Parity Toggles & Server API
```cpp
#pragma once
#include "config.h"
#include "comm.h"
#include "engram.h"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace hy41 {

struct EngineOptions {
    std::string model_dir;
    int         gpu_ids[2]            = {0, 1};
    int         max_model_len         = 524288;   // Full 512K context
    int         max_concurrency       = 64;       // Active KV slots (circular 1024-tok SWA each)
    int         prefill_chunk_tokens  = 8192;     // SP2 -> 4096 tokens/GPU
    int         kv_block_size         = 64;       // fp8_ds_mla page size (41,984 B/page)
    bool        enable_sp2_prefill    = false;    // False in Phase 1 (pure TP2); True in Phase 2+
    bool        enable_dfly_spec      = true;     // DFly2.1 parallel mask-token drafter
    int         dfly_num_spec_tokens  = 5;        // N in {1..7}
    bool        enable_cuda_graphs    = true;
    bool        enable_attn_proj_fp8  = false;    // Opt-in turbo (default false = exact BF16 TVD=0)
    bool        vllm_l0_max_ws2       = false;    // Parity toggle for L0 gate/up ws2 max quirk (SPEC.md §2.3)
    bool        lm_head_fp32_weights  = false;    // False = BF16 weights (vLLM parity), FP32 target logits
    int         engram_numa0_workers  = 16;
};

struct SamplingParams {
    int         max_tokens            = 4096;
    float       temperature           = 0.0f;     // 0.0 = deterministic greedy
    float       top_p                 = 1.0f;
    uint64_t    seed                  = 0;
    std::string reasoning_effort      = "high";   // Canonical: "no_think" | "high"
    std::vector<int32_t> stop_token_ids = {kTokEos};
};

struct GenerationDelta {
    int32_t     token_id;
    std::string text;
    bool        is_reasoning;
    bool        finished;
    std::string finish_reason;
};

class Hy41Engine {
public:
    static int create(const EngineOptions& opts, Hy41Engine** out_engine);
    ~Hy41Engine();

    // Direct token-ID interface for Phase 1 TVD=0 oracle verification & layer-hook debugging
    int forward_prefill_and_logits(int slot_id, const int32_t* tokens, int n_tokens,
                                   float* h_last_logits_f32, int topk_out = 0);
    int step_decode_greedy(int slot_id, int32_t input_token, int32_t* out_next_token,
                           float* h_top20_logprobs = nullptr, int32_t* h_top20_ids = nullptr);

    // Phase 3 continuous-batching async streaming interface for C++ OpenAI HTTP/SSE server
    uint64_t submit_request(const std::vector<int32_t>& prompt_tokens,
                            const SamplingParams& params,
                            std::function<void(const GenerationDelta&)> on_delta);
    void cancel_request(uint64_t req_id);
    std::string prometheus_metrics() const;
};

} // namespace hy41
```

---

## 8. Phased Parallel Swarm Build Plan (`Phase 1 → Phase 2 → Phase 3`)

Each phase splits cleanly into **disjoint file ownership slices** so parallel swarm coders never edit the same file, backed by hard numerical and performance gates:

### Phase 1 — Lossless `TVD=0` `M=1` TP2 Core (Verify Exact Logits vs `golden_greedy.json` & `golden_layers.npz`)
**Goal**: End-to-end deterministic greedy decoding on `2× RTX 6000D` (`enable_sp2_prefill=false`, `46.58 GiB` weights/GPU) matching `golden_greedy.json` (`TVD=0` exact token match + top-20 logprob parity) and `golden_layers.npz` layer-by-layer (`cos_sim >= 0.9999`), with GPU 1 BAR1 `< 64 MiB` total (`<= 28 MiB` slabs).

| Parallel Coder | Owned Files (Strictly Disjoint) | Concrete Deliverables & Unit Gate |
|---|---|---|
| **`coder-core`** | `Makefile`, `include/hy41/{config,types,comm,engram,kernels,engine}.h`, `src/core/*`, `src/weights/*`, `src/kernels/p2p_comm.cu`, `tests/test_p2p_bar1.cu` | Zero-dep `Makefile` (`-arch=sm_120a`), `config.json`/`hf_quant_config.json` parser, `mmap` safetensors loader with `128×4` scale swizzle + `vllm_l0_max_ws2` toggle + BF16 `lm_head`, `28 MiB` BAR1-safe P2P ring (`test_p2p_bar1` PASS + GPU 1 BAR1 `< 64 MiB`). |
| **`coder-gemm`** | `src/kernels/{ptx_sm120.cuh,cublaslt_nvfp4.cu,nvfp4_gemv.cu,norm_rope_ihc.cu,lm_head_sample.cu}`, `tests/test_nvfp4_parity.cu` | `cuBLASLt` BF16 / FP32 / `VEC16_UE4M3` NVFP4 (immutable desc cache + 16× 4 MiB WS), custom `M<=8` NVFP4 Warp-GEMV (`cvt.rn.f16x2.e2m1x2`, clamped routed vs unclamped L0/shared), 4-stream FP32 `iHC` pre/post/head + sandwich RMSNorm + interleaved mRoPE + `gated_mla` + TP2 `BF16→FP32` `lm_head` (`test_nvfp4_parity` `rel_L2 < 1e-4`). |
| **`coder-attn`** | `src/kernels/{swa_prefill.cu,indexer_topk.cu,sparse_mla.cu}`, `src/runtime/kv_pool.cpp`, `tests/test_swa_mla_sink.cu` | Exact `fp8_ds_mla` KV pool (`656 B/tok`, 64-tok pages) + circular SWA-1024 ring + SM120 split `IndexPoolCache` (`8,448 B/page`) + ratio-4 gated softmax pool + `intra_group_ape` + 128-pt FWHT + single-CTA exact radix top-511 + partial group + `M=1` Absorbed SWA/Sparse MLA with `+sink_h` (`test_swa_mla_sink` exact FP32 ref parity). |
| **`coder-engram-model`** | `src/runtime/engram_host.cpp`, `src/kernels/engram.cu`, `src/model/{hy41_layer.cpp,hy41_model.cpp}`, `src/server/main.cpp` (`verify-oracle` mode), `tests/{test_engram_mailbox.cpp,test_oracle_tvd0.cpp}` | NUMA-0 `mlock` `60.24 GiB` FP8 Engram + `lookup_table[120818]` + exact `int64` XOR hash + `FP8 * weight_scale_inv` + `FLT_EPSILON` 4-stream iHC gated update + 42-layer TP2 orchestration → **Gate: `test_oracle_tvd0` 4/4 prompts exact greedy match vs `golden_greedy.json`!** |

### Phase 2 — High-Velocity SM120 Tiled Prefill + SP2 + PTX NVFP4 Grouped MoE (`25K–40K+ tok/s`)
**Goal**: Beat stock `vLLM` prefill by `3×–4×` across `64K`, `256K`, and `490K` (`3/3` NIAH exact recall, `0` JIT, `0` SASS spills, `0` odd-UR `LDGSTS`).

| Parallel Coder | Owned Files | Concrete Deliverables & Perf Gate |
|---|---|---|
| **`coder-moe-ptx`** | `src/kernels/moe_grouped_nvfp4.cu` | Zero-host-sync GPU CSR + 5-tier Expert-LPT + custom SM120 PTX `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` dual-tile W13+Clamped-SwiGLU(`10.0`)+Requant (`256×64` + `64×64`) & resident W2. Gate: `rel_L2 < 1e-4` vs `cuBLASLt`, `0` SASS spills. |
| **`coder-prefill-attn`** | `src/kernels/{swa_prefill.cu,indexer_topk.cu,sparse_mla.cu}` | Unabsorbed `FlashSWA-2` (`Q=64, K=64, D=256`, `+sink`, fused `gated_mla`) + `WF-RegQ16` zero-JIT FP8 tiled indexer with streaming top-511 compaction + 32H absorbed Sparse MLA prefill. Gate: `30L` SWA `< 35 ms / 8K`, `0` spills. |
| **`coder-sp2-engram`** | `src/kernels/p2p_comm.cu`, `src/model/hy41_layer.cpp`, `src/runtime/engram_host.cpp` | Replicated-dense SP2 (`M_sp=4096`/GPU), `336 KiB` SWA halo + `2.68 MiB` Sparse KV/IndexPool sync + latent-space NVFP4-AG (`3.375 MiB`) / BF16-RS (`12 MiB`) via `16 MiB` `p2p_pref_pipe`, plus 10-layer-ahead Engram prefetch. Gate: `64K >= 28K tok/s`, `490K >= 25K tok/s`, `3/3` NIAH PASS. |

### Phase 3 — `DFly2.1` + `M<=8` Fused MLA + CUDA Graphs + Production C++ OpenAI HTTP/SSE Server (`250–350+ tok/s`, `<50 ms` Warm TTFT)
**Goal**: Production-grade low-latency serving matching/exceeding vLLM API parity (`reasoning`, `tool_calls`, `C=1..64`) at `~2×` decode speed and `~10×` faster warm TTFT.

| Parallel Coder | Owned Files | Concrete Deliverables & Acceptance Gate |
|---|---|---|
| **`coder-dfly-graph`** | `src/model/dfly.cpp`, `src/kernels/sparse_mla.cu` (`m8_fused`), `src/runtime/cuda_graph.cpp` | `M<=8` 1-pass fused MLA verify kernel, 5-layer single-stream BF16 `DFly2.1` (`fuse012` + KV/top-k alias `[25,29,33,37,41]` + rank-128 `logit_correction` + `confidence_head` + KV rollback), single-launch full-42L canonical-bucket CUDA Graphs. Gate: `C=1 >= 250 tok/s` (`target 280–350+`), exact `T=0` draft invariance. |
| **`coder-server`** | `src/runtime/{scheduler.cpp,tokenizer.cpp,kv_pool.cpp}`, `src/server/{http_server.cpp,main.cpp}` | Continuous batching (`C=1..64`), Radix `64`-tok prefix cache + SWA snapshot reuse (`64K` warm TTFT `< 50 ms`), C++20 `epoll` HTTP/1.1 + SSE (`/health`, `/metrics`, `/v1/models`, `/v1/chat/completions`), `hy_v4` streaming `<think:opensource>` & `<tool_call:opensource>` parser + `reasoning_effort` normalization (`none/low/off -> no_think`, `high -> high`). |

---

## 9. Risk Register & Mandatory Verification Gates

1. **SM120 PTX `mxf4nvf4` `ptxas` Verification (Day 1)**: Test-compile `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` under both host `nvcc 12.8.93` and container `nvcc 13.0.88`; pin production build to container `nvcc 13.0.88` if CUDA 12.8 lacks any modifier, keeping `cuBLASLt` `VEC16_UE4M3` as bit-exact fallback.
2. **GPU 1 `256 MiB BAR1` Hard Gate**: Every P2P test asserts `bar1_used_mib(gpu1) < 64` (`<= 28 MiB` engine slabs + driver baseline); no allocator may `cudaIpcGetMemHandle` on weights, KV cache, or scratch arenas.
3. **`TVD=0` Numerical Integrity Gate**: Phase 1 enforces exact greedy token-ID match on all 4 `golden_greedy.json` prompts and layer-wise cosine similarity `>= 0.9999` against `golden_layers.npz` (using `--vllm-l0-max-ws2` if L0 `up_proj` differs by `8.43%` vs stock vLLM!) **before** any Phase 2/3 optimization is merged. Opt-in `--attn-proj-fp8` must pass `ΔNLL <= 0.002` + `3/3` `64K/256K/490K` NIAH.
4. **Blackwell SASS Audit Gate**: `make audit-sass` enforces `0 LOCAL / 0 STACK` spills and `0` odd-UR `LDGSTS` on every kernel in `src/kernels/`.
