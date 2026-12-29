# XiaoLong

**Clean-room Blackwell SM120 C++17/CUDA inference engine for Tencent Hunyuan `Hy4.1-flash` — NVFP4 + FP8 Engram + `DFly2.1`, zero Python / zero CUTLASS / zero NCCL.**

`XiaoLong` (`hy41_sm120`) is a standalone, **zero-Python, zero-CUTLASS, zero-NCCL, zero-CMake** C++17 and CUDA (`-arch=sm_120a`) inference engine purpose-built for **`Tencent-Hunyuan/Hy4.1-flash`** (`Preyazz/Hy4.1-flash-NVFP4-EngramFP8`: 220B total / ~11B active LatentMoE, 4-stream Independent Hyper-Connections, asymmetric Sliding-Window + IndexPool Sparse MLA, `60.24 GiB` Host-RAM FP8 Engram, and 5-layer `DFly2.1` parallel speculative drafter) on **2× NVIDIA Blackwell SM120 GPUs** (`2× RTX 6000D`, `2× 83.64 GiB` GDDR7 + host DDR5 RAM).

---

## Verified Benchmark Scorecard (`2× NVIDIA RTX 6000D @ 300W`, Full `512K` KVPool)

All benchmarks below are measured end-to-end on dual `NVIDIA RTX 6000D` GPUs capped at `300W` (`PCIe Gen5 ×16`, NUMA Node 0, **GPU 1 `256 MiB` BAR1 aperture with only `6 MiB` BAR1 used** via CUDA VMM P2P isolation) with the full `524,288`-token (`512K`) `fp8_ds_mla` + `IndexPool` KV cache allocated and **0 runtime JIT compilations**:

| Metric (`2× RTX 6000D`, `300W`, `C=1`, `512K` KVPool) | Stock `vLLM` (`hy41-flash` Config B) | **`XiaoLong` (`hy41_sm120` P3.5 Turbo)** | Speedup / Delta |
|---|---:|---:|---:|
| **Cold Boot → Ready (`153.3 GiB` weights + `60.24 GiB` Engram, `0` JIT)** | `~195 s` | **`17.97 – 18.54 s`** (`6 / 256 MiB` BAR1) | **`10.8×` faster boot** |
| **`64K` (`65,536` tok) Cold Prefill** | `9,090 tok/s` (`7.21 s`) | **`11,183.8 tok/s` (`5.86 s`)** | **`+23.0%` faster** |
| **`72K–79K` Live HTTP Cold Prefill** | `~8,950 tok/s` | **`11,328 – 11,530 tok/s` (`6.39 s @ 72K`)** | **`+27%` faster** |
| **`256K` (`262,144` tok) Cold Prefill** | `8,780 tok/s` (`29.86 s`) | **`11,102.1 tok/s` (`23.61 s`)** | **`+26.4%` faster** |
| **`490K` (`491,520` tok) Cold Prefill** | `7,840 tok/s` (`62.69 s`) | **`10,727.2 tok/s` (`45.82 s`)** | **`+36.8%` faster (`-16.9 s`)** |
| **`79K` (`79,168` tok) Warm Block-64 Radix Prefix-Cache TTFT** | `~198 ms` | **`81.7 ms`** (`34.2 ms` short SSE TTFT) | **`84.8×` vs cold (`2.4×` vs vLLM)** |
| **`M=1` Graphed Decode (`@ 1K / 72K / 490K`)** | `~70 / ~59 / ~44 tok/s` | **`82.4 / 76.1 / 63.7 tok/s`** (`12.14 / 13.14 / 15.70 ms`) | **`+18% / +29% / +45%` faster** |
| **`DFly2.1` (`N=5`) Lossless `TVD=0` Decode (`@ 1K–72K`)** | `~145–190 tok/s` | **`185.5 – 229.9 tok/s`** (`207.4 tok/s @ 72K`, `4.85 tok/step`) | **`1024/1024` bit-exact `TVD=0`** |
| **Blackwell SASS Hygiene (`make audit-sass`, 11 kernel `.o`s)** | Runtime DeepGEMM JIT | **`0` warnings, `0` LOCAL/STACK spills, `0` odd-UR `LDGSTS`** | **100% static AOT binary** |

---

## Architecture & SM120 Kernel Highlights

```mermaid
flowchart LR
    HTTP["Pure-C++17 HTTP/SSE Server\nBPE Tokenizer + hy_v4 Jinja + Tool Parser"] --> PC["Block-64 Radix Prefix Cache\n+ Circular SWA-1024 Snapshot"]
    PC --> ENG["Hy41Engine Dual-GPU Worker Pool\nSP2 Replicated-Dense Prefill / TP2 Half-Read Decode"]
    ENG --> VMM["CUDA VMM P2P Slabs (<= 28 MiB)\n6/256 MiB GPU 1 BAR1 Used"]
    ENG --> ENGRAM["NUMA-0 Pinned 60.24 GiB FP8 Engram\nAsync uint4 H2D Mailbox + FLT_EPSILON iHC"]
    ENG --> ATTN["Mega-Tile FlashSWA-2 (30L, H=64)\n+ Zero-JIT FWHT IndexPool & Split-K Sparse MLA (12L, H=32)"]
    ENG --> MOE["SM120 PTX OMMA.SF.16864 NVFP4 LatentMoE\nBitmask Expert-Dedup (M<=8) + 0-ULP Deterministic CSR (M<=1024)"]
    ENG --> DFLY["3-Graph Persistent DFly2.1 (5L, N=5)\nM=1 Decode + 5L Draft + M=6 Verify (100% TVD=0)"]
```

1. **Native Blackwell SM120 PTX `OMMA.SF.16864` Grouped NVFP4 LatentMoE (`src/kernels/moe_grouped_nvfp4.cu`)**:
   - Drives hardware block-scaled `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` (`group_size=16` `UE4M3` + `FP32` `weight_scale_2 * input_scale`) across all 41 × 512 routed experts (`3072 -> 1536 -> 512E -> 1536 -> 3072`, clamped SwiGLU `limit=10.0` on routed experts, unclamped on Layer 0 & shared experts).
   - **Bitmask Expert-Deduplicated `M <= 8` Decode/Verify (`1.19 ms / 41L @ M=1`, `4.62 ms / 41L @ M=6`)**: Deduplicates `M × 16 <= 128` routes on GPU in 1 CTA (`0` host syncs), loading each unique active expert's `W1/W3/W2` **once** from GDDR7 with `L2::evict_first` while preserving strict **`0-ULP` `M=1..8` batch invariance** for lossless `DFly2.1` verification.
   - **Zero-Sync Persistent CSR Prefill (`127.8 ms / 41L @ M=8192`) + `0-ULP` Deterministic `M <= 1024`**: GPU-built CSR + 64-token chunk splitter handles universal/anchor experts (`max_cnt = 8192`) without overflow, with exact fixed-order FP32 route reduction for `M in [1..1024]` (`0` `atomicAdd` drift).
2. **Mega-Tile `FlashSWA-2` (`30` SWA Layers) & Zero-JIT `IndexPool` Sparse MLA (`12` Sparse Layers)**:
   - **Mega-Tile `FlashSWA-2` (`src/kernels/swa_prefill.cu`, `hy41_sp2.cpp`, `hy41_layer.cpp`)**: Aliases idle MoE scratch (`256 MiB`) during attention to expand `1536` (SP2 `H=64`) / `3072` (TP2 `H=32`) tokens per tile (`960 -> 90` launches/chunk, `3.63×` fewer `kv_b_proj` FLOPs) with exact `+learnable_sink` online softmax, fused `sigmoid(linear_gate)`, and race-free circular-1024 ring commits.
   - **Zero-JIT `IndexPool` Compressed Indexer (`src/kernels/indexer_topk.cu`)**: Ratio-4 FP32 gated softmax pooling + `intra_group_ape` + register-resident 128-point orthogonal Fast Walsh-Hadamard Transform (`1/sqrt(128)`) + power-of-2 FP8 `E4M3FN` (`132 B/group`), `WF-RegQ16` 16-warp prefill scorer, and Multi-CTA Flat-Score Split-K + 3-Pass IEEE-754 Radix Top-511 decode (`0.67 ms / 12L @ 72K`, `0` runtime `nvcc` compiles vs stock vLLM's 81 DeepGEMM JIT kernels).
   - **2-CTA/SM Tensor Core Sparse MLA (`src/kernels/sparse_mla.cu`)**: 128B-coalesced 1-warp-per-token `fp8_ds_mla` (`656 B/tok`) integer `E4M3 × pow2 -> BF16` unpack + half-warp partitioned softmax (`91.2 ms / 12L @ 8K`), plus **`M == 1` zero-copy absorption skip** eliminating `126` transpose/extract CUDA Graph nodes.
3. **CUDA VMM `6 MiB` BAR1-Isolated P2P & Dual-Mode Replicated-Dense SP2 / Half-Read TP2 (`src/kernels/p2p_comm.cu`, `src/model/hy41_sp2.cpp`)**:
   - Maps **only** fixed `<= 28 MiB` staging slabs (`8 MiB` 3-stage `0xFFFFFFFF`-sentinel decode ring + `16 MiB` 4-slot prefill pipe + `4 MiB` control slab) via `cuMemCreate`/`cuMemMap`/`cuMemSetAccess` — keeping GPU 1 BAR1 usage at **`6 / 256 MiB`** while weights (`58.86 GiB/GPU`) and `512K` KV (`5.25 GiB/GPU`) are never P2P/IPC-mapped.
   - **Sequence-Parallel Prefill (`--sp2`)**: Replicates compact dense/shared/attention weights (`+7.06 GiB/GPU`) so prefill exchanges only a `336 KiB` SWA boundary halo and `1536`-dim latent MoE activations (`~7.4×` less PCIe traffic), while decode automatically switches to half-read TP2 (`4–6 µs` fused AllReduce + sandwich RMSNorm).
4. **NUMA-Pinned `60.24 GiB` Host-RAM FP8 Engram Runtime (`src/runtime/engram_host.cpp`, `src/kernels/engram.cu`)**:
   - Pins all 4 FP8 Engram tables (`layers {1, 11, 21, 31}`, `~660M` rows × `96` dims + BF16 `weight_scale_inv` + checkpoint `lookup_table[120818]`) in NUMA-0 DDR5 RAM (`SYS_mbind` + THP hugepages), overlapping 16-worker parallel 3-gram PCG64 rolling-XOR gather and `uint4` pinned PCIe Gen5 H2D DMA 10 layers ahead of compute (`eps = FLT_EPSILON = 2^-23` across all Engram norms & 4-stream iHC gates).
5. **3-Graph Persistent `DFly2.1` Lossless Speculative Decoding (`src/model/hy41_dfly.cpp`, `src/kernels/dfly_kernels.cu`)**:
   - Captures `M=1` target decode, the 5-layer single-stream BF16 `DFly2.1` parallel mask-token drafter (`mtp_fusion` `fuse012` + reused target KV/top-511 snapshots on layers `{25, 29, 33, 37, 41}` + `N=5` sequential rank-128 `logit_correction` steps), and `M=6` target verification into **3 persistent CUDA Graphs**, achieving **`1024/1024` (`100%`) bit-exact `TVD=0` greedy parity** at up to **`229.9 tok/s` (`4.85 tok/step`)**.
6. **Zero-Dependency C++17 BPE Tokenizer, `hy_v4` Jinja Renderer, Block-64 Prefix Cache & OpenAI HTTP/SSE Server (`src/core/tokenizer.cpp`, `src/runtime/prefix_cache.cpp`, `src/server/http_server.cpp`)**:
   - Loads HuggingFace `tokenizer.json` (`120,832` vocab) directly in **`~95 ms`** with byte-level BPE + split UTF-8 streaming decoder, **0-byte-diff** C++ `chat_template.jinja` renderer (`no_think` / `high` + multi-turn tool response merging), 1-char-at-a-time `<think:opensource>` & `<tool_calls:opensource>` SSE stream parser (never leaking partial tags while passing inline XML/SVG immediately), `Block64PrefixCache` with circular SWA tail preservation (`81.7 ms` warm `79K` TTFT), and `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/metrics` (Prometheus + JSON).

---

## Repository Layout

```text
XiaoLong/
├── Makefile                        # Standalone GNU Make build + Blackwell SASS spill/LDGSTS gate
├── README.md                       # Overview, verified benchmarks, build & OpenAI server quickstart
├── docs/
│   ├── SPEC.md                     # Zero-guesswork Hy4.1-flash mathematical & tensor format spec
│   └── DESIGN.md                   # SM120 kernel, BAR1-safe P2P, SP2/TP2 & DFly2.1 system design
├── include/hy41/                   # Public C++17 interfaces (config, comm, engram, kernels, prefix_cache, tokenizer, server, engine)
├── src/
│   ├── core/                       # Config loader, NUMA/BAR1/NVML sys_utils, VRAM arena, C++17 BPE tokenizer & hy_v4 template
│   ├── weights/                    # Zero-copy mmap safetensors reader & parallel TP2/SP2 NVFP4 scale-swizzling loader
│   ├── kernels/                    # 11 SM120 CUDA kernel modules (OMMA.SF.16864 MoE, FlashSWA-2, FWHT/Radix IndexPool, Sparse MLA, VMM P2P, iHC, Engram, DFly)
│   ├── runtime/                    # 512K fp8_ds_mla + IndexPool KVPool, Block-64 Radix Prefix Cache, NUMA-0 Engram host pool
│   ├── model/                      # 42-layer TP2/SP2 forward, CUDA Graph capture/replay & 5-layer DFly2.1 speculative loop
│   └── server/                     # Zero-dep POSIX OpenAI HTTP/SSE + Tool-Call server & hy41_sm120 CLI
└── tests/                          # 8 unit, SASS, oracle TVD=0, DFly2.1 parity & pure-CPU tokenizer/HTTP test suites
```

---

## Build & Blackwell SASS Safety Audit

### Prerequisites
- **GPUs**: `2× NVIDIA Blackwell SM120` GPUs (`>= 80 GiB` VRAM each, e.g., `2× RTX 6000D` / `RTX PRO 6000 Blackwell`)
- **Host RAM**: `>= 96 GiB` DDR5 RAM (`~65 GiB` used for NUMA-pinned FP8 Engram tables + staging; or pass `--no-engram` for smoke testing on smaller RAM hosts)
- **Toolchain**: Linux `x86_64`, `g++ >= 12` (C++17), CUDA Toolkit **`12.8+` or `13.0+`** (`nvcc` supporting `-arch=sm_120a`, `libcublasLt`, `libcudart`, `libcuda`; `libnuma-dev` optional — falls back automatically to Linux `SYS_mbind` / `dlopen`)
- **Checkpoint**: `Preyazz/Hy4.1-flash-NVFP4-EngramFP8` (`15` safetensors shards + `config.json` + `tokenizer.json`)

### Compile All Binaries & Audit SASS

```bash
make clean
make -j16 all test_moe_ptx_bench test_dfly_parity test_server_tokenizer
make audit-sass
```

`make audit-sass` inspects every compiled `.o` under `build/obj/kernels/` with `cuobjdump --dump-resource-usage` and `cuobjdump --dump-sass`, failing the build if **any** kernel exhibits `LOCAL` or `STACK` register spills or odd-uniform-register `LDGSTS` descriptors.

> **Pure-CPU Host Test (macOS & Linux, Zero CUDA Required)**:
> `make test_server_tokenizer && ./build/bin/test_server_tokenizer` compiles and runs the BPE tokenizer, `hy_v4` chat/tool template, 1-char streaming CoT/SVG/tool parser, 64K Block-64 Radix Prefix Cache, and HTTP/SSE server suite on any POSIX CPU.

---

## Quickstart: CLI Benchmark & OpenAI HTTP/SSE Server

Set `HY41_MODEL_DIR` (or pass `--model-dir /path/to/Hy4.1-flash-NVFP4-EngramFP8`):

```bash
export HY41_MODEL_DIR=/path/to/Hy4.1-flash-NVFP4-EngramFP8
```

### 1. Launch Production OpenAI-Compatible HTTP/SSE Server (`--serve`)

```bash
./build/bin/hy41_sm120 \
  --model-dir "$HY41_MODEL_DIR" \
  --serve --host 127.0.0.1 --port 18263 \
  --served-model-name hy4.1-flash \
  --ptx-moe --sp2 --cuda-graph --dfly --dfly-n 5 --prefix-cache
```

Supported endpoints:
- `GET /health` — Readiness probe (`200 OK`)
- `GET /v1/models` — Lists `hy4.1-flash` (`max_model_len: 524288`)
- `POST /v1/chat/completions` — JSON & `stream: true` SSE (`reasoning_effort`: `"none"` / `"off"` / `"low"` → `no_think`; `"medium"` / `"high"` / `"xhigh"` → `<think:opensource>` separated into `reasoning_content`; OpenAI `tools` → `finish_reason: "tool_calls"` + structured `tool_calls`)
- `POST /v1/completions` — Raw prompt completions (JSON & SSE)
- `GET /metrics` — Prometheus text exposition (or `GET /metrics?format=json` for structured prefix-cache, TTFT, prefill/decode token, and DFly acceptance counters)

Example streaming chat + tool-call request:

```bash
curl -N http://127.0.0.1:18263/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "hy4.1-flash",
    "stream": true,
    "reasoning_effort": "high",
    "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }]
  }'
```

### 2. Direct CLI Generation & Long-Context (`64K` / `256K` / `490K`) Benchmark

```bash
# Single-prompt CLI generation with DFly2.1 speculative decoding
./build/bin/hy41_sm120 \
  --model-dir "$HY41_MODEL_DIR" \
  --ptx-moe --sp2 --cuda-graph --dfly --dfly-n 5 \
  --prompt "Explain why Fast Walsh-Hadamard Transform accelerates sparse MLA indexing." \
  --max-tokens 256

# 490K (491,520-token) cold prefill + graphed DFly2.1 decode throughput benchmark
./build/bin/hy41_sm120 \
  --model-dir "$HY41_MODEL_DIR" \
  --ptx-moe --sp2 --cuda-graph --dfly --dfly-n 5 \
  --bench --prefill-len 491520 --decode-steps 128
```

---

## Verification & Parity Gate Suite

| Binary | What It Verifies |
|---|---|
| `test_p2p_bar1` | Dual-GPU CUDA VMM P2P collectives (`AllReduce`, fused sandwich `RMSNorm`, `AllGather`, `ReduceScatter`, `Argmax`), CUDA Graph replay & **GPU 1 BAR1 `< 64 MiB` hard gate** (`6 MiB` measured) |
| `test_nvfp4_parity` | `cuBLASLt` `VEC16_UE4M3` NVFP4 vs custom `M<=8` Warp-GEMV, Layer-0 `max(ws2)` parity, 4-stream FP32 `iHC` pre/post/head, interleaved mRoPE & clamped/unclamped SwiGLU |
| `test_swa_mla_sink` | `fp8_ds_mla` (`656 B/tok`) pack/dequant, circular SWA-1024 + `+learnable_sink`, `IndexPool` ratio-4 gated softmax + 128-pt FWHT, Split-K Radix Top-511, Tensor Core Sparse MLA & 6× `*_graph` kernels |
| `test_moe_ptx_bench` | SM120 PTX `OMMA.SF.16864` grouped MoE accuracy, **`14/14` strict `0-ULP` `M=1 vs M=6` batch invariance**, **`0-ULP` run-to-run & chunk-split determinism (`M <= 1024`)**, and `M=8192` skew throughput |
| `test_engram_mailbox` | NUMA-0 PCG64 rolling-XOR 3-gram hash across 64 prime buckets, `FP8 × BF16 weight_scale_inv`, `FLT_EPSILON` per-head & 4-stream iHC gated residual update |
| `test_oracle_tvd0` | End-to-end 42-layer intermediate hook cosine parity (`16/16` hooks vs vLLM oracle `.npz`), 64-step greedy completion match, and **Gate C (`1024` & `512+512` SP2 vs TP2 multi-chunk parity + 20-hook auto-bisector)** |
| `test_dfly_parity` | End-to-end **lossless `TVD=0` (`256/256` & `1024/1024` bit-exact greedy token parity)** between `M=1` target decode and 3-Graph `DFly2.1` (`N=5`) speculative decode |
| `test_server_tokenizer` | Pure-CPU host suite: HF `tokenizer.json` BPE + split multibyte UTF-8 decode, `hy_v4` chat/tool template, 1-char streaming CoT/SVG/tool parser, repetition guard, 64K Block-64 Radix Prefix Cache & HTTP/SSE endpoints |

---

## Specification & Design Documentation

- **[`docs/SPEC.md`](docs/SPEC.md)** — Complete mathematical and byte-level tensor specification for `Hy4.1-flash` (`254,172` checkpoint tensors, 4-stream `iHC`, sandwich norms, gated MLA, `IndexPool` FWHT + top-511+partial group math, `FLT_EPSILON` FP8 Engram, LatentMoE NVFP4, 5-layer `DFly2.1`, `hy_v4` special tokens, and exact VRAM/RAM budgets).
- **[`docs/DESIGN.md`](docs/DESIGN.md)** — Blackwell SM120 kernel architecture, `28 MiB` BAR1-isolated P2P protocol, Dual-Mode Replicated-Dense SP2 / Half-Read TP2 dataflow, persistent CUDA Graph topology, and serving stack design.
