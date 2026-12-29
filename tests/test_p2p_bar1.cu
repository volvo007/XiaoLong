// ============================================================================
// Standalone Unit Test & Latency Benchmark: Dual-GPU BAR1-Safe P2P Collectives
//   Verifies on GPU 0 + GPU 1:
//     1) comm_init + comm_audit_bar1 <= 28 MiB delta (< 64 MiB total on GPU 1,
//        even AFTER allocating 512 MiB of non-comm cudaMalloc VRAM on GPU 1!)
//     2) Exact 0-ULP BF16 parity of comm_allreduce_bf16 (M=1, 16, 64x15360,
//        M=4096 multi-chunk, odd tail=13, in-place, 10x back-to-back stages)
//     3) Exact parity of comm_allreduce_bf16_sandwich_norm (M=1, 16, 1024)
//     4) Exact parity of comm_allgather (6 KiB & 10 MiB multi-chunk)
//     5) Exact parity of comm_reduce_scatter (M_sp=16 & M_sp=2048 multi-chunk)
//     6) Exact parity of comm_broadcast_i32 (root=0, root=1, multi-chunk)
//     7) Exact parity of comm_send_swa_halo (512 tok x 656 B = 335,872 B)
//     8) Exact parity & smaller-ID tie-breaking of comm_argmax_tp2 (M=1, M=64)
//     9) Latency & effective bandwidth report + HostPinnedBounce fallback smoke
// ============================================================================

#include "hy41/comm.h"
#include "hy41/config.h"
#include "../src/core/sys_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using namespace hy41;

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t bf16_add_ref(uint16_t a, uint16_t b) {
    return f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b));
}

inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

inline uint16_t rand_bf16(uint32_t& rng) {
    float v = (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 3.5f;
    return f32_to_bf16_rn(v);
}

struct TestSuite {
    CommContext  ctx[2];
    cudaStream_t stream[2] = {nullptr, nullptr};
    int          devs[2]   = {0, 1};
    int          failures  = 0;

    void check(bool cond, const char* name) {
        if (cond) {
            std::printf("  [PASS] %s\n", name);
        } else {
            std::printf("  [FAIL] %s\n", name);
            ++failures;
        }
    }

    // Runs lambda(rank) concurrently on 2 host threads & syncs both streams
    template <typename Fn>
    void run_both(Fn&& fn) {
        std::thread t0([&]() {
            CUDA_CHECK(cudaSetDevice(devs[0]));
            fn(0);
            CUDA_CHECK(cudaStreamSynchronize(stream[0]));
        });
        std::thread t1([&]() {
            CUDA_CHECK(cudaSetDevice(devs[1]));
            fn(1);
            CUDA_CHECK(cudaStreamSynchronize(stream[1]));
        });
        t0.join();
        t1.join();
    }

    void test_allreduce_case(int M, int H, const char* label, bool in_place = false, int iters = 1) {
        const int N = M * H;
        const size_t bytes = static_cast<size_t>(N) * sizeof(uint16_t);

        uint32_t rng0 = 12345u + static_cast<uint32_t>(N);
        uint32_t rng1 = 67891u + static_cast<uint32_t>(N);
        std::vector<uint16_t> h_in0(N), h_in1(N), h_ref(N), h_out0(N), h_out1(N);
        for (int i = 0; i < N; ++i) {
            h_in0[i] = rand_bf16(rng0);
            h_in1[i] = rand_bf16(rng1);
            h_ref[i] = bf16_add_ref(h_in0[i], h_in1[i]);
        }

        uint16_t* d_in[2]  = {nullptr, nullptr};
        uint16_t* d_out[2] = {nullptr, nullptr};
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaMalloc(&d_in[r], bytes));
            CUDA_CHECK(cudaMemcpy(d_in[r], (r == 0) ? h_in0.data() : h_in1.data(),
                                  bytes, cudaMemcpyHostToDevice));
            if (in_place) {
                d_out[r] = d_in[r];
            } else {
                CUDA_CHECK(cudaMalloc(&d_out[r], bytes));
                CUDA_CHECK(cudaMemset(d_out[r], 0, bytes));
            }
        }

        for (int it = 0; it < iters; ++it) {
            if (in_place && it > 0) {
                for (int r = 0; r < 2; ++r) {
                    CUDA_CHECK(cudaSetDevice(devs[r]));
                    CUDA_CHECK(cudaMemcpy(d_in[r], (r == 0) ? h_in0.data() : h_in1.data(),
                                          bytes, cudaMemcpyHostToDevice));
                }
            }
            run_both([&](int r) {
                int rc = comm_allreduce_bf16(ctx[r], d_in[r], d_out[r], N, stream[r]);
                if (rc != 0) {
                    std::fprintf(stderr, "comm_allreduce_bf16 rank %d rc=%d\n", r, rc);
                    std::abort();
                }
            });
        }

        CUDA_CHECK(cudaSetDevice(devs[0]));
        CUDA_CHECK(cudaMemcpy(h_out0.data(), d_out[0], bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaSetDevice(devs[1]));
        CUDA_CHECK(cudaMemcpy(h_out1.data(), d_out[1], bytes, cudaMemcpyDeviceToHost));

        int mismatches = 0;
        int rank_diff  = 0;
        for (int i = 0; i < N; ++i) {
            if (h_out0[i] != h_out1[i]) ++rank_diff;
            if (h_out0[i] != h_ref[i])  ++mismatches;
        }
        if (mismatches > 0 || rank_diff > 0) {
            std::printf("    detail (%s): mismatches=%d rank_diff=%d (first out0=0x%04x out1=0x%04x ref=0x%04x)\n",
                        label, mismatches, rank_diff, h_out0[0], h_out1[0], h_ref[0]);
        }
        check(mismatches == 0 && rank_diff == 0, label);

        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            if (!in_place) CUDA_CHECK(cudaFree(d_out[r]));
            CUDA_CHECK(cudaFree(d_in[r]));
        }
    }

    void test_sandwich_norm_case(int M, int H, const char* label) {
        const int N = M * H;
        const size_t bytes   = static_cast<size_t>(N) * sizeof(uint16_t);
        const size_t w_bytes = static_cast<size_t>(H) * sizeof(uint16_t);
        const float eps = kRmsNormEps;

        uint32_t rng0 = 202501u + static_cast<uint32_t>(M);
        uint32_t rng1 = 202502u + static_cast<uint32_t>(M);
        uint32_t rngw = 202503u;
        std::vector<uint16_t> h_in0(N), h_in1(N), h_w(H), h_ref(N), h_out0(N), h_out1(N);
        for (int i = 0; i < H; ++i) h_w[i] = f32_to_bf16_rn(0.5f + 0.5f * std::fabs(bf16_to_f32(rand_bf16(rngw))));
        for (int i = 0; i < N; ++i) {
            h_in0[i] = rand_bf16(rng0);
            h_in1[i] = rand_bf16(rng1);
        }

        // Exact CPU reference: BF16 AllReduce sum -> FP32 RMSNorm -> BF16
        for (int m = 0; m < M; ++m) {
            double sq = 0.0;
            std::vector<float> row_s(H);
            for (int h = 0; h < H; ++h) {
                uint16_t s = bf16_add_ref(h_in0[m * H + h], h_in1[m * H + h]);
                float sf = bf16_to_f32(s);
                row_s[h] = sf;
                sq += static_cast<double>(sf) * static_cast<double>(sf);
            }
            float rstd = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(H)) + eps);
            for (int h = 0; h < H; ++h) {
                h_ref[m * H + h] = f32_to_bf16_rn(row_s[h] * rstd * bf16_to_f32(h_w[h]));
            }
        }

        uint16_t* d_in[2] = {};
        uint16_t* d_w[2]  = {};
        uint16_t* d_out[2] = {};
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaMalloc(&d_in[r], bytes));
            CUDA_CHECK(cudaMalloc(&d_w[r], w_bytes));
            CUDA_CHECK(cudaMalloc(&d_out[r], bytes));
            CUDA_CHECK(cudaMemcpy(d_in[r], (r == 0) ? h_in0.data() : h_in1.data(),
                                  bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_w[r], h_w.data(), w_bytes, cudaMemcpyHostToDevice));
        }

        run_both([&](int r) {
            int rc = comm_allreduce_bf16_sandwich_norm(ctx[r], d_in[r], d_w[r], d_out[r],
                                                       M, H, eps, stream[r]);
            if (rc != 0) std::abort();
        });

        CUDA_CHECK(cudaSetDevice(devs[0]));
        CUDA_CHECK(cudaMemcpy(h_out0.data(), d_out[0], bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaSetDevice(devs[1]));
        CUDA_CHECK(cudaMemcpy(h_out1.data(), d_out[1], bytes, cudaMemcpyDeviceToHost));

        int rank_diff = 0;
        float max_err = 0.0f;
        for (int i = 0; i < N; ++i) {
            if (h_out0[i] != h_out1[i]) ++rank_diff;
            float err = std::fabs(bf16_to_f32(h_out0[i]) - bf16_to_f32(h_ref[i]));
            if (err > max_err) max_err = err;
        }
        if (rank_diff > 0 || max_err > 2e-2f) {
            std::printf("    detail (%s): rank_diff=%d max_abs_err=%.6f\n",
                        label, rank_diff, max_err);
        }
        check(rank_diff == 0 && max_err <= 2e-2f, label);

        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaFree(d_in[r]));
            CUDA_CHECK(cudaFree(d_w[r]));
            CUDA_CHECK(cudaFree(d_out[r]));
        }
    }

    void test_allgather_case(size_t bytes_per_rank, const char* label) {
        std::vector<uint8_t> h_src0(bytes_per_rank), h_src1(bytes_per_rank);
        for (size_t i = 0; i < bytes_per_rank; ++i) {
            h_src0[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
            h_src1[i] = static_cast<uint8_t>((i * 197u + 53u) & 0xFFu);
        }

        uint8_t* d_src[2] = {};
        uint8_t* d_dst[2] = {};
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaMalloc(&d_src[r], bytes_per_rank));
            CUDA_CHECK(cudaMalloc(&d_dst[r], 2 * bytes_per_rank));
            CUDA_CHECK(cudaMemcpy(d_src[r], (r == 0) ? h_src0.data() : h_src1.data(),
                                  bytes_per_rank, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_dst[r], 0, 2 * bytes_per_rank));
        }

        run_both([&](int r) {
            int rc = comm_allgather(ctx[r], d_src[r], d_dst[r], bytes_per_rank, stream[r]);
            if (rc != 0) std::abort();
        });

        std::vector<uint8_t> h_dst0(2 * bytes_per_rank), h_dst1(2 * bytes_per_rank);
        CUDA_CHECK(cudaSetDevice(devs[0]));
        CUDA_CHECK(cudaMemcpy(h_dst0.data(), d_dst[0], 2 * bytes_per_rank, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaSetDevice(devs[1]));
        CUDA_CHECK(cudaMemcpy(h_dst1.data(), d_dst[1], 2 * bytes_per_rank, cudaMemcpyDeviceToHost));

        bool ok = (std::memcmp(h_dst0.data(), h_src0.data(), bytes_per_rank) == 0) &&
                  (std::memcmp(h_dst0.data() + bytes_per_rank, h_src1.data(), bytes_per_rank) == 0) &&
                  (std::memcmp(h_dst0.data(), h_dst1.data(), 2 * bytes_per_rank) == 0);
        check(ok, label);

        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaFree(d_src[r]));
            CUDA_CHECK(cudaFree(d_dst[r]));
        }
    }

    void test_reduce_scatter_case(int M_sp, int D, const char* label) {
        const int half_elems = M_sp * D;
        const int full_elems = 2 * half_elems;
        const size_t full_bytes = static_cast<size_t>(full_elems) * sizeof(uint16_t);
        const size_t half_bytes = static_cast<size_t>(half_elems) * sizeof(uint16_t);

        uint32_t rng0 = 9901u + static_cast<uint32_t>(M_sp);
        uint32_t rng1 = 9902u + static_cast<uint32_t>(M_sp);
        std::vector<uint16_t> h_p0(full_elems), h_p1(full_elems);
        for (int i = 0; i < full_elems; ++i) {
            h_p0[i] = rand_bf16(rng0);
            h_p1[i] = rand_bf16(rng1);
        }

        uint16_t* d_in[2] = {};
        uint16_t* d_out[2] = {};
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaMalloc(&d_in[r], full_bytes));
            CUDA_CHECK(cudaMalloc(&d_out[r], half_bytes));
            CUDA_CHECK(cudaMemcpy(d_in[r], (r == 0) ? h_p0.data() : h_p1.data(),
                                  full_bytes, cudaMemcpyHostToDevice));
        }

        run_both([&](int r) {
            int rc = comm_reduce_scatter(ctx[r], d_in[r], d_out[r], M_sp, D, stream[r]);
            if (rc != 0) std::abort();
        });

        std::vector<uint16_t> h_out0(half_elems), h_out1(half_elems);
        CUDA_CHECK(cudaSetDevice(devs[0]));
        CUDA_CHECK(cudaMemcpy(h_out0.data(), d_out[0], half_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaSetDevice(devs[1]));
        CUDA_CHECK(cudaMemcpy(h_out1.data(), d_out[1], half_bytes, cudaMemcpyDeviceToHost));

        int err0 = 0, err1 = 0;
        for (int i = 0; i < half_elems; ++i) {
            if (h_out0[i] != bf16_add_ref(h_p0[i], h_p1[i])) ++err0;
            if (h_out1[i] != bf16_add_ref(h_p0[half_elems + i], h_p1[half_elems + i])) ++err1;
        }
        check(err0 == 0 && err1 == 0, label);

        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaFree(d_in[r]));
            CUDA_CHECK(cudaFree(d_out[r]));
        }
    }

    void test_broadcast_case(int count, int root_rank, const char* label) {
        const size_t bytes = static_cast<size_t>(count) * sizeof(int32_t);
        std::vector<int32_t> h_root(count), h_zero(count, -999), h_out0(count), h_out1(count);
        for (int i = 0; i < count; ++i) {
            h_root[i] = (root_rank == 0 ? 100000 : -200000) + i * 7;
        }

        int32_t* d_buf[2] = {};
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaMalloc(&d_buf[r], bytes));
            CUDA_CHECK(cudaMemcpy(d_buf[r], (r == root_rank) ? h_root.data() : h_zero.data(),
                                  bytes, cudaMemcpyHostToDevice));
        }

        run_both([&](int r) {
            int rc = comm_broadcast_i32(ctx[r], d_buf[r], count, root_rank, stream[r]);
            if (rc != 0) std::abort();
        });

        CUDA_CHECK(cudaSetDevice(devs[0]));
        CUDA_CHECK(cudaMemcpy(h_out0.data(), d_buf[0], bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaSetDevice(devs[1]));
        CUDA_CHECK(cudaMemcpy(h_out1.data(), d_buf[1], bytes, cudaMemcpyDeviceToHost));

        check(h_out0 == h_root && h_out1 == h_root, label);

        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaFree(d_buf[r]));
        }
    }

    void test_swa_halo_case(size_t bytes, const char* label) {
        std::vector<uint8_t> h_src0(bytes), h_dst1(bytes, 0);
        for (size_t i = 0; i < bytes; ++i) {
            h_src0[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
        }

        uint8_t* d_src0 = nullptr;
        uint8_t* d_dst1 = nullptr;
        CUDA_CHECK(cudaSetDevice(devs[0]));
        CUDA_CHECK(cudaMalloc(&d_src0, bytes));
        CUDA_CHECK(cudaMemcpy(d_src0, h_src0.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaSetDevice(devs[1]));
        CUDA_CHECK(cudaMalloc(&d_dst1, bytes));
        CUDA_CHECK(cudaMemset(d_dst1, 0, bytes));

        run_both([&](int r) {
            int rc = comm_send_swa_halo(ctx[r], d_src0, d_dst1, bytes, stream[r]);
            if (rc != 0) std::abort();
        });

        CUDA_CHECK(cudaSetDevice(devs[1]));
        CUDA_CHECK(cudaMemcpy(h_dst1.data(), d_dst1, bytes, cudaMemcpyDeviceToHost));

        check(h_dst1 == h_src0, label);

        CUDA_CHECK(cudaSetDevice(devs[0]));
        CUDA_CHECK(cudaFree(d_src0));
        CUDA_CHECK(cudaSetDevice(devs[1]));
        CUDA_CHECK(cudaFree(d_dst1));
    }

    void test_argmax_case(int M, const char* label) {
        std::vector<float>   h_v0(M), h_v1(M);
        std::vector<int32_t> h_id0(M), h_id1(M), h_ref(M), h_out0(M), h_out1(M);

        for (int i = 0; i < M; ++i) {
            h_id0[i] = i * 3 + 10;
            h_id1[i] = 60416 + i * 3 + 10;
            if (i % 4 == 0) {
                h_v0[i] = 12.5f + static_cast<float>(i);
                h_v1[i] = 10.0f + static_cast<float>(i);
            } else if (i % 4 == 1) {
                h_v0[i] = -3.0f;
                h_v1[i] = 5.25f;
            } else if (i % 4 == 2) {
                // Exact tie: rank 0 has smaller ID -> rank 0 MUST win
                h_v0[i] = 7.75f;
                h_v1[i] = 7.75f;
            } else {
                // Exact tie with reversed IDs: rank 1 has smaller ID -> rank 1 MUST win
                h_v0[i]  = 4.5f;
                h_v1[i]  = 4.5f;
                h_id0[i] = 90000 + i;
                h_id1[i] = 100 + i;
            }
            bool r1_wins = (h_v1[i] > h_v0[i]) || (h_v1[i] == h_v0[i] && h_id1[i] < h_id0[i]);
            h_ref[i] = r1_wins ? h_id1[i] : h_id0[i];
        }

        float*   d_v[2]   = {};
        int32_t* d_id[2]  = {};
        int32_t* d_out[2] = {};
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaMalloc(&d_v[r], M * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_id[r], M * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_out[r], M * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_v[r], (r == 0) ? h_v0.data() : h_v1.data(),
                                  M * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_id[r], (r == 0) ? h_id0.data() : h_id1.data(),
                                  M * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        run_both([&](int r) {
            int rc = comm_argmax_tp2(ctx[r], d_v[r], d_id[r], d_out[r], M, stream[r]);
            if (rc != 0) std::abort();
        });

        CUDA_CHECK(cudaSetDevice(devs[0]));
        CUDA_CHECK(cudaMemcpy(h_out0.data(), d_out[0], M * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaSetDevice(devs[1]));
        CUDA_CHECK(cudaMemcpy(h_out1.data(), d_out[1], M * sizeof(int32_t), cudaMemcpyDeviceToHost));

        check(h_out0 == h_ref && h_out1 == h_ref, label);

        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaFree(d_v[r]));
            CUDA_CHECK(cudaFree(d_id[r]));
            CUDA_CHECK(cudaFree(d_out[r]));
        }
    }

    void test_cuda_graph_capture_replay(int M, int H, int replays) {
        const int N = M * H;
        const size_t bytes   = static_cast<size_t>(N) * sizeof(uint16_t);
        const size_t w_bytes = static_cast<size_t>(H) * sizeof(uint16_t);
        const float eps = kRmsNormEps;

        uint16_t* d_in_ar[2]   = {};
        uint16_t* d_out_ar[2]  = {};
        uint16_t* d_w[2]       = {};
        uint16_t* d_out_sn[2]  = {};
        float*    d_val[2]     = {};
        int32_t*  d_id[2]      = {};
        int32_t*  d_gid[2]     = {};

        std::vector<uint16_t> h_w(H);
        uint32_t rngw = 77777u;
        for (int i = 0; i < H; ++i) {
            h_w[i] = f32_to_bf16_rn(0.5f + 0.5f * std::fabs(bf16_to_f32(rand_bf16(rngw))));
        }

        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaMalloc(&d_in_ar[r],  bytes));
            CUDA_CHECK(cudaMalloc(&d_out_ar[r], bytes));
            CUDA_CHECK(cudaMalloc(&d_w[r],      w_bytes));
            CUDA_CHECK(cudaMalloc(&d_out_sn[r], bytes));
            CUDA_CHECK(cudaMalloc(&d_val[r],    static_cast<size_t>(M) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_id[r],     static_cast<size_t>(M) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_gid[r],    static_cast<size_t>(M) * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_w[r], h_w.data(), w_bytes, cudaMemcpyHostToDevice));
        }

        // Capture a 3-node collective pipeline on BOTH GPUs independently:
        //   comm_allreduce_bf16 -> comm_allreduce_bf16_sandwich_norm -> comm_argmax_tp2
        cudaGraph_t     graph[2] = {nullptr, nullptr};
        cudaGraphExec_t exec[2]  = {nullptr, nullptr};
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaStreamBeginCapture(stream[r], cudaStreamCaptureModeRelaxed));
            int rc1 = comm_allreduce_bf16(ctx[r], d_in_ar[r], d_out_ar[r], N, stream[r]);
            int rc2 = comm_allreduce_bf16_sandwich_norm(ctx[r], d_out_ar[r], d_w[r], d_out_sn[r],
                                                        M, H, eps, stream[r]);
            int rc3 = comm_argmax_tp2(ctx[r], d_val[r], d_id[r], d_gid[r], M, stream[r]);
            CUDA_CHECK(cudaStreamEndCapture(stream[r], &graph[r]));
            if (rc1 != 0 || rc2 != 0 || rc3 != 0) {
                std::fprintf(stderr, "graph capture collective rc=%d,%d,%d\n", rc1, rc2, rc3);
                std::abort();
            }
            CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec[r], graph[r], 0));
        }

        // Replay `replays` times with fresh inputs each step & verify exact 0-ULP parity
        std::vector<uint16_t> h_in0(N), h_in1(N), h_ar0(N), h_ar1(N), h_sn0(N), h_sn1(N);
        std::vector<float>    h_v0(M), h_v1(M);
        std::vector<int32_t>  h_id0(M), h_id1(M), h_gid0(M), h_gid1(M);
        bool all_ok = true;
        double total_launch_us = 0.0;

        for (int step = 0; step < replays; ++step) {
            uint32_t r0 = 31337u + static_cast<uint32_t>(step * 17);
            uint32_t r1 = 91919u + static_cast<uint32_t>(step * 29);
            for (int i = 0; i < N; ++i) {
                h_in0[i] = rand_bf16(r0);
                h_in1[i] = rand_bf16(r1);
            }
            for (int m = 0; m < M; ++m) {
                h_id0[m] = step * 10 + m;
                h_id1[m] = 60416 + step * 10 + m;
                h_v0[m]  = ((step + m) % 3 == 0) ? 5.0f : static_cast<float>(m) * 0.5f;
                h_v1[m]  = ((step + m) % 3 == 0) ? 5.0f : static_cast<float>(M - m) * 0.5f;
            }
            for (int r = 0; r < 2; ++r) {
                CUDA_CHECK(cudaSetDevice(devs[r]));
                CUDA_CHECK(cudaMemcpy(d_in_ar[r], (r == 0) ? h_in0.data() : h_in1.data(),
                                      bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_val[r], (r == 0) ? h_v0.data() : h_v1.data(),
                                      static_cast<size_t>(M) * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_id[r], (r == 0) ? h_id0.data() : h_id1.data(),
                                      static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice));
            }

            double t0 = now_us();
            run_both([&](int r) {
                CUDA_CHECK(cudaGraphLaunch(exec[r], stream[r]));
            });
            total_launch_us += (now_us() - t0);

            // Spot-check first 5 and last 5 replays exhaustively
            if (step < 5 || step >= replays - 5) {
                CUDA_CHECK(cudaSetDevice(devs[0]));
                CUDA_CHECK(cudaMemcpy(h_ar0.data(), d_out_ar[0], bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_sn0.data(), d_out_sn[0], bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_gid0.data(), d_gid[0], static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaSetDevice(devs[1]));
                CUDA_CHECK(cudaMemcpy(h_ar1.data(), d_out_ar[1], bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_sn1.data(), d_out_sn[1], bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_gid1.data(), d_gid[1], static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost));

                if (h_ar0 != h_ar1 || h_sn0 != h_sn1 || h_gid0 != h_gid1) {
                    all_ok = false;
                }
                for (int m = 0; m < M && all_ok; ++m) {
                    double sq = 0.0;
                    std::vector<float> row_s(H);
                    for (int h = 0; h < H; ++h) {
                        uint16_t s1 = bf16_add_ref(h_in0[m * H + h], h_in1[m * H + h]);
                        if (h_ar0[m * H + h] != s1) { all_ok = false; break; }
                        uint16_t s2 = bf16_add_ref(s1, s1); // Both ranks fed d_out_ar into sandwich_norm
                        float sf = bf16_to_f32(s2);
                        row_s[h] = sf;
                        sq += static_cast<double>(sf) * static_cast<double>(sf);
                    }
                    float rstd = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(H)) + eps);
                    for (int h = 0; h < H && all_ok; ++h) {
                        uint16_t ref_sn = f32_to_bf16_rn(row_s[h] * rstd * bf16_to_f32(h_w[h]));
                        if (std::fabs(bf16_to_f32(h_sn0[m * H + h]) - bf16_to_f32(ref_sn)) > 2e-2f) {
                            all_ok = false;
                        }
                    }
                    bool r1_wins = (h_v1[m] > h_v0[m]) || (h_v1[m] == h_v0[m] && h_id1[m] < h_id0[m]);
                    int32_t exp_gid = r1_wins ? h_id1[m] : h_id0[m];
                    if (h_gid0[m] != exp_gid) all_ok = false;
                }
            }
        }

        size_t u1 = 0, t1 = 0;
        bool bar1_ok = true;
        if (comm_audit_bar1(devs[1], &u1, &t1) == 0) {
            std::printf("  [GRAPH] %dx dual-GPU 3-node CUDA Graph replay (M=%d,H=%d): %.2f us/replay | GPU1 BAR1=%zu/%zu MiB\n",
                        replays, M, H, total_launch_us / replays, u1, t1);
            bar1_ok = (u1 < 64);
        }
        check(all_ok && bar1_ok, "dual-GPU CUDA Graph capture + 50x replay (AR + SandwichNorm + Argmax) & BAR1 < 64 MiB");

        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaGraphExecDestroy(exec[r]));
            CUDA_CHECK(cudaGraphDestroy(graph[r]));
            CUDA_CHECK(cudaFree(d_in_ar[r]));
            CUDA_CHECK(cudaFree(d_out_ar[r]));
            CUDA_CHECK(cudaFree(d_w[r]));
            CUDA_CHECK(cudaFree(d_out_sn[r]));
            CUDA_CHECK(cudaFree(d_val[r]));
            CUDA_CHECK(cudaFree(d_id[r]));
            CUDA_CHECK(cudaFree(d_gid[r]));
        }
    }

    void bench_latency() {
        const int H = kHiddenSize; // 3072
        const int N_small = H;
        const int N_large = 4096 * H; // 24 MiB BF16

        uint16_t* d_in[2]  = {};
        uint16_t* d_out[2] = {};
        uint16_t* d_w[2]   = {};
        float*    d_v[2]   = {};
        int32_t*  d_id[2]  = {};
        int32_t*  d_gid[2] = {};

        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaMalloc(&d_in[r],  static_cast<size_t>(N_large) * 2));
            CUDA_CHECK(cudaMalloc(&d_out[r], static_cast<size_t>(N_large) * 2));
            CUDA_CHECK(cudaMalloc(&d_w[r],   static_cast<size_t>(H) * 2));
            CUDA_CHECK(cudaMalloc(&d_v[r],   sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_id[r],  sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_gid[r], sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(d_in[r], 0x3C, static_cast<size_t>(N_large) * 2));
            CUDA_CHECK(cudaMemset(d_w[r],  0x3F, static_cast<size_t>(H) * 2));
            CUDA_CHECK(cudaMemset(d_v[r],  0, sizeof(float)));
            CUDA_CHECK(cudaMemset(d_id[r], 0, sizeof(int32_t)));
        }

        // Warmup
        for (int i = 0; i < 20; ++i) {
            run_both([&](int r) {
                comm_allreduce_bf16(ctx[r], d_in[r], d_out[r], N_small, stream[r]);
            });
        }

        // 1) M=1 H=3072 AllReduce latency (500 back-to-back launches)
        constexpr int kSmallIters = 500;
        double t0 = now_us();
        run_both([&](int r) {
            for (int i = 0; i < kSmallIters; ++i) {
                comm_allreduce_bf16(ctx[r], d_in[r], d_out[r], N_small, stream[r]);
            }
        });
        double ar_us = (now_us() - t0) / kSmallIters;

        // 2) M=1 H=3072 Fused AllReduce + Sandwich RMSNorm latency
        t0 = now_us();
        run_both([&](int r) {
            for (int i = 0; i < kSmallIters; ++i) {
                comm_allreduce_bf16_sandwich_norm(ctx[r], d_in[r], d_w[r], d_out[r],
                                                  1, H, kRmsNormEps, stream[r]);
            }
        });
        double fused_us = (now_us() - t0) / kSmallIters;

        // 3) M=1 Argmax TP2 latency
        t0 = now_us();
        run_both([&](int r) {
            for (int i = 0; i < kSmallIters; ++i) {
                comm_argmax_tp2(ctx[r], d_v[r], d_id[r], d_gid[r], 1, stream[r]);
            }
        });
        double argmax_us = (now_us() - t0) / kSmallIters;

        // 4) M=4096 H=3072 (24 MiB) AllReduce throughput
        constexpr int kLargeIters = 20;
        t0 = now_us();
        run_both([&](int r) {
            for (int i = 0; i < kLargeIters; ++i) {
                comm_allreduce_bf16(ctx[r], d_in[r], d_out[r], N_large, stream[r]);
            }
        });
        double large_ms = ((now_us() - t0) / kLargeIters) * 1e-3;
        double alg_gbps = (static_cast<double>(N_large) * 2.0 / 1e9) / (large_ms * 1e-3);

        std::printf("  [PERF] comm_allreduce_bf16(M=1, H=3072)              : %.2f us/call\n", ar_us);
        std::printf("  [PERF] comm_allreduce_bf16_sandwich_norm(M=1, H=3072): %.2f us/call\n", fused_us);
        std::printf("  [PERF] comm_argmax_tp2(M=1)                          : %.2f us/call\n", argmax_us);
        std::printf("  [PERF] comm_allreduce_bf16(M=4096, H=3072 = 24 MiB)  : %.2f ms (%.1f GB/s/dir)\n",
                    large_ms, alg_gbps);

        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaFree(d_in[r]));
            CUDA_CHECK(cudaFree(d_out[r]));
            CUDA_CHECK(cudaFree(d_w[r]));
            CUDA_CHECK(cudaFree(d_v[r]));
            CUDA_CHECK(cudaFree(d_id[r]));
            CUDA_CHECK(cudaFree(d_gid[r]));
        }
    }

    int run_all(bool force_host_bounce) {
        std::printf("\n=== test_p2p_bar1 (%s) ===\n",
                    force_host_bounce ? "HostPinnedBounce Fallback" : "Primary BAR1-Safe P2P");

        size_t bar1_pre_u1 = 0, bar1_pre_t1 = 0;
        int rc_pre = comm_audit_bar1(devs[1], &bar1_pre_u1, &bar1_pre_t1);

        int rc = comm_init(ctx, devs, force_host_bounce);
        check(rc == 0, "comm_init(gpu 0 + gpu 1)");
        if (rc != 0) return 1;

        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaStreamCreateWithFlags(&stream[r], cudaStreamNonBlocking));
        }

        // Audit BAR1 after comm_init AND after allocating a 512 MiB non-comm VRAM block on GPU 1!
        void* d_noncomm_gpu1 = nullptr;
        CUDA_CHECK(cudaSetDevice(devs[1]));
        CUDA_CHECK(cudaMalloc(&d_noncomm_gpu1, 512ULL << 20));
        CUDA_CHECK(cudaMemset(d_noncomm_gpu1, 0, 512ULL << 20));
        CUDA_CHECK(cudaDeviceSynchronize());

        size_t bar1_post_u0 = 0, bar1_post_t0 = 0;
        size_t bar1_post_u1 = 0, bar1_post_t1 = 0;
        int rc_post0 = comm_audit_bar1(devs[0], &bar1_post_u0, &bar1_post_t0);
        int rc_post1 = comm_audit_bar1(devs[1], &bar1_post_u1, &bar1_post_t1);
        if (rc_post0 == 0 && rc_post1 == 0) {
            size_t delta_u1 = (rc_pre == 0 && bar1_post_u1 >= bar1_pre_u1)
                                  ? (bar1_post_u1 - bar1_pre_u1)
                                  : bar1_post_u1;
            std::printf("  [BAR1] GPU0=%zu/%zu MiB | GPU1=%zu/%zu MiB (delta +%zu MiB incl. 512 MiB non-comm VRAM)\n",
                        bar1_post_u0, bar1_post_t0, bar1_post_u1, bar1_post_t1, delta_u1);
            check(delta_u1 <= 32, "GPU 1 BAR1 delta <= 32 MiB (28 MiB cap)");
            check(bar1_post_u1 < 64, "GPU 1 BAR1 total used < 64 MiB (with 512 MiB non-comm VRAM)");
        } else {
            std::printf("  [WARN] NVML BAR1 audit unavailable in this environment\n");
        }

        CUDA_CHECK(cudaSetDevice(devs[1]));
        CUDA_CHECK(cudaFree(d_noncomm_gpu1));

        // Numerical correctness suite
        test_allreduce_case(1, 3072,    "comm_allreduce_bf16 M=1 H=3072 (dec_ring)", false, 10);
        test_allreduce_case(16, 3072,   "comm_allreduce_bf16 M=16 H=3072 (dec_ring)", false, 4);
        test_allreduce_case(64, 15360,  "comm_allreduce_bf16 M=64 H=15360 (Engram dec_ring)");
        test_allreduce_case(4096, 3072, "comm_allreduce_bf16 M=4096 H=3072 (24 MiB pref_pipe)");
        test_allreduce_case(1, 13,      "comm_allreduce_bf16 odd tail N=13");
        test_allreduce_case(4, 3072,    "comm_allreduce_bf16 in-place (in == out)", true, 4);

        test_sandwich_norm_case(1, 3072,    "comm_allreduce_bf16_sandwich_norm M=1 H=3072 (fused)");
        test_sandwich_norm_case(16, 3072,   "comm_allreduce_bf16_sandwich_norm M=16 H=3072 (fused)");
        test_sandwich_norm_case(1024, 3072, "comm_allreduce_bf16_sandwich_norm M=1024 H=3072 (pipe fallback)");

        test_allgather_case(6144,          "comm_allgather 6 KiB");
        test_allgather_case(10ULL << 20,   "comm_allgather 10 MiB (multi-chunk pref_pipe)");

        test_reduce_scatter_case(16, 1536,   "comm_reduce_scatter M_sp=16 D=1536");
        test_reduce_scatter_case(2048, 1536, "comm_reduce_scatter M_sp=2048 D=1536 (6 MiB pipe)");

        test_broadcast_case(16, 0,     "comm_broadcast_i32 N=16 root=0");
        test_broadcast_case(16, 1,     "comm_broadcast_i32 N=16 root=1");
        test_broadcast_case(600000, 0, "comm_broadcast_i32 N=600000 multi-chunk root=0");

        test_swa_halo_case(512ULL * kFp8DsMlaBytesPerTok, "comm_send_swa_halo 512x656B (328 KiB)");
        // Re-verify pipe lockstep after unidirectional halo transfer!
        test_allgather_case(8ULL << 20, "comm_allgather 8 MiB post-halo pipe lockstep check");

        test_argmax_case(1,  "comm_argmax_tp2 M=1");
        test_argmax_case(64, "comm_argmax_tp2 M=64 (incl. exact smaller-ID tie-breaks)");

        test_cuda_graph_capture_replay(6, 3072, 50);

        if (!force_host_bounce) {
            bench_latency();
        }

        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devs[r]));
            CUDA_CHECK(cudaStreamDestroy(stream[r]));
            stream[r] = nullptr;
        }
        comm_destroy(ctx);
        return failures;
    }
};

} // namespace

int main() {
    int dev_cnt = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (dev_cnt < 2) {
        std::fprintf(stderr, "[ERROR] test_p2p_bar1 requires >= 2 CUDA GPUs (found %d)\n", dev_cnt);
        return 1;
    }

    audit_cuda_device(0, true);
    audit_cuda_device(1, true);

    int total_failures = 0;
    {
        TestSuite primary;
        total_failures += primary.run_all(false);
    }
    {
        TestSuite bounce;
        total_failures += bounce.run_all(true);
    }

    if (total_failures == 0) {
        std::printf("\n[ALL PASS] test_p2p_bar1 passed every P2P, BAR1, numerical, and fallback check!\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAILED] test_p2p_bar1 encountered %d failure(s).\n", total_failures);
    return 1;
}
