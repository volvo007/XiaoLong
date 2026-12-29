// ============================================================================
// Hy4.1-flash SM120 Clean-Room CLI, Benchmark & OpenAI HTTP/SSE Server Binary
//   Supports Phase 1 + Phase 2 + Phase 3 toggles:
//     --ptx-moe, --sp2, --cuda-graph, --dfly, --dfly-n <1..7>,
//     --prefix-cache, --prompt "<text>", --serve, --host, --port, --api-key,
//     --prefill-len <N> (65536, 262144, 491520!), --decode-steps <N>
// ============================================================================

#include "hy41/config.h"
#include "hy41/engine.h"
#include "hy41/server.h"
#include "hy41/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

hy41::Hy41HttpServer* g_active_server = nullptr;

void handle_shutdown_signal(int) {
    if (g_active_server != nullptr) {
        g_active_server->stop();
    }
}

void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --model-dir <path>            Checkpoint directory\n"
        "  --prompt <text>               UTF-8 text prompt (encoded via Hy41Tokenizer)\n"
        "  --prompt-ids <id0,id1,...>    Comma-separated input token IDs\n"
        "  --prompt-file <path>          File containing whitespace/comma-separated token IDs\n"
        "  --max-tokens <N>              Max tokens to generate (default: 64)\n"
        "  --decode-steps <N>            Alias for --max-tokens\n"
        "  --prefill-len <L>             Synthetic prefill length (65536, 262144, 491520, ...)\n"
        "  --bench-prefill-len <L>       Alias for --prefill-len\n"
        "  --ptx-moe                     Enable Phase 2 persistent PTX mxf4nvf4 CSR grouped MoE\n"
        "  --sp2                         Enable Phase 2 Replicated-Dense SP2 prefill\n"
        "  --cuda-graph                  Enable Phase 2 full 42-layer CUDA Graph decode/verify\n"
        "  --dfly                        Enable Phase 2 5-layer DFly2.1 speculative decoding\n"
        "  --dfly-n <1..7>               DFly2.1 speculative tokens per round (default: 5)\n"
        "  --prefix-cache                Enable Phase 3 Block-64 Radix Prefix Cache\n"
        "  --serve                       Start Zero-Python OpenAI HTTP/SSE server\n"
        "  --host <addr>                 Server bind address (default: 127.0.0.1)\n"
        "  --port <port>                 Server bind port (default: 18263)\n"
        "  --served-model-name <name>    Advertised OpenAI model ID (default: hy4.1-flash)\n"
        "  --api-key <key>               Optional Bearer API key for /v1/* endpoints\n"
        "  --no-repetition-guard         Disable A->B cross-step repetition guard in server\n"
        "  --vllm-l0-max-ws2 <0|1>       Match vLLM L0 gate/up max(ws2) quirk (default: 1)\n"
        "  --no-vllm-l0-max-ws2          Use separate exact L0 gate/up ws2\n"
        "  --lm-head-fp32-weights <0|1>  Keep FP32 lm_head weights (default: 0)\n"
        "  --no-engram                   Skip loading 60.24 GiB FP8 Engram tables\n"
        "  --max-batch-tokens <N>        Prefill chunk size (default: 8192)\n"
        "  --kv-sparse-pages <N>         Sparse KV pages (default: 8192 = 512K)\n"
        "  --kv-idx-pages <N>            IndexPool pages (default: 2048 = 512K)\n"
        "  --gpus <g0,g1>                GPU ordinals (default: 0,1)\n"
        "  --topk <K>                    Print top-K logits at step 0 (default: 0)\n"
        "  --bench                       Benchmark cold prefill & decode tok/s\n"
        "  --ignore-eos                  Do not stop early on EOS token (120025)\n"
        "  --verbose                     Verbose boot & BAR1 diagnostics\n"
        "  -h, --help                    Show this help\n",
        argv0);
}

std::vector<int32_t> parse_id_list(const std::string& text) {
    std::vector<int32_t> out;
    std::string cleaned = text;
    for (char& ch : cleaned) {
        if (ch == ',' || ch == '[' || ch == ']' || ch == '\t' || ch == '\r' || ch == '\n') {
            ch = ' ';
        }
    }
    std::istringstream iss(cleaned);
    int64_t val = 0;
    while (iss >> val) out.push_back(static_cast<int32_t>(val));
    return out;
}

bool read_prompt_file(const std::string& path, std::vector<int32_t>& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::ostringstream oss;
    oss << f.rdbuf();
    out = parse_id_list(oss.str());
    return !out.empty();
}

} // namespace

int main(int argc, char** argv) {
    hy41::RuntimeConfig cfg;
    hy41::ServerConfig srv_cfg;
    std::vector<int32_t> prompt_ids;
    std::string prompt_text;
    bool has_prompt_text = false;
    bool serve_mode = false;
    bool enable_prefix_cache = false;
    int max_tokens = 64;
    int topk = 0;
    bool bench = false;
    int bench_prefill_len = 0;
    bool ignore_eos = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--model-dir") {
            cfg.model_dir = need_val("--model-dir");
        } else if (arg == "--prompt") {
            prompt_text = need_val("--prompt");
            has_prompt_text = true;
        } else if (arg == "--prompt-ids") {
            prompt_ids = parse_id_list(need_val("--prompt-ids"));
        } else if (arg == "--prompt-file") {
            std::string p = need_val("--prompt-file");
            if (!read_prompt_file(p, prompt_ids)) {
                std::fprintf(stderr, "Failed to read prompt IDs from %s\n", p.c_str());
                return 1;
            }
        } else if (arg == "--max-tokens" || arg == "--decode-steps") {
            max_tokens = std::atoi(need_val(arg.c_str()));
        } else if (arg == "--prefill-len" || arg == "--bench-prefill-len") {
            bench_prefill_len = std::atoi(need_val(arg.c_str()));
            bench = true;
        } else if (arg == "--ptx-moe") {
            cfg.enable_ptx_moe = true;
        } else if (arg == "--sp2") {
            cfg.enable_sp2_prefill = true;
        } else if (arg == "--cuda-graph") {
            cfg.enable_cuda_graph = true;
            cfg.enable_cuda_graphs = true;
        } else if (arg == "--dfly") {
            cfg.enable_dfly = true;
            cfg.enable_dfly_spec = true;
        } else if (arg == "--dfly-n") {
            cfg.dfly_num_spec_tokens = std::atoi(need_val("--dfly-n"));
            cfg.enable_dfly = true;
            cfg.enable_dfly_spec = true;
        } else if (arg == "--prefix-cache") {
            enable_prefix_cache = true;
        } else if (arg == "--serve") {
            serve_mode = true;
        } else if (arg == "--host") {
            srv_cfg.host = need_val("--host");
        } else if (arg == "--port") {
            srv_cfg.port = std::atoi(need_val("--port"));
        } else if (arg == "--served-model-name") {
            srv_cfg.served_model_name = need_val("--served-model-name");
        } else if (arg == "--api-key") {
            srv_cfg.api_key = need_val("--api-key");
        } else if (arg == "--no-repetition-guard") {
            srv_cfg.enable_repetition_guard = false;
        } else if (arg == "--vllm-l0-max-ws2") {
            if (i + 1 < argc && (std::strcmp(argv[i + 1], "0") == 0 || std::strcmp(argv[i + 1], "1") == 0)) {
                cfg.vllm_l0_max_ws2 = (std::atoi(argv[++i]) != 0);
            } else {
                cfg.vllm_l0_max_ws2 = true;
            }
        } else if (arg == "--no-vllm-l0-max-ws2") {
            cfg.vllm_l0_max_ws2 = false;
        } else if (arg == "--lm-head-fp32-weights") {
            cfg.lm_head_fp32_weights = (std::atoi(need_val("--lm-head-fp32-weights")) != 0);
        } else if (arg == "--no-engram") {
            cfg.load_engram_tables = false;
        } else if (arg == "--max-batch-tokens") {
            cfg.max_batch_tokens = std::atoi(need_val("--max-batch-tokens"));
            cfg.max_prefill_chunk = cfg.max_batch_tokens;
        } else if (arg == "--kv-sparse-pages") {
            cfg.kv_sparse_pages = std::atoi(need_val("--kv-sparse-pages"));
        } else if (arg == "--kv-idx-pages") {
            cfg.kv_idx_pages = std::atoi(need_val("--kv-idx-pages"));
        } else if (arg == "--gpus") {
            auto gs = parse_id_list(need_val("--gpus"));
            if (gs.size() != 2) {
                std::fprintf(stderr, "--gpus requires 2 comma-separated GPU IDs (e.g. 0,1)\n");
                return 1;
            }
            cfg.gpu_ids[0] = gs[0];
            cfg.gpu_ids[1] = gs[1];
        } else if (arg == "--topk") {
            topk = std::atoi(need_val("--topk"));
        } else if (arg == "--bench") {
            bench = true;
        } else if (arg == "--ignore-eos") {
            ignore_eos = true;
        } else if (arg == "--verbose" || arg == "-v") {
            cfg.verbose = true;
            srv_cfg.verbose = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    hy41::Hy41Tokenizer tokenizer;
    if (serve_mode || has_prompt_text) {
        std::string tok_err;
        if (tokenizer.load_from_model_dir(cfg.model_dir, &tok_err) != 0) {
            std::fprintf(stderr, "[hy41_sm120] Failed to load tokenizer from %s: %s\n",
                         cfg.model_dir.c_str(), tok_err.c_str());
            return 1;
        }
        if (has_prompt_text) {
            prompt_ids = tokenizer.encode(prompt_text, /*add_special_tokens=*/false, /*parse_special=*/true);
            if (prompt_ids.empty()) {
                std::fprintf(stderr, "[hy41_sm120] --prompt encoded to 0 tokens\n");
                return 1;
            }
        }
    }

    if (!serve_mode && prompt_ids.empty()) {
        if (bench) {
            const int len = (bench_prefill_len > 0) ? bench_prefill_len : 1024;
            prompt_ids.resize(static_cast<size_t>(len));
            uint32_t rng = 0x12345678u;
            for (int i = 0; i < len; ++i) {
                rng = rng * 1664525u + 1013904223u;
                prompt_ids[static_cast<size_t>(i)] = static_cast<int32_t>(256u + ((rng >> 8) % 60000u));
            }
        } else {
            prompt_ids = {
                802, 8778, 299, 12749, 341, 15641, 11, 303,
                220, 8759, 843, 220, 3953, 803, 220, 6073
            };
        }
    }

    if (!serve_mode) {
        const int total_needed = static_cast<int>(prompt_ids.size()) + max_tokens + 128;
        const int min_kv_pages = (total_needed + hy41::kKvPageSize - 1) / hy41::kKvPageSize;
        const int min_idx_pages = (min_kv_pages + hy41::kIdxCompressRatio - 1) / hy41::kIdxCompressRatio + 4;
        if (cfg.kv_sparse_pages < min_kv_pages) cfg.kv_sparse_pages = min_kv_pages;
        if (cfg.kv_idx_pages < min_idx_pages) cfg.kv_idx_pages = min_idx_pages;
    }

    std::printf("[hy41_sm120] Loading %s (TP=2 [%d,%d], ptx_moe=%d, sp2=%d, graph=%d, dfly=%d(N=%d), prefix_cache=%d, engram=%d)\n",
                cfg.model_dir.c_str(), cfg.gpu_ids[0], cfg.gpu_ids[1],
                cfg.enable_ptx_moe ? 1 : 0, cfg.enable_sp2_prefill ? 1 : 0,
                cfg.use_cuda_graph() ? 1 : 0, cfg.use_dfly() ? 1 : 0,
                cfg.dfly_num_spec_tokens, enable_prefix_cache ? 1 : 0,
                cfg.load_engram_tables ? 1 : 0);
    std::fflush(stdout);

    auto t_boot0 = std::chrono::steady_clock::now();
    hy41::Hy41Engine* engine = nullptr;
    int rc = hy41::Hy41Engine::create(cfg, &engine);
    if (rc != 0 || !engine) {
        std::fprintf(stderr, "[hy41_sm120] Hy41Engine::create failed (%d)\n", rc);
        return 1;
    }
    if (enable_prefix_cache) {
        engine->set_prefix_cache_enabled(true);
    }
    auto t_boot1 = std::chrono::steady_clock::now();
    const double boot_s = std::chrono::duration<double>(t_boot1 - t_boot0).count();
    std::printf("[hy41_sm120] Engine ready in %.2f s\n", boot_s);

    if (serve_mode) {
        hy41::Hy41HttpServer server(srv_cfg, &tokenizer, engine);
        if (server.start() != 0) {
            std::fprintf(stderr, "[hy41_sm120] Failed to bind HTTP server on %s:%d\n",
                         srv_cfg.host.c_str(), srv_cfg.port);
            delete engine;
            return 1;
        }
        g_active_server = &server;
        std::signal(SIGINT, handle_shutdown_signal);
        std::signal(SIGTERM, handle_shutdown_signal);

        std::printf("[hy41_sm120] OpenAI HTTP/SSE server listening on http://%s:%d (model=%s, auth=%s, prefix_cache=%s)\n",
                    srv_cfg.host.c_str(), server.bound_port(),
                    srv_cfg.served_model_name.c_str(),
                    srv_cfg.api_key.empty() ? "disabled" : "bearer",
                    enable_prefix_cache ? "on" : "off");
        std::fflush(stdout);

        rc = server.serve_forever();
        g_active_server = nullptr;
        delete engine;
        return rc;
    }

    std::vector<float> topk_vals(static_cast<size_t>(topk > 0 ? topk : 0));
    std::vector<int32_t> topk_ids(static_cast<size_t>(topk > 0 ? topk : 0));

    int32_t next_tok = -1;
    auto t_pref0 = std::chrono::steady_clock::now();
    rc = engine->forward_prefill(0,
                                 prompt_ids.data(),
                                 static_cast<int>(prompt_ids.size()),
                                 &next_tok,
                                 topk > 0 ? topk_vals.data() : nullptr,
                                 topk > 0 ? topk_ids.data() : nullptr,
                                 topk,
                                 nullptr);
    auto t_pref1 = std::chrono::steady_clock::now();
    if (rc != 0) {
        std::fprintf(stderr, "[hy41_sm120] forward_prefill failed (%d)\n", rc);
        delete engine;
        return 1;
    }

    const double prefill_s = std::chrono::duration<double>(t_pref1 - t_pref0).count();
    const double prefill_tok_s = static_cast<double>(prompt_ids.size()) / std::max(prefill_s, 1e-9);

    if (topk > 0) {
        std::printf("[hy41_sm120] Step 0 Top-%d logits:\n", topk);
        for (int k = 0; k < topk; ++k) {
            std::printf("  #%2d: token_id=%6d  logit=%.6f\n", k, topk_ids[k], topk_vals[k]);
        }
    }

    std::vector<int32_t> generated;
    int draft_rounds = 0;
    double mean_accept = 1.0;
    int decode_tokens_produced = 0;
    double decode_s = 0.0;

    if (cfg.use_dfly() && max_tokens > 0) {
        const int32_t eos = (ignore_eos || bench) ? -1 : hy41::kTokEos;
        auto t_dec0 = std::chrono::steady_clock::now();
        rc = engine->generate_speculative_dfly(0, next_tok, max_tokens, eos,
                                               &generated, &draft_rounds, &mean_accept);
        auto t_dec1 = std::chrono::steady_clock::now();
        if (rc != 0) {
            std::fprintf(stderr, "[hy41_sm120] generate_speculative_dfly failed (%d)\n", rc);
            delete engine;
            return 1;
        }
        decode_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
        decode_tokens_produced = std::max(0, static_cast<int>(generated.size()) - 1);
    } else {
        if (max_tokens > 0) generated.push_back(next_tok);
        auto t_dec0 = std::chrono::steady_clock::now();
        for (int step = 1; step < max_tokens; ++step) {
            if (!ignore_eos && !bench && next_tok == hy41::kTokEos) break;
            int32_t cur_in = next_tok;
            rc = engine->forward_decode_step(0, cur_in, &next_tok, nullptr, nullptr, 0);
            if (rc != 0) {
                std::fprintf(stderr, "[hy41_sm120] forward_decode_step failed at step %d (%d)\n", step, rc);
                delete engine;
                return 1;
            }
            generated.push_back(next_tok);
            ++decode_tokens_produced;
        }
        auto t_dec1 = std::chrono::steady_clock::now();
        decode_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
    }

    const double decode_tok_s = (decode_tokens_produced > 0)
        ? (static_cast<double>(decode_tokens_produced) / std::max(decode_s, 1e-9))
        : 0.0;

    std::printf("[hy41_sm120] Prompt tokens: %zu | Generated tokens: %zu\n",
                prompt_ids.size(), generated.size());
    if (has_prompt_text && tokenizer.is_loaded()) {
        std::string decoded = tokenizer.decode(generated, /*skip_special_tokens=*/false);
        std::printf("[hy41_sm120] Output text:\n%s\n", decoded.c_str());
    }
    if (!bench || generated.size() <= 128) {
        std::printf("[hy41_sm120] Output IDs: [");
        for (size_t i = 0; i < generated.size(); ++i) {
            std::printf("%s%d", (i > 0 ? ", " : ""), generated[i]);
        }
        std::printf("]\n");
    }

    if (bench || cfg.verbose) {
        std::printf("[BENCH] boot_s=%.2f | prefill_len=%zu prefill_ms=%.2f prefill_tok_s=%.1f | "
                    "decode_toks=%d decode_ms=%.2f decode_tok_s=%.2f (%.3f ms/tok)",
                    boot_s,
                    prompt_ids.size(), prefill_s * 1e3, prefill_tok_s,
                    decode_tokens_produced, decode_s * 1e3, decode_tok_s,
                    (decode_tokens_produced > 0 ? (decode_s * 1e3 / decode_tokens_produced) : 0.0));
        if (cfg.use_dfly()) {
            std::printf(" | dfly_rounds=%d mean_tok_per_step=%.2f", draft_rounds, mean_accept);
        }
        std::printf("\n");
    }

    delete engine;
    return 0;
}
