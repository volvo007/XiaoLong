// ============================================================================
// Phase 2/3 Parity & Speed Gate: DFly2.1 5-Layer Lossless Speculative Decoding
//   Verifies that `Hy41Engine::generate_speculative_dfly` produces 100%
//   BIT-EXACT identical 64-token greedy sequences vs non-DFly `M=1` greedy
//   decode across arithmetic / prose / code / Chinese prompts, and reports
//   exact acceptance rate, mean tok/step, tok/s, and speedup!
// ============================================================================

#include "hy41/config.h"
#include "hy41/engine.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct PromptSuiteItem {
    std::string          id;
    std::vector<int32_t> prompt_ids;
};

bool extract_int_array(const std::string& text, size_t lo, size_t hi,
                       const std::string& key, std::vector<int32_t>& out) {
    size_t kpos = text.find("\"" + key + "\"", lo);
    if (kpos == std::string::npos || kpos >= hi) return false;
    size_t b1 = text.find('[', kpos);
    size_t b2 = (b1 == std::string::npos) ? std::string::npos : text.find(']', b1 + 1);
    if (b2 == std::string::npos || b2 >= hi) return false;
    std::string sub = text.substr(b1 + 1, b2 - b1 - 1);
    for (char& ch : sub) if (ch == ',' || ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
    out.clear();
    std::istringstream iss(sub);
    int64_t v = 0;
    while (iss >> v) out.push_back(static_cast<int32_t>(v));
    return !out.empty();
}

std::vector<PromptSuiteItem> load_prompts(const std::string& greedy_json) {
    std::vector<PromptSuiteItem> items;
    std::ifstream f(greedy_json);
    if (f) {
        std::ostringstream oss;
        oss << f.rdbuf();
        std::string text = oss.str();
        size_t rc_pos = text.find("\"raw_completions\"");
        size_t end_pos = (rc_pos == std::string::npos) ? std::string::npos : text.find("\"chat_no_think\"", rc_pos);
        if (rc_pos != std::string::npos) {
            if (end_pos == std::string::npos) end_pos = text.size();
            size_t cur = rc_pos;
            while (cur < end_pos) {
                size_t id_pos = text.find("\"id\"", cur);
                if (id_pos == std::string::npos || id_pos >= end_pos) break;
                size_t colon = text.find(':', id_pos + 4);
                size_t q1 = (colon == std::string::npos) ? std::string::npos : text.find('"', colon + 1);
                size_t q2 = (q1 == std::string::npos) ? std::string::npos : text.find('"', q1 + 1);
                if (q2 == std::string::npos || q2 >= end_pos) break;
                size_t next_id = text.find("\"id\"", q2 + 1);
                size_t block_end = (next_id == std::string::npos || next_id > end_pos) ? end_pos : next_id;
                PromptSuiteItem it;
                it.id = text.substr(q1 + 1, q2 - q1 - 1);
                if (extract_int_array(text, q2, block_end, "prompt_token_ids", it.prompt_ids)) {
                    items.push_back(std::move(it));
                }
                cur = block_end;
            }
        }
    }
    if (items.empty()) {
        // Built-in fallback prompts if golden_greedy.json is not present
        items.push_back({"oracle_16", {802, 8778, 299, 12749, 341, 15641, 11, 303,
                                       220, 8759, 843, 220, 3953, 803, 220, 6073}});
        items.push_back({"arithmetic", {8759, 9, 3953, 10, 6073, 28}});
    }
    return items;
}

} // namespace

int main(int argc, char** argv) {
    hy41::RuntimeConfig cfg;
    cfg.max_batch_tokens = 1024;
    cfg.kv_sparse_pages = 256;
    cfg.kv_idx_pages = 64;
    cfg.enable_dfly = true;
    cfg.enable_dfly_spec = true;
    cfg.dfly_num_spec_tokens = 5;
    cfg.enable_ptx_moe = true;
    cfg.enable_cuda_graph = false;
    cfg.enable_cuda_graphs = false;

    const char* env_oracle = std::getenv("HY41_ORACLE_DIR");
    std::string oracle_dir = (env_oracle && env_oracle[0] != '\0')
                                 ? std::string(env_oracle)
                                 : std::string("./oracle");
    std::string greedy_json = oracle_dir + "/golden_greedy.json";
    bool greedy_explicit = false;
    int steps = 64;
    int max_prompts = 4;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--model-dir") {
            cfg.model_dir = need_val("--model-dir");
        } else if (arg == "--oracle-dir") {
            oracle_dir = need_val("--oracle-dir");
            if (!greedy_explicit) greedy_json = oracle_dir + "/golden_greedy.json";
        } else if (arg == "--greedy-json") {
            greedy_json = need_val("--greedy-json");
            greedy_explicit = true;
        } else if (arg == "--steps") {
            steps = std::atoi(need_val("--steps"));
        } else if (arg == "--dfly-n") {
            cfg.dfly_num_spec_tokens = std::atoi(need_val("--dfly-n"));
        } else if (arg == "--max-prompts") {
            max_prompts = std::atoi(need_val("--max-prompts"));
        } else if (arg == "--cuda-graph") {
            cfg.enable_cuda_graph = true;
            cfg.enable_cuda_graphs = true;
        } else if (arg == "--no-ptx-moe") {
            cfg.enable_ptx_moe = false;
        } else if (arg == "--verbose") {
            cfg.verbose = true;
        }
    }

    if (!greedy_explicit && !std::ifstream(greedy_json).good() &&
        std::ifstream("oracle_meta/golden_greedy.json").good()) {
        greedy_json = "oracle_meta/golden_greedy.json";
    }
    auto prompts = load_prompts(greedy_json);
    const int n_prompts = std::min(static_cast<int>(prompts.size()), max_prompts);

    std::printf("=== [test_dfly_parity] DFly2.1 Lossless TVD=0 Speculative Decode Gate ===\n");
    std::printf("  model_dir=%s | N=%d | steps=%d | ptx_moe=%d | cuda_graph=%d | prompts=%d\n",
                cfg.model_dir.c_str(), cfg.dfly_num_spec_tokens, steps,
                cfg.enable_ptx_moe ? 1 : 0, cfg.use_cuda_graph() ? 1 : 0, n_prompts);

    auto t0 = std::chrono::steady_clock::now();
    hy41::Hy41Engine* engine = nullptr;
    int rc = hy41::Hy41Engine::create(cfg, &engine);
    if (rc != 0 || !engine) {
        std::fprintf(stderr, "FAIL: Hy41Engine::create failed (%d)\n", rc);
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    std::printf("  Engine ready (w/ DFly2.1) in %.2f s.\n\n",
                std::chrono::duration<double>(t1 - t0).count());

    bool all_exact = true;
    double sum_base_tok_s = 0.0;
    double sum_dfly_tok_s = 0.0;
    double sum_mean_acc = 0.0;

    for (int pi = 0; pi < n_prompts; ++pi) {
        const auto& item = prompts[static_cast<size_t>(pi)];
        const int plen = static_cast<int>(item.prompt_ids.size());
        // Share identical ratio-4-aligned prefix [0 .. snap_len - 1] ONCE and run the
        // remaining 1..4 tail tokens via deterministic 0-ULP M<=8 path so M>8 PTX-MoE
        // atomicAdd never creates a 1-ULP prompt-KV mismatch between M=1 and DFly!
        const int snap_len = (plen > 1 && (plen + steps + 16) < hy41::kSwaCircularCap)
                                 ? (((plen - 1) / hy41::kIdxCompressRatio) * hy41::kIdxCompressRatio)
                                 : 0;

        auto prefill_deterministic = [&](int32_t* out_first) -> int {
            engine->reset_slot(0);
            int32_t tok = -1;
            for (int off = 0; off < plen; off += 8) {
                const int chunk = std::min(8, plen - off);
                int r = engine->forward_prefill(0, item.prompt_ids.data() + off, chunk, &tok);
                if (r != 0) return r;
            }
            *out_first = tok;
            return 0;
        };

        // 1. Baseline non-DFly M=1 greedy decode
        int32_t first_tok_base = -1;
        if (snap_len > 0) {
            engine->reset_slot(0);
            int32_t dummy_tok = -1;
            rc = engine->forward_prefill(0, item.prompt_ids.data(), snap_len, &dummy_tok);
            if (rc != 0) { delete engine; return 1; }
            rc = engine->forward_prefill(0, item.prompt_ids.data() + snap_len,
                                         plen - snap_len, &first_tok_base);
            if (rc != 0) { delete engine; return 1; }
        } else {
            rc = prefill_deterministic(&first_tok_base);
            if (rc != 0) { delete engine; return 1; }
        }

        std::vector<int32_t> base_out;
        base_out.reserve(static_cast<size_t>(steps));
        base_out.push_back(first_tok_base);
        int32_t cur = first_tok_base;

        auto tb0 = std::chrono::steady_clock::now();
        for (int s = 1; s < steps; ++s) {
            rc = engine->forward_decode_step(0, cur, &cur);
            if (rc != 0) { delete engine; return 1; }
            base_out.push_back(cur);
        }
        auto tb1 = std::chrono::steady_clock::now();
        const double base_s = std::chrono::duration<double>(tb1 - tb0).count();
        const double base_tok_s = static_cast<double>(steps - 1) / std::max(base_s, 1e-9);

        // 2. DFly2.1 parallel speculative greedy decode (starting from bit-identical prompt KV!)
        int32_t first_tok_dfly = -1;
        if (snap_len > 0) {
            engine->truncate_slot_len(0, snap_len);
            rc = engine->forward_prefill(0, item.prompt_ids.data() + snap_len,
                                         plen - snap_len, &first_tok_dfly);
            if (rc != 0) { delete engine; return 1; }
        } else {
            rc = prefill_deterministic(&first_tok_dfly);
            if (rc != 0) { delete engine; return 1; }
        }

        std::vector<int32_t> dfly_out;
        int rounds = 0;
        double mean_acc = 0.0;
        auto td0 = std::chrono::steady_clock::now();
        rc = engine->generate_speculative_dfly(0, first_tok_dfly, steps, /*eos=*/-1,
                                               &dfly_out, &rounds, &mean_acc);
        auto td1 = std::chrono::steady_clock::now();
        if (rc != 0) { delete engine; return 1; }
        const double dfly_s = std::chrono::duration<double>(td1 - td0).count();
        const double dfly_tok_s = static_cast<double>(std::max(0, static_cast<int>(dfly_out.size()) - 1))
                                / std::max(dfly_s, 1e-9);

        // 3. Verify 100% BIT-EXACT token-for-token parity
        int exact_matches = 0;
        int first_mismatch = -1;
        const int cmp_len = std::min(static_cast<int>(base_out.size()), static_cast<int>(dfly_out.size()));
        for (int s = 0; s < cmp_len; ++s) {
            if (base_out[static_cast<size_t>(s)] == dfly_out[static_cast<size_t>(s)]) {
                ++exact_matches;
            } else if (first_mismatch < 0) {
                first_mismatch = s;
            }
        }
        const bool ok = (static_cast<int>(base_out.size()) == steps) &&
                        (static_cast<int>(dfly_out.size()) == steps) &&
                        (exact_matches == steps);
        if (!ok) all_exact = false;

        const double accept_rate = std::max(0.0, (mean_acc - 1.0) / static_cast<double>(cfg.dfly_num_spec_tokens));
        const double speedup = dfly_tok_s / std::max(base_tok_s, 1e-9);
        sum_base_tok_s += base_tok_s;
        sum_dfly_tok_s += dfly_tok_s;
        sum_mean_acc += mean_acc;

        std::printf("  %-15s | exact=%2d/%2d | rounds=%2d | tok/step=%.2f (acc=%.1f%%) | "
                    "M=1: %6.1f tok/s -> DFly: %6.1f tok/s (%.2fx)%s\n",
                    item.id.c_str(), exact_matches, steps, rounds, mean_acc, accept_rate * 100.0,
                    base_tok_s, dfly_tok_s, speedup, ok ? "  PASS" : "  FAIL");
        if (!ok && first_mismatch >= 0) {
            std::printf("    FIRST MISMATCH at step %d: base=%d vs dfly=%d\n",
                        first_mismatch,
                        base_out[static_cast<size_t>(first_mismatch)],
                        dfly_out[static_cast<size_t>(first_mismatch)]);
        }
    }

    delete engine;

    const double avg_base = sum_base_tok_s / std::max(1, n_prompts);
    const double avg_dfly = sum_dfly_tok_s / std::max(1, n_prompts);
    const double avg_acc  = sum_mean_acc / std::max(1, n_prompts);
    std::printf("\n=== [test_dfly_parity] AVG: tok/step=%.2f | M=1=%.1f tok/s -> DFly=%.1f tok/s (%.2fx) -> %s ===\n",
                avg_acc, avg_base, avg_dfly, avg_dfly / std::max(avg_base, 1e-9),
                all_exact ? "PASS" : "FAIL");
    return all_exact ? 0 : 1;
}
