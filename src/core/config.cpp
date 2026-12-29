// ============================================================================
// Hy4.1-flash Canonical Runtime & Checkpoint Config Validator
//   Parses model_dir/config.json and model_dir/hf_quant_config.json with zero
//   external dependencies and validates all frozen constants in config.h.
// ============================================================================

#include "hy41/config.h"
#include "hy41/engram.h"
#include "json_min.h"
#include "sys_utils.h"

#include <cmath>
#include <cstdio>
#include <string>

namespace hy41 {

namespace {

bool check_int_field(const json::Value& obj, const char* key, int64_t expected,
                     const char* file_label) {
    const json::Value* v = obj.get(key);
    if (!v || !v->is_number()) {
        log_error("[%s] missing or non-numeric field '%s' (expected %lld)",
                  file_label, key, static_cast<long long>(expected));
        return false;
    }
    int64_t actual = v->as_int();
    if (actual != expected) {
        log_error("[%s] mismatch on '%s': got %lld, expected %lld",
                  file_label, key, static_cast<long long>(actual),
                  static_cast<long long>(expected));
        return false;
    }
    return true;
}

bool check_bool_field(const json::Value& obj, const char* key, bool expected,
                      const char* file_label) {
    const json::Value* v = obj.get(key);
    if (!v || !v->is_bool()) {
        log_error("[%s] missing or non-boolean field '%s' (expected %s)",
                  file_label, key, expected ? "true" : "false");
        return false;
    }
    if (v->as_bool() != expected) {
        log_error("[%s] mismatch on '%s': got %s, expected %s",
                  file_label, key, v->as_bool() ? "true" : "false",
                  expected ? "true" : "false");
        return false;
    }
    return true;
}

bool check_float_field(const json::Value& obj, const char* key, double expected,
                       double rel_tol, const char* file_label) {
    const json::Value* v = obj.get(key);
    if (!v || !v->is_number()) {
        log_error("[%s] missing or non-numeric field '%s' (expected %.9g)",
                  file_label, key, expected);
        return false;
    }
    double actual = v->as_double();
    double diff = std::fabs(actual - expected);
    double limit = std::fabs(expected) * rel_tol + 1e-12;
    if (diff > limit) {
        log_error("[%s] mismatch on '%s': got %.9g, expected %.9g",
                  file_label, key, actual, expected);
        return false;
    }
    return true;
}

bool check_string_field(const json::Value& obj, const char* key, const char* expected,
                        const char* file_label) {
    const json::Value* v = obj.get(key);
    if (!v || !v->is_string()) {
        log_error("[%s] missing or non-string field '%s' (expected '%s')",
                  file_label, key, expected);
        return false;
    }
    if (v->s_val != expected) {
        log_error("[%s] mismatch on '%s': got '%s', expected '%s'",
                  file_label, key, v->s_val.c_str(), expected);
        return false;
    }
    return true;
}

} // namespace

int validate_model_config(const RuntimeConfig& cfg) {
    // 1. Validate runtime options
    if (cfg.model_dir.empty()) {
        log_error("[config] RuntimeConfig::model_dir is empty");
        return -1;
    }
    if (cfg.tp_size != 1 && cfg.tp_size != kWorldSizeTP2) {
        log_error("[config] unsupported tp_size=%d (supported: 1 or 2)", cfg.tp_size);
        return -1;
    }
    if (cfg.tp_size == 2 && cfg.gpu_ids[0] == cfg.gpu_ids[1]) {
        log_error("[config] tp_size=2 requires distinct gpu_ids (got %d and %d)",
                  cfg.gpu_ids[0], cfg.gpu_ids[1]);
        return -1;
    }
    if (cfg.max_model_len <= 0 || cfg.max_model_len > kMaxPositionEmbeddings) {
        log_error("[config] max_model_len=%d out of range [1, %d]",
                  cfg.max_model_len, kMaxPositionEmbeddings);
        return -1;
    }
    if (cfg.max_concurrency <= 0 || cfg.max_batch_tokens <= 0) {
        log_error("[config] invalid max_concurrency=%d or max_batch_tokens=%d",
                  cfg.max_concurrency, cfg.max_batch_tokens);
        return -1;
    }
    if (cfg.kv_sparse_pages <= 0 || cfg.kv_idx_pages <= 0) {
        log_error("[config] invalid kv_sparse_pages=%d or kv_idx_pages=%d",
                  cfg.kv_sparse_pages, cfg.kv_idx_pages);
        return -1;
    }
    if (cfg.dfly_num_spec_tokens < 1 || cfg.dfly_num_spec_tokens > kDflyLogitCorrSlots) {
        log_error("[config] dfly_num_spec_tokens=%d out of range [1, %d]",
                  cfg.dfly_num_spec_tokens, kDflyLogitCorrSlots);
        return -1;
    }

    // 2. Parse model_dir/config.json
    const std::string cfg_path = cfg.model_dir + "/config.json";
    json::Value root;
    std::string err;
    if (!json::parse_file_dom(cfg_path, root, &err)) {
        log_error("[config] failed to parse %s: %s", cfg_path.c_str(), err.c_str());
        return -2;
    }
    if (!root.is_object()) {
        log_error("[config] %s root is not a JSON object", cfg_path.c_str());
        return -2;
    }

    // Support wrapped multimodal config (`text_config`) or flat text config
    const json::Value* tc_ptr = root.get("text_config");
    const json::Value& tc = (tc_ptr && tc_ptr->is_object()) ? *tc_ptr : root;

    bool ok = true;
    ok &= check_string_field(tc, "model_type", "hy_v4_flash", "config.json");
    ok &= check_int_field(tc, "vocab_size", kVocabSize, "config.json");
    ok &= check_int_field(tc, "hidden_size", kHiddenSize, "config.json");
    ok &= check_int_field(tc, "num_hidden_layers", kNumLayers, "config.json");
    ok &= check_int_field(tc, "max_position_embeddings", kMaxPositionEmbeddings, "config.json");
    ok &= check_float_field(tc, "rms_norm_eps", kRmsNormEps, 1e-4, "config.json");

    // 4-Stream iHC, Sandwich Norm, Gated MLA, Learnable Sink
    ok &= check_bool_field(tc, "enable_ihc", true, "config.json");
    ok &= check_int_field(tc, "hc_mult", kHcMult, "config.json");
    ok &= check_float_field(tc, "hc_magnitude", kHcMagnitude, 1e-5, "config.json");
    ok &= check_float_field(tc, "hc_eps", kHcEps, 1e-4, "config.json");
    ok &= check_bool_field(tc, "sandwich_norm", true, "config.json");
    ok &= check_bool_field(tc, "gated_mla", true, "config.json");
    ok &= check_string_field(tc, "gating_type", "elementwise", "config.json");
    ok &= check_bool_field(tc, "learnable_sink", true, "config.json");

    // MLA / SWA / IndexPool geometry
    ok &= check_int_field(tc, "q_lora_rank", kQLoraRank, "config.json");
    ok &= check_int_field(tc, "kv_lora_rank", kKvLoraRank, "config.json");
    ok &= check_int_field(tc, "qk_nope_head_dim", kQkNopeDim, "config.json");
    ok &= check_int_field(tc, "qk_rope_head_dim", kQkRopeDim, "config.json");
    ok &= check_int_field(tc, "qk_head_dim", kQkHeadDim, "config.json");
    ok &= check_int_field(tc, "v_head_dim", kVHeadDim, "config.json");
    ok &= check_int_field(tc, "num_attention_heads", kSparseNumHeads, "config.json");
    ok &= check_int_field(tc, "swa_num_attention_heads", kSwaNumHeads, "config.json");
    ok &= check_int_field(tc, "sliding_window", kSwaWindow, "config.json");
    ok &= check_bool_field(tc, "use_compressed_indexer", true, "config.json");
    ok &= check_int_field(tc, "compressed_indexer_compress_ratio", kIdxCompressRatio, "config.json");
    ok &= check_int_field(tc, "compressed_indexer_num_attention_heads", kIdxNumHeads, "config.json");
    ok &= check_int_field(tc, "compressed_indexer_head_dim", kIdxHeadDim, "config.json");
    ok &= check_int_field(tc, "index_topk", kIdxTopkTokens, "config.json");

    // Dense L0 + LatentMoE
    ok &= check_int_field(tc, "first_k_dense_replace", 1, "config.json");
    ok &= check_int_field(tc, "intermediate_size", kDenseL0Intermediate, "config.json");
    ok &= check_int_field(tc, "n_routed_experts", kMoeNumExperts, "config.json");
    ok &= check_int_field(tc, "num_experts_per_tok", kMoeTopK, "config.json");
    ok &= check_int_field(tc, "routed_expert_hidden_size", kMoeLatentSize, "config.json");
    ok &= check_int_field(tc, "moe_intermediate_size", kMoeIntermediate, "config.json");
    ok &= check_int_field(tc, "n_shared_experts", 1, "config.json");
    ok &= check_float_field(tc, "routed_scaling_factor", kMoeRoutedScale, 1e-4, "config.json");
    ok &= check_float_field(tc, "swiglu_limit", kMoeSwigluLimit, 1e-4, "config.json");
    ok &= check_bool_field(tc, "moe_router_use_sigmoid", true, "config.json");
    ok &= check_bool_field(tc, "moe_router_enable_expert_bias", true, "config.json");
    ok &= check_bool_field(tc, "norm_topk_prob", true, "config.json");

    // Dual RoPE parameters
    if (const json::Value* rp = tc.get("rope_parameters")) {
        if (const json::Value* swa_rp = rp->get("sliding_attention")) {
            ok &= check_float_field(*swa_rp, "rope_theta", kRopeThetaSwa, 1e-6, "config.json");
        } else {
            log_error("[config.json] missing rope_parameters.sliding_attention");
            ok = false;
        }
        if (const json::Value* sp_rp = rp->get("deepseek_sparse_attention")) {
            ok &= check_float_field(*sp_rp, "rope_theta", kRopeThetaSparse, 1e-6, "config.json");
        } else {
            log_error("[config.json] missing rope_parameters.deepseek_sparse_attention");
            ok = false;
        }
    } else {
        log_error("[config.json] missing rope_parameters");
        ok = false;
    }

    // 42-layer swa_pattern parity (0 = Sparse MLA, 1 = SWA)
    if (const json::Value* pat = tc.get("swa_pattern")) {
        if (!pat->is_array() || static_cast<int>(pat->arr.size()) != kNumLayers) {
            log_error("[config.json] swa_pattern must be array of length %d", kNumLayers);
            ok = false;
        } else {
            for (int l = 0; l < kNumLayers; ++l) {
                bool is_swa = (pat->arr[l].as_int() != 0);
                if (is_swa == kIsSparseLayer[l]) {
                    log_error("[config.json] swa_pattern[%d]=%d disagrees with kIsSparseLayer[%d]=%d",
                              l, static_cast<int>(pat->arr[l].as_int()),
                              l, static_cast<int>(kIsSparseLayer[l]));
                    ok = false;
                    break;
                }
            }
        }
    } else {
        log_error("[config.json] missing swa_pattern");
        ok = false;
    }

    // Engram 1-based layer IDs [2, 12, 22, 32] and all 64 per-head primes
    if (const json::Value* eids = tc.get("engram_layer_ids")) {
        if (!eids->is_array() || static_cast<int>(eids->arr.size()) != kNumEngramLayers) {
            log_error("[config.json] engram_layer_ids must have length %d", kNumEngramLayers);
            ok = false;
        } else {
            for (int s = 0; s < kNumEngramLayers; ++s) {
                int64_t expected_1based = static_cast<int64_t>(kEngramLayerIds[s]) + 1;
                if (eids->arr[s].as_int() != expected_1based) {
                    log_error("[config.json] engram_layer_ids[%d]=%lld, expected %lld",
                              s, static_cast<long long>(eids->arr[s].as_int()),
                              static_cast<long long>(expected_1based));
                    ok = false;
                }
            }
        }
    } else {
        log_error("[config.json] missing engram_layer_ids");
        ok = false;
    }

    if (const json::Value* evs = tc.get("engram_layer_head_vocab_sizes")) {
        if (!evs->is_object()) {
            log_error("[config.json] engram_layer_head_vocab_sizes is not an object");
            ok = false;
        } else {
            for (int s = 0; s < kNumEngramLayers; ++s) {
                std::string key = std::to_string(kEngramLayerIds[s] + 1);
                const json::Value* orders = evs->get(key);
                if (!orders || !orders->is_array() || orders->arr.size() != 2) {
                    log_error("[config.json] engram_layer_head_vocab_sizes['%s'] invalid", key.c_str());
                    ok = false;
                    continue;
                }
                for (int ord = 0; ord < 2; ++ord) {
                    const json::Value& heads = orders->arr[ord];
                    if (!heads.is_array() || static_cast<int>(heads.arr.size()) != kEngramHeadsPerOrder) {
                        log_error("[config.json] engram primes[%s][%d] wrong length", key.c_str(), ord);
                        ok = false;
                        continue;
                    }
                    for (int h = 0; h < kEngramHeadsPerOrder; ++h) {
                        int col = ord * kEngramHeadsPerOrder + h;
                        int64_t got = heads.arr[h].as_int();
                        int64_t exp = kEngramPrimes[s][col];
                        if (got != exp) {
                            log_error("[config.json] engram prime[%s][col=%d]: got %lld, expected %lld",
                                      key.c_str(), col, static_cast<long long>(got),
                                      static_cast<long long>(exp));
                            ok = false;
                        }
                    }
                }
            }
        }
    }

    // 3. Validate model_dir/hf_quant_config.json (NVFP4 group_size=16)
    const std::string qcfg_path = cfg.model_dir + "/hf_quant_config.json";
    json::Value qroot;
    std::string qerr;
    if (!json::parse_file_dom(qcfg_path, qroot, &qerr)) {
        log_error("[config] failed to parse %s: %s", qcfg_path.c_str(), qerr.c_str());
        return -3;
    }
    const json::Value* qobj = qroot.get("quantization");
    if (!qobj || !qobj->is_object()) {
        log_error("[hf_quant_config.json] missing 'quantization' object");
        return -3;
    }
    ok &= check_string_field(*qobj, "quant_algo", "NVFP4", "hf_quant_config.json");
    ok &= check_int_field(*qobj, "group_size", kNvfp4GroupSize, "hf_quant_config.json");

    if (!ok) {
        log_error("[config] validation FAILED for model_dir='%s'", cfg.model_dir.c_str());
        return -4;
    }

    if (cfg.verbose) {
        log_info("[config] validated '%s': Hy4.1-flash 42L (12 Sparse / 30 SWA / 4 Engram), "
                 "NVFP4 g=%d, tp=%d, sp2=%d, vllm_l0_max_ws2=%d, lm_head_fp32=%d",
                 cfg.model_dir.c_str(), kNvfp4GroupSize, cfg.tp_size,
                 static_cast<int>(cfg.enable_sp2_prefill),
                 static_cast<int>(cfg.vllm_l0_max_ws2),
                 static_cast<int>(cfg.lm_head_fp32_weights));
    }
    return 0;
}

} // namespace hy41
