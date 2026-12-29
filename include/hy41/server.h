#pragma once
// ============================================================================
// Hy4.1-flash Zero-Python OpenAI-Compatible HTTP/SSE Server Contract
//   - Pure C++17 + POSIX sockets (ZERO CUDA header deps -> CPU unit-testable!)
//   - Endpoints:
//       * GET  /health
//       * GET  /v1/models
//       * GET  /metrics               (Prometheus text or `?format=json` JSON)
//       * POST /v1/completions        (stream: true SSE & stream: false JSON)
//       * POST /v1/chat/completions   (stream: true SSE & stream: false JSON)
//   - Stateful `HyV4StreamParser`:
//       * Splits `<think:opensource>...</think:opensource>` -> `reasoning_content`
//         (and `reasoning` alias) vs visible `content`
//       * Parses `<tool_calls:opensource><tool_call:opensource>...` into OpenAI
//         `tool_calls` (`finish_reason: "tool_calls"`)
//       * Safe across arbitrary chunk/token boundaries (never leaks partial tags!)
//   - Optional `HyV4RepetitionGuard` (`A->B` cross-step repetition / loop guard)
// ============================================================================

#include "prefix_cache.h"
#include "tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace hy41 {

// Forward declaration keeps `server.h` 100% CUDA-free for pure-CPU host testing.
class Hy41Engine;

// ============================================================================
// 1. Server Configuration & Live Metrics Snapshot
// ============================================================================
struct ServerConfig {
    std::string host                        = "127.0.0.1";
    int         port                        = 18263;
    std::string served_model_name           = "hy4.1-flash";
    std::string api_key;                                    // Optional Bearer token (empty = disabled)
    int         max_model_len               = 524288;       // Advertised context window
    size_t      max_request_bytes           = 64ULL << 20;  // 64 MiB (handles 512K prompts cleanly)
    int         default_max_tokens          = 4096;
    std::string default_reasoning_effort    = "high";       // "high" or "no_think"
    bool        enable_repetition_guard     = true;         // Optional A->B cross-step loop guard
    int         repetition_window_chars     = 512;
    int         repetition_min_period_chars = 24;
    int         repetition_max_repeats      = 4;
    bool        verbose                     = false;
};

struct ServerMetricsSnapshot {
    uint64_t         requests_total           = 0;
    uint64_t         requests_in_flight       = 0;
    uint64_t         requests_errors          = 0;
    uint64_t         prefill_tokens_total     = 0;
    uint64_t         decode_tokens_total      = 0;
    uint64_t         dfly_rounds_total        = 0;
    uint64_t         dfly_drafted_tokens      = 0;
    uint64_t         dfly_accepted_tokens     = 0;
    double           dfly_mean_tokens_per_step = 1.0;
    uint64_t         repetition_guard_trips   = 0;
    PrefixCacheStats prefix_cache;
};

// ============================================================================
// 2. Stateful hy_v4 Streaming Output Parser (Reasoning + Tool Calls)
// ============================================================================
struct ParsedToolCall {
    int         index = 0;
    std::string id;             // e.g. "call_hy41_0"
    std::string name;           // Function name
    std::string arguments_json; // Canonical JSON object string "{...}"
};

struct StreamParseDelta {
    std::string                 reasoning_delta; // Emitted to `reasoning_content` & `reasoning`
    std::string                 content_delta;   // Emitted to `content`
    std::vector<ParsedToolCall> new_tool_calls;  // Emitted as each </tool_call:opensource> closes
};

class HyV4StreamParser {
public:
    // Pass `start_in_thinking = true` when generation prompt ended with `<think:opensource>`
    // (`reasoning_effort == "high"`), or `false` for `no_think` / raw `/v1/completions`.
    explicit HyV4StreamParser(bool start_in_thinking = false);
    ~HyV4StreamParser();
    HyV4StreamParser(const HyV4StreamParser&) = delete;
    HyV4StreamParser& operator=(const HyV4StreamParser&) = delete;
    HyV4StreamParser(HyV4StreamParser&&) noexcept;
    HyV4StreamParser& operator=(HyV4StreamParser&&) noexcept;

    void reset(bool start_in_thinking = false);

    // Feeds incremental UTF-8 text piece; buffers ambiguous partial tags so no
    // `<think:opensource>` / `<tool_call:opensource>` markup leaks to callers.
    StreamParseDelta feed(const std::string& piece);

    // Flushes any buffered trailing text at EOS / stop.
    StreamParseDelta finish();

    bool                               in_thinking() const;
    bool                               in_tool_calls() const;
    bool                               has_tool_calls() const;
    const std::vector<ParsedToolCall>& all_tool_calls() const;
    const std::string&                 full_reasoning() const;
    const std::string&                 full_content() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// 3. Optional A->B Cross-Step Repetition / Loop Guard
//    Detects single-phrase loops (A A A A) and alternating 2-step cycles
//    (A->B->A->B->A->B) in streaming text or token sequences.
// ============================================================================
class HyV4RepetitionGuard {
public:
    explicit HyV4RepetitionGuard(int window_chars = 512,
                                 int min_period_chars = 24,
                                 int max_repeats = 4);
    ~HyV4RepetitionGuard();

    void reset();

    // Appends incremental output text or token ID; returns true once a degenerate
    // loop is detected.
    bool observe_text(const std::string& text_delta);
    bool observe_token(int32_t token_id);

    bool               triggered() const;
    const std::string& reason() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// 4. Generation Backend Contract & POSIX OpenAI HTTP/SSE Server
// ============================================================================
struct CompletionRequestParams {
    std::vector<int32_t>     prompt_tokens;
    int                      max_tokens        = 4096;
    float                    temperature       = 0.0f;
    float                    top_p             = 1.0f;
    int                      top_k             = -1;
    uint64_t                 seed              = 0;
    std::vector<std::string> stop_strings;
    std::vector<int32_t>     stop_token_ids;
    bool                     stream            = false;
    bool                     is_chat           = false;
    bool                     start_in_thinking = false;
    bool                     include_usage     = false;
};

struct CompletionResultStats {
    int         prompt_tokens        = 0;
    int         cached_prompt_tokens = 0;
    int         completion_tokens    = 0;
    int         draft_rounds         = 0;
    int         drafted_tokens       = 0;
    int         accepted_tokens      = 0;
    double      prefill_ms           = 0.0;
    double      decode_ms            = 0.0;
    std::string finish_reason        = "stop"; // "stop" | "length" | "tool_calls"
};

// Streaming token emit callback: return false to cancel generation early (e.g. stop string,
// client disconnect, or repetition guard trigger).
using ServerTokenEmitFn = std::function<bool(int32_t token_id)>;

// Pluggable generation backend (default bridges to `Hy41Engine*`; unit tests can inject a
// pure-CPU mock backend for zero-GPU HTTP/SSE verification!).
using ServerBackendFn = std::function<int(const CompletionRequestParams& req,
                                          const ServerTokenEmitFn& on_token,
                                          CompletionResultStats* out_stats)>;

class Hy41HttpServer {
public:
    struct RawHttpRequest {
        std::string                                  method;  // "GET" | "POST" | "OPTIONS"
        std::string                                  target;  // e.g. "/v1/chat/completions"
        std::unordered_map<std::string, std::string> headers; // Lowercased header keys
        std::string                                  body;
    };

    struct RawHttpResponse {
        int         status_code  = 200;
        std::string status_text  = "OK";
        std::string content_type = "application/json";
        std::string body;
        bool        is_sse       = false;
    };

    Hy41HttpServer(const ServerConfig& cfg,
                   const Hy41Tokenizer* tokenizer,
                   Hy41Engine* engine = nullptr);
    ~Hy41HttpServer();
    Hy41HttpServer(const Hy41HttpServer&) = delete;
    Hy41HttpServer& operator=(const Hy41HttpServer&) = delete;

    // Optional custom backend override (e.g. pure-CPU mock backend in `test_server_tokenizer`).
    void set_backend_override(ServerBackendFn fn);

    // Optional external prefix-cache stats hook (auto-read from `Hy41Engine*` when non-null).
    void set_prefix_cache_stats_provider(std::function<PrefixCacheStats()> fn);

    // Binds & listens on `cfg.host:cfg.port` (port=0 picks an ephemeral OS port).
    int start();

    // Blocking accept/serve loop (returns 0 on clean `stop()`).
    int serve_forever();

    // Thread-safe stop (unblocks `serve_forever()` and closes listening socket).
    void stop();

    int                   bound_port() const;
    bool                  is_running() const;
    const ServerConfig&   config() const;
    ServerMetricsSnapshot metrics() const;
    std::string           format_metrics_prometheus() const;
    std::string           format_metrics_json() const;

    // Synchronous in-process HTTP request dispatcher (supports all endpoints incl. SSE body
    // collection for pure-CPU unit tests without requiring external HTTP clients).
    RawHttpResponse handle_request_sync(const RawHttpRequest& req);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hy41
