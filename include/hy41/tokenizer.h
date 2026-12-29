#pragma once
// ============================================================================
// Hy4.1-flash Zero-Dependency C++17 Tokenizer & hy_v4 Chat Template Contract
//   - Pure standard C++17 (ZERO CUDA header deps -> builds & tests on CPU!)
//   - Canonical special token IDs & strings reconciled 1:1 with docs/SPEC.md §6.3
//   - Loads HuggingFace `tokenizer.json` (and optional tiktoken vocab in model_dir)
//   - Incremental UTF-8 streaming decoder (`decode_piece`) safe across multibyte
//     UTF-8 split tokens (CJK, emoji, etc.)
//   - `render_hy_v4_chat_template` auto-normalizes OpenAI `reasoning_effort`
//     ("none"/"off"/"disabled" -> "no_think"; "low"/"medium"/"high"/"xhigh" -> "high")
//     so dsh / LiteLLM / OpenAI SDKs work out of the box without HTTP 400!
// ============================================================================

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hy41 {

// ============================================================================
// 1. Canonical hy_v4 Special Token IDs & Exact UTF-8 Delimiters (SPEC.md §6.3)
//    Scoped in `hy41::tok` so this header stays 100% CUDA-free and never
//    collides with `hy41::kTok*` in `include/hy41/config.h`.
// ============================================================================
namespace tok {

constexpr int     kVocabSize          = 120832;
constexpr int32_t kBos                = 120000; // <｜hy_start:opensource｜>
constexpr int32_t kMiddle             = 120001; // <｜hy_middle:opensource｜>
constexpr int32_t kPad                = 120002; // <｜hy_pad:opensource｜>
constexpr int32_t kFimHole            = 120003; // <｜hy_fim▁hole｜>
constexpr int32_t kFimBegin           = 120004; // <｜hy_fim▁begin｜>
constexpr int32_t kFimEnd             = 120005; // <｜hy_fim▁end｜>
constexpr int32_t kEot                = 120008; // <｜hy_EOT｜>
constexpr int32_t kDflyMask           = 120009; // <｜hy_place▁holder▁no▁120009｜>
constexpr int32_t kEos                = 120025; // <｜hy_end:opensource｜>
constexpr int32_t kThinkStart         = 120029; // <think:opensource>
constexpr int32_t kThinkEnd           = 120030; // </think:opensource>
constexpr int32_t kToolCallStart      = 120033; // <tool_call:opensource>
constexpr int32_t kToolCallEnd        = 120034; // </tool_call:opensource>
constexpr int32_t kToolCallsStart     = 120035; // <tool_calls:opensource>
constexpr int32_t kToolCallsEnd       = 120036; // </tool_calls:opensource>
constexpr int32_t kToolRespStart      = 120037; // <tool_response:opensource>
constexpr int32_t kToolRespEnd        = 120038; // </tool_response:opensource>
constexpr int32_t kReasoningMode      = 120039; // <｜reasoning_mode:opensource｜>
constexpr int32_t kArgKeyStart        = 120040; // <arg_key:opensource>
constexpr int32_t kArgKeyEnd          = 120041; // </arg_key:opensource>
constexpr int32_t kArgValStart        = 120042; // <arg_value:opensource>
constexpr int32_t kArgValEnd          = 120043; // </arg_value:opensource>
constexpr int32_t kImagePad           = 120120;
constexpr int32_t kVideoPad           = 120124;

// Exact UTF-8 special token strings (full-width vertical bar U+FF5C = \xEF\xBD\x9C,
// lower one-eighth block U+2581 = \xE2\x96\x81)
constexpr const char* kStrBos            = "<\xEF\xBD\x9C" "hy_start:opensource\xEF\xBD\x9C>";
constexpr const char* kStrMiddle         = "<\xEF\xBD\x9C" "hy_middle:opensource\xEF\xBD\x9C>";
constexpr const char* kStrPad            = "<\xEF\xBD\x9C" "hy_pad:opensource\xEF\xBD\x9C>";
constexpr const char* kStrEot            = "<\xEF\xBD\x9C" "hy_EOT\xEF\xBD\x9C>";
constexpr const char* kStrDflyMask       = "<\xEF\xBD\x9C" "hy_place\xE2\x96\x81" "holder\xE2\x96\x81" "no\xE2\x96\x81" "120009\xEF\xBD\x9C>";
constexpr const char* kStrEos            = "<\xEF\xBD\x9C" "hy_end:opensource\xEF\xBD\x9C>";
constexpr const char* kStrThinkStart     = "<think:opensource>";
constexpr const char* kStrThinkEnd       = "</think:opensource>";
constexpr const char* kStrToolCallStart  = "<tool_call:opensource>";
constexpr const char* kStrToolCallEnd    = "</tool_call:opensource>";
constexpr const char* kStrToolCallsStart = "<tool_calls:opensource>";
constexpr const char* kStrToolCallsEnd   = "</tool_calls:opensource>";
constexpr const char* kStrToolRespStart  = "<tool_response:opensource>";
constexpr const char* kStrToolRespEnd    = "</tool_response:opensource>";
constexpr const char* kStrReasoningMode  = "<\xEF\xBD\x9C" "reasoning_mode:opensource\xEF\xBD\x9C>";
constexpr const char* kStrArgKeyStart    = "<arg_key:opensource>";
constexpr const char* kStrArgKeyEnd      = "</arg_key:opensource>";
constexpr const char* kStrArgValStart    = "<arg_value:opensource>";
constexpr const char* kStrArgValEnd      = "</arg_value:opensource>";

} // namespace tok

// ============================================================================
// 2. OpenAI Chat & Tool-Call Schemas + hy_v4 Reasoning Effort Normalization
// ============================================================================
struct ToolCallSpec {
    std::string id;             // e.g. "call_0"
    std::string name;           // Function name
    std::string arguments_json; // JSON object string "{...}"
};

struct ChatMessage {
    std::string               role;              // "system" | "developer" | "user" | "assistant" | "tool"
    std::string               content;           // UTF-8 message body
    std::string               reasoning_content; // Optional historical thinking text
    std::string               name;              // Optional function/participant name
    std::string               tool_call_id;      // Optional OpenAI tool_call_id for role="tool"
    std::vector<ToolCallSpec> tool_calls;        // Optional assistant tool calls
};

struct ToolFunctionDef {
    std::string name;
    std::string description;
    std::string parameters_json; // JSON Schema object string (e.g. {"type":"object",...})
};

struct ChatTemplateOptions {
    std::string reasoning_effort          = "high"; // Accepts OpenAI & hy_v4 values (auto-mapped!)
    bool        has_enable_thinking       = false;  // When true, `enable_thinking` overrides default
    bool        enable_thinking           = true;
    bool        add_generation_prompt     = true;
    bool        include_history_reasoning = false;  // Emit prior assistant reasoning_content if true
};

// Maps any OpenAI / LiteLLM / dsh `reasoning_effort` string cleanly to canonical
// hy_v4 reasoning mode ("no_think" or "high") — NEVER rejects standard OpenAI values!
//   - "none" | "off" | "disabled" | "disable" | "false" | "0" | "no_think" | "nothink" | "minimal" -> "no_think"
//   - "low" | "medium" | "high" | "xhigh" | "max" | "on" | "enabled" | "true" | "1" | "think" | ""  -> "high"
inline std::string normalize_hy_v4_reasoning_effort(const std::string& raw,
                                                    bool has_enable_thinking = false,
                                                    bool enable_thinking = true) {
    std::string low;
    low.reserve(raw.size());
    for (unsigned char c : raw) {
        if (!std::isspace(c)) low.push_back(static_cast<char>(std::tolower(c)));
    }
    if (low.empty()) {
        if (has_enable_thinking) return enable_thinking ? "high" : "no_think";
        return "high";
    }
    if (low == "none" || low == "off" || low == "disabled" || low == "disable" ||
        low == "false" || low == "0" || low == "no_think" || low == "nothink" ||
        low == "no-think" || low == "minimal") {
        return "no_think";
    }
    if (low == "low" || low == "medium" || low == "high" || low == "xhigh" ||
        low == "max" || low == "on" || low == "enabled" || low == "true" ||
        low == "1" || low == "think") {
        return "high";
    }
    if (has_enable_thinking) return enable_thinking ? "high" : "no_think";
    return "high";
}

// Renders messages + optional OpenAI tools into the exact `hy_v4` prompt string (SPEC.md §6.3):
//   - Synthesizes system turn if absent; injects tool definitions +
//     `<｜reasoning_mode:opensource｜>reasoning_effort:{high|no_think}`
//   - Ends generation prompt with `<think:opensource>` (high) or
//     `<think:opensource></think:opensource>` (no_think).
std::string render_hy_v4_chat_template(const std::vector<ChatMessage>& messages,
                                       const std::vector<ToolFunctionDef>& tools = {},
                                       const ChatTemplateOptions& opts = {});

// ============================================================================
// 3. Zero-Dependency C++17 BPE / Byte-Level Tokenizer (`src/core/tokenizer.cpp`)
// ============================================================================
class Hy41Tokenizer {
public:
    struct StreamDecoderState {
        std::string pending_bytes; // Buffers incomplete trailing UTF-8 multibyte sequence
    };

    Hy41Tokenizer();
    ~Hy41Tokenizer();
    Hy41Tokenizer(const Hy41Tokenizer&) = delete;
    Hy41Tokenizer& operator=(const Hy41Tokenizer&) = delete;
    Hy41Tokenizer(Hy41Tokenizer&&) noexcept;
    Hy41Tokenizer& operator=(Hy41Tokenizer&&) noexcept;

    // Auto-discovers `tokenizer.json` (or `.tiktoken` vocab) inside `model_dir`.
    // Returns 0 on success, non-zero on IO/parse error.
    int load_from_model_dir(const std::string& model_dir, std::string* err_out = nullptr);

    // Explicitly loads a HuggingFace `tokenizer.json` file or in-memory JSON string.
    int load_from_tokenizer_json(const std::string& json_path, std::string* err_out = nullptr);
    int load_from_json_string(const std::string& json_text, std::string* err_out = nullptr);

    // Optional loader for tiktoken base64 rank file (`<b64_token> <rank>\n`) + hy_v4 special tokens.
    int load_from_tiktoken_file(const std::string& tiktoken_path, std::string* err_out = nullptr);

    bool is_loaded() const;
    int  vocab_size() const;

    int32_t bos_id() const;
    int32_t eos_id() const;
    int32_t pad_id() const;
    bool    is_special_token(int32_t id) const;

    int32_t     token_to_id(const std::string& token) const;
    std::string id_to_token(int32_t id) const;

    // Encodes UTF-8 text into token IDs.
    //   - `parse_special`: recognizes added/special tokens (`<｜hy_start:opensource｜>`,
    //     `<think:opensource>`, `<tool_call:opensource>`, etc.) atomically before BPE.
    //   - `add_special_tokens`: prepends BOS (120000) when true and not already present.
    std::vector<int32_t> encode(const std::string& text,
                                bool add_special_tokens = false,
                                bool parse_special = true) const;

    // Batch decode of token IDs into UTF-8 string.
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;
    std::string decode(const int32_t* ids, size_t count, bool skip_special_tokens = false) const;

    // Incremental UTF-8 streaming decode: emits only complete valid UTF-8 codepoints,
    // holding incomplete multibyte tails inside `state->pending_bytes` until completed.
    std::string decode_piece(int32_t id,
                             StreamDecoderState* state,
                             bool skip_special_tokens = false) const;

    // Flushes any remaining bytes at end-of-stream (replacing invalid trailing bytes with U+FFFD).
    std::string flush_stream_decoder(StreamDecoderState* state) const;

    // Convenience: renders `hy_v4` chat template and encodes with `parse_special=true`.
    std::vector<int32_t> apply_chat_template_and_encode(
        const std::vector<ChatMessage>& messages,
        const std::vector<ToolFunctionDef>& tools = {},
        const ChatTemplateOptions& opts = {}) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hy41
