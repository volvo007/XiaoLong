// ============================================================================
// Hy4.1-flash Zero-Python OpenAI-Compatible HTTP/SSE Server Implementation
//   - Pure C++17 + POSIX sockets (100% CPU-compilable with -DHY41_CPU_ONLY=1)
//   - Implements:
//       * HyV4StreamParser    (incremental <think:opensource> & <tool_call:opensource>)
//       * HyV4RepetitionGuard (A->B cross-step cycle & n-gram tail loop breaker)
//       * Hy41HttpServer      (/health, /v1/models, /metrics, /v1/completions,
//                              /v1/chat/completions JSON + SSE streaming)
// ============================================================================

#include "hy41/server.h"
#include "../core/json_min.h"

#ifndef HY41_CPU_ONLY
#include "hy41/engine.h"
#endif

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace hy41 {

namespace {

// ============================================================================
// JSON String Escaping & Compact Serialization Helpers
// ============================================================================
std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string json_quote(const std::string& s) {
    return "\"" + json_escape(s) + "\"";
}

std::string json_serialize(const json::Value& v) {
    switch (v.type) {
        case json::Value::Type::Null:
            return "null";
        case json::Value::Type::Bool:
            return v.b_val ? "true" : "false";
        case json::Value::Type::Int:
            return std::to_string(v.i_val);
        case json::Value::Type::Double: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.d_val);
            return std::string(buf);
        }
        case json::Value::Type::String:
            return json_quote(v.s_val);
        case json::Value::Type::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += json_serialize(v.arr[i]);
            }
            out.push_back(']');
            return out;
        }
        case json::Value::Type::Object: {
            std::string out = "{";
            bool first = true;
            for (const auto& kv : v.obj) {
                if (!first) out.push_back(',');
                first = false;
                out += json_quote(kv.first);
                out.push_back(':');
                out += json_serialize(kv.second);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

std::string trim_ascii(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

int64_t unix_timestamp_sec() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

// ============================================================================
// hy_v4 Tool Call Body Parser
//   Supports canonical:
//     fn_name<arg_key:opensource>k1</arg_key:opensource><arg_value:opensource>v1</arg_value:opensource>
//   and JSON fallback:
//     {"name":"fn_name","arguments":{"k1":"v1"}}
// ============================================================================
ParsedToolCall parse_hy_v4_tool_call_body(const std::string& raw_body, int index) {
    ParsedToolCall tc;
    tc.index = index;
    tc.id = "call_hy41_" + std::to_string(index);
    tc.arguments_json = "{}";

    const std::string body = trim_ascii(raw_body);
    if (body.empty()) return tc;

    // 1. JSON fallback if body starts with '{' and parses cleanly
    if (body[0] == '{') {
        json::Value obj;
        if (json::parse_string_dom(body, obj) && obj.is_object()) {
            if (const auto* n = obj.get("name"); n && n->is_string()) {
                tc.name = n->s_val;
            }
            if (const auto* a = obj.get("arguments")) {
                if (a->is_string()) {
                    tc.arguments_json = a->s_val;
                } else {
                    tc.arguments_json = json_serialize(*a);
                }
            }
            return tc;
        }
    }

    // 2. Canonical hy_v4 <arg_key:opensource> / <arg_value:opensource> format
    const std::string k_open  = tok::kStrArgKeyStart;
    const std::string k_close = tok::kStrArgKeyEnd;
    const std::string v_open  = tok::kStrArgValStart;
    const std::string v_close = tok::kStrArgValEnd;

    size_t first_key = body.find(k_open);
    if (first_key == std::string::npos) {
        tc.name = body;
        return tc;
    }

    tc.name = trim_ascii(body.substr(0, first_key));

    std::string args = "{";
    bool first_arg = true;
    size_t cur = first_key;
    while (cur < body.size()) {
        size_t ks = body.find(k_open, cur);
        if (ks == std::string::npos) break;
        ks += k_open.size();
        size_t ke = body.find(k_close, ks);
        if (ke == std::string::npos) break;
        std::string key = trim_ascii(body.substr(ks, ke - ks));

        size_t vs = body.find(v_open, ke + k_close.size());
        if (vs == std::string::npos) break;
        vs += v_open.size();
        size_t ve = body.find(v_close, vs);
        if (ve == std::string::npos) {
            ve = body.size();
            cur = body.size();
        } else {
            cur = ve + v_close.size();
        }

        std::string raw_val = body.substr(vs, ve - vs);
        std::string trimmed_val = trim_ascii(raw_val);

        if (!first_arg) args.push_back(',');
        first_arg = false;
        args += json_quote(key);
        args.push_back(':');

        // Preserve valid JSON literals (objects, arrays, numbers, bools, null, quoted strings)
        json::Value parsed_v;
        if (!trimmed_val.empty() && json::parse_string_dom(trimmed_val, parsed_v)) {
            args += json_serialize(parsed_v);
        } else {
            args += json_quote(raw_val);
        }
    }
    args.push_back('}');
    tc.arguments_json = std::move(args);
    return tc;
}

// ============================================================================
// Socket Send / Recv Helpers (SIGPIPE-Safe on macOS & Linux)
// ============================================================================
bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef MSG_NOSIGNAL
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
#else
        ssize_t n = ::send(fd, data + sent, len - sent, 0);
#endif
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_all(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

bool decode_chunked_body(const std::string& raw, std::string& out, size_t max_bytes) {
    out.clear();
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t crlf = raw.find("\r\n", pos);
        if (crlf == std::string::npos) return false;
        std::string size_line = raw.substr(pos, crlf - pos);
        size_t semi = size_line.find(';');
        if (semi != std::string::npos) size_line.resize(semi);
        size_line = trim_ascii(size_line);
        if (size_line.empty()) return false;
        char* ep = nullptr;
        unsigned long long chunk_len = std::strtoull(size_line.c_str(), &ep, 16);
        if (!ep || *ep != '\0') return false;
        pos = crlf + 2;
        if (chunk_len == 0) return true;
        if (out.size() + chunk_len > max_bytes) return false;
        if (pos + chunk_len + 2 > raw.size()) return false;
        out.append(raw, pos, static_cast<size_t>(chunk_len));
        pos += static_cast<size_t>(chunk_len) + 2;
    }
    return false;
}

std::string build_openai_error_json(const std::string& message,
                                    const std::string& type,
                                    const std::string& code) {
    return "{\"error\":{\"message\":" + json_quote(message) +
           ",\"type\":" + json_quote(type) +
           ",\"code\":" + json_quote(code) + "}}";
}

// Formats a single OpenAI chat.completion.chunk SSE frame
std::string format_chat_sse_chunk(const std::string& id,
                                  int64_t created,
                                  const std::string& model,
                                  const std::string& delta_json,
                                  const std::string& finish_reason_json,
                                  const std::string& usage_json = "") {
    std::string out = "data: {\"id\":" + json_quote(id) +
                      ",\"object\":\"chat.completion.chunk\",\"created\":" +
                      std::to_string(created) + ",\"model\":" + json_quote(model) +
                      ",\"choices\":[{\"index\":0,\"delta\":" + delta_json +
                      ",\"finish_reason\":" + finish_reason_json + "}]";
    if (!usage_json.empty()) {
        out += ",\"usage\":" + usage_json;
    }
    out += "}\n\n";
    return out;
}

std::string format_text_sse_chunk(const std::string& id,
                                  int64_t created,
                                  const std::string& model,
                                  const std::string& text,
                                  const std::string& finish_reason_json,
                                  const std::string& usage_json = "") {
    std::string out = "data: {\"id\":" + json_quote(id) +
                      ",\"object\":\"text_completion\",\"created\":" +
                      std::to_string(created) + ",\"model\":" + json_quote(model) +
                      ",\"choices\":[{\"index\":0,\"text\":" + json_quote(text) +
                      ",\"logprobs\":null,\"finish_reason\":" + finish_reason_json + "}]";
    if (!usage_json.empty()) {
        out += ",\"usage\":" + usage_json;
    }
    out += "}\n\n";
    return out;
}

std::string format_usage_json(int prompt_tokens, int cached_tokens, int completion_tokens) {
    return "{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
           ",\"completion_tokens\":" + std::to_string(completion_tokens) +
           ",\"total_tokens\":" + std::to_string(prompt_tokens + completion_tokens) +
           ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_tokens) + "}}";
}

std::string format_tool_calls_array_json(const std::vector<ParsedToolCall>& tcs, bool include_index) {
    std::string out = "[";
    for (size_t i = 0; i < tcs.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('{');
        if (include_index) {
            out += "\"index\":" + std::to_string(tcs[i].index) + ",";
        }
        out += "\"id\":" + json_quote(tcs[i].id) +
               ",\"type\":\"function\",\"function\":{\"name\":" + json_quote(tcs[i].name) +
               ",\"arguments\":" + json_quote(tcs[i].arguments_json) + "}}";
    }
    out.push_back(']');
    return out;
}

// Extracts OpenAI message content (either plain string or array of {"type":"text","text":"..."})
std::string extract_message_content(const json::Value* v) {
    if (!v || v->is_null()) return "";
    if (v->is_string()) return v->s_val;
    if (v->is_array()) {
        std::string out;
        for (const auto& part : v->arr) {
            if (part.is_string()) {
                out += part.s_val;
            } else if (part.is_object()) {
                if (const auto* t = part.get("text"); t && t->is_string()) {
                    out += t->s_val;
                }
            }
        }
        return out;
    }
    return "";
}

bool contains_stop_string(const std::string& text,
                          const std::vector<std::string>& stops,
                          size_t* cut_pos) {
    size_t best = std::string::npos;
    for (const auto& s : stops) {
        if (s.empty()) continue;
        size_t p = text.find(s);
        if (p != std::string::npos && (best == std::string::npos || p < best)) {
            best = p;
        }
    }
    if (best != std::string::npos) {
        if (cut_pos) *cut_pos = best;
        return true;
    }
    return false;
}

} // namespace

// ============================================================================
// 1. HyV4StreamParser Implementation
// ============================================================================
struct HyV4StreamParser::Impl {
    enum class Mode : uint8_t {
        Normal         = 0,
        Thinking       = 1,
        ToolCallsOuter = 2,
        ToolCallBody   = 3
    };

    enum class TagAction : uint8_t {
        ThinkStart     = 0,
        ThinkEnd       = 1,
        ToolCallsStart = 2,
        ToolCallsEnd   = 3,
        ToolCallStart  = 4,
        ToolCallEnd    = 5,
        StripControl   = 6
    };

    struct TagSpec {
        const char* text;
        size_t      len;
        TagAction   action;
    };

    Mode                        mode = Mode::Normal;
    bool                        inside_tool_calls_wrapper = false;
    std::string                 pending;
    std::string                 tool_call_buf;
    std::string                 full_reasoning;
    std::string                 full_content;
    std::vector<ParsedToolCall> tool_calls;

    void reset(bool start_in_thinking) {
        mode = start_in_thinking ? Mode::Thinking : Mode::Normal;
        inside_tool_calls_wrapper = false;
        pending.clear();
        tool_call_buf.clear();
        full_reasoning.clear();
        full_content.clear();
        tool_calls.clear();
    }

    void emit_text(const char* ptr, size_t n, StreamParseDelta& delta) {
        if (n == 0) return;
        switch (mode) {
            case Mode::Normal:
                delta.content_delta.append(ptr, n);
                full_content.append(ptr, n);
                break;
            case Mode::Thinking:
                delta.reasoning_delta.append(ptr, n);
                full_reasoning.append(ptr, n);
                break;
            case Mode::ToolCallsOuter:
                // Whitespace/noise between <tool_call:opensource> blocks is ignored cleanly
                break;
            case Mode::ToolCallBody:
                tool_call_buf.append(ptr, n);
                break;
        }
    }

    void flush_tool_call(StreamParseDelta& delta) {
        const std::string trimmed = trim_ascii(tool_call_buf);
        tool_call_buf.clear();
        if (trimmed.empty()) return;
        ParsedToolCall tc = parse_hy_v4_tool_call_body(trimmed, static_cast<int>(tool_calls.size()));
        if (!tc.name.empty()) {
            tool_calls.push_back(tc);
            delta.new_tool_calls.push_back(std::move(tc));
        }
    }

    static void get_active_tags(Mode m, std::vector<TagSpec>& out) {
        out.clear();
        auto add = [&](const char* s, TagAction a) {
            out.push_back(TagSpec{s, std::strlen(s), a});
        };
        if (m == Mode::Normal) {
            add(tok::kStrThinkStart,     TagAction::ThinkStart);
            add(tok::kStrThinkEnd,       TagAction::ThinkEnd);
            add(tok::kStrToolCallsStart, TagAction::ToolCallsStart);
            add(tok::kStrToolCallsEnd,   TagAction::ToolCallsEnd);
            add(tok::kStrToolCallStart,  TagAction::ToolCallStart);
            add(tok::kStrEos,            TagAction::StripControl);
            add(tok::kStrEot,            TagAction::StripControl);
        } else if (m == Mode::Thinking) {
            add(tok::kStrThinkEnd,       TagAction::ThinkEnd);
            add(tok::kStrToolCallsStart, TagAction::ToolCallsStart);
            add(tok::kStrToolCallStart,  TagAction::ToolCallStart);
            add(tok::kStrEos,            TagAction::StripControl);
            add(tok::kStrEot,            TagAction::StripControl);
        } else if (m == Mode::ToolCallsOuter) {
            add(tok::kStrToolCallStart,  TagAction::ToolCallStart);
            add(tok::kStrToolCallsEnd,   TagAction::ToolCallsEnd);
            add(tok::kStrEos,            TagAction::StripControl);
            add(tok::kStrEot,            TagAction::StripControl);
        } else { // Mode::ToolCallBody
            add(tok::kStrToolCallEnd,    TagAction::ToolCallEnd);
            add(tok::kStrToolCallsEnd,   TagAction::ToolCallsEnd);
            add(tok::kStrEos,            TagAction::StripControl);
            add(tok::kStrEot,            TagAction::StripControl);
        }
    }

    void process_pending(StreamParseDelta& delta) {
        std::vector<TagSpec> tags;
        tags.reserve(8);

        while (!pending.empty()) {
            const size_t lt = pending.find('<');
            if (lt == std::string::npos) {
                emit_text(pending.data(), pending.size(), delta);
                pending.clear();
                break;
            }
            if (lt > 0) {
                emit_text(pending.data(), lt, delta);
                pending.erase(0, lt);
            }

            // Now pending[0] == '<'
            get_active_tags(mode, tags);

            bool matched_full = false;
            bool is_partial_prefix = false;

            for (const auto& t : tags) {
                if (pending.size() >= t.len &&
                    pending.compare(0, t.len, t.text, t.len) == 0) {
                    pending.erase(0, t.len);
                    switch (t.action) {
                        case TagAction::ThinkStart:
                            mode = Mode::Thinking;
                            break;
                        case TagAction::ThinkEnd:
                            mode = Mode::Normal;
                            break;
                        case TagAction::ToolCallsStart:
                            inside_tool_calls_wrapper = true;
                            mode = Mode::ToolCallsOuter;
                            break;
                        case TagAction::ToolCallsEnd:
                            if (mode == Mode::ToolCallBody) flush_tool_call(delta);
                            inside_tool_calls_wrapper = false;
                            mode = Mode::Normal;
                            break;
                        case TagAction::ToolCallStart:
                            tool_call_buf.clear();
                            mode = Mode::ToolCallBody;
                            break;
                        case TagAction::ToolCallEnd:
                            flush_tool_call(delta);
                            mode = inside_tool_calls_wrapper ? Mode::ToolCallsOuter : Mode::Normal;
                            break;
                        case TagAction::StripControl:
                            break;
                    }
                    matched_full = true;
                    break;
                }
                if (pending.size() < t.len &&
                    std::memcmp(pending.data(), t.text, pending.size()) == 0) {
                    is_partial_prefix = true;
                }
            }

            if (matched_full) continue;
            if (is_partial_prefix) break;

            // Diverged from all candidate hy_v4 tags (e.g. "<svg>", "<rect/>", "<div>"):
            // emit '<' immediately so legitimate XML/HTML/SVG streams without delay!
            emit_text(pending.data(), 1, delta);
            pending.erase(0, 1);
        }
    }
};

HyV4StreamParser::HyV4StreamParser(bool start_in_thinking) : impl_(std::make_unique<Impl>()) {
    impl_->reset(start_in_thinking);
}
HyV4StreamParser::~HyV4StreamParser() = default;
HyV4StreamParser::HyV4StreamParser(HyV4StreamParser&&) noexcept = default;
HyV4StreamParser& HyV4StreamParser::operator=(HyV4StreamParser&&) noexcept = default;

void HyV4StreamParser::reset(bool start_in_thinking) {
    impl_->reset(start_in_thinking);
}

StreamParseDelta HyV4StreamParser::feed(const std::string& piece) {
    StreamParseDelta delta;
    if (piece.empty()) return delta;
    impl_->pending.append(piece);
    impl_->process_pending(delta);
    return delta;
}

StreamParseDelta HyV4StreamParser::finish() {
    StreamParseDelta delta;
    if (!impl_->pending.empty()) {
        impl_->emit_text(impl_->pending.data(), impl_->pending.size(), delta);
        impl_->pending.clear();
    }
    if (impl_->mode == Impl::Mode::ToolCallBody) {
        impl_->flush_tool_call(delta);
        impl_->mode = Impl::Mode::Normal;
    }
    impl_->inside_tool_calls_wrapper = false;
    return delta;
}

bool HyV4StreamParser::in_thinking() const {
    return impl_->mode == Impl::Mode::Thinking;
}

bool HyV4StreamParser::in_tool_calls() const {
    return impl_->mode == Impl::Mode::ToolCallsOuter || impl_->mode == Impl::Mode::ToolCallBody;
}

bool HyV4StreamParser::has_tool_calls() const {
    return !impl_->tool_calls.empty();
}

const std::vector<ParsedToolCall>& HyV4StreamParser::all_tool_calls() const {
    return impl_->tool_calls;
}

const std::string& HyV4StreamParser::full_reasoning() const {
    return impl_->full_reasoning;
}

const std::string& HyV4StreamParser::full_content() const {
    return impl_->full_content;
}

// ============================================================================
// 2. HyV4RepetitionGuard Implementation (A->B Cycle & Periodic Tail Detector)
// ============================================================================
struct HyV4RepetitionGuard::Impl {
    int                  window_chars     = 512;
    int                  min_period_chars = 24;
    int                  max_repeats      = 4;
    size_t               max_text_buf     = 2048;
    std::string          tail_text;
    std::vector<int32_t> tail_tokens;
    bool                 triggered        = false;
    std::string          reason;

    Impl(int w, int min_p, int max_r)
        : window_chars(std::max(32, w)),
          min_period_chars(std::max(4, min_p)),
          max_repeats(std::max(2, max_r)) {
        const size_t min_needed = static_cast<size_t>(window_chars) * static_cast<size_t>(max_repeats);
        max_text_buf = std::max<size_t>(min_needed + 256, 2048);
    }

    void reset() {
        tail_text.clear();
        tail_tokens.clear();
        triggered = false;
        reason.clear();
    }

    bool check_text_loop() {
        const size_t L = tail_text.size();
        const size_t reps = static_cast<size_t>(max_repeats);
        const size_t min_p = static_cast<size_t>(min_period_chars);
        if (L < min_p * reps) return false;

        const size_t max_p = std::min(static_cast<size_t>(window_chars), L / reps);
        const char* data = tail_text.data();

        // Check every candidate period P in [min_p .. max_p]:
        // catches both A A A A (P=len(A)) and A->B->A->B->A->B->A->B (P=len(A)+len(B))!
        for (size_t p = min_p; p <= max_p; ++p) {
            const char* last = data + (L - p);
            const char* prev = data + (L - 2 * p);
            // Fast 2-byte suffix filter avoids memcmp on 99.9% of non-matches
            if (last[p - 1] != prev[p - 1] || last[0] != prev[0]) continue;

            bool all_eq = true;
            for (size_t r = 1; r < reps; ++r) {
                const char* blk = data + (L - (r + 1) * p);
                if (std::memcmp(blk, last, p) != 0) {
                    all_eq = false;
                    break;
                }
            }
            if (all_eq) {
                triggered = true;
                reason = "periodic_text_loop(period=" + std::to_string(p) +
                         ",repeats=" + std::to_string(max_repeats) + ")";
                return true;
            }
        }
        return false;
    }

    bool check_token_loop() {
        const size_t L = tail_tokens.size();
        // 1. Single-token degenerate run (e.g. 32 identical tokens in a row)
        const size_t single_limit = static_cast<size_t>(std::max(max_repeats * 8, 32));
        if (L >= single_limit) {
            const int32_t last = tail_tokens[L - 1];
            bool all_same = true;
            for (size_t i = 1; i < single_limit; ++i) {
                if (tail_tokens[L - 1 - i] != last) {
                    all_same = false;
                    break;
                }
            }
            if (all_same) {
                triggered = true;
                reason = "single_token_loop(id=" + std::to_string(last) +
                         ",repeats=" + std::to_string(single_limit) + ")";
                return true;
            }
        }

        // 2. Multi-token cycle (period 2..64 repeated max_repeats + 2 times)
        const size_t cyc_reps = static_cast<size_t>(max_repeats + 2);
        const size_t max_p = std::min<size_t>(64, L / cyc_reps);
        for (size_t p = 2; p <= max_p; ++p) {
            const int32_t* last = tail_tokens.data() + (L - p);
            const int32_t* prev = tail_tokens.data() + (L - 2 * p);
            if (last[p - 1] != prev[p - 1] || last[0] != prev[0]) continue;
            bool all_eq = true;
            for (size_t r = 1; r < cyc_reps; ++r) {
                const int32_t* blk = tail_tokens.data() + (L - (r + 1) * p);
                if (std::memcmp(blk, last, p * sizeof(int32_t)) != 0) {
                    all_eq = false;
                    break;
                }
            }
            if (all_eq) {
                triggered = true;
                reason = "token_cycle_loop(period=" + std::to_string(p) +
                         ",repeats=" + std::to_string(cyc_reps) + ")";
                return true;
            }
        }
        return false;
    }
};

HyV4RepetitionGuard::HyV4RepetitionGuard(int window_chars,
                                         int min_period_chars,
                                         int max_repeats)
    : impl_(std::make_unique<Impl>(window_chars, min_period_chars, max_repeats)) {}

HyV4RepetitionGuard::~HyV4RepetitionGuard() = default;

void HyV4RepetitionGuard::reset() {
    impl_->reset();
}

bool HyV4RepetitionGuard::observe_text(const std::string& text_delta) {
    if (impl_->triggered) return true;
    if (text_delta.empty()) return false;
    impl_->tail_text.append(text_delta);
    if (impl_->tail_text.size() > impl_->max_text_buf) {
        impl_->tail_text.erase(0, impl_->tail_text.size() - impl_->max_text_buf);
    }
    return impl_->check_text_loop();
}

bool HyV4RepetitionGuard::observe_token(int32_t token_id) {
    if (impl_->triggered) return true;
    impl_->tail_tokens.push_back(token_id);
    if (impl_->tail_tokens.size() > 512) {
        impl_->tail_tokens.erase(impl_->tail_tokens.begin(),
                                 impl_->tail_tokens.begin() + (impl_->tail_tokens.size() - 512));
    }
    return impl_->check_token_loop();
}

bool HyV4RepetitionGuard::triggered() const {
    return impl_->triggered;
}

const std::string& HyV4RepetitionGuard::reason() const {
    return impl_->reason;
}

// ============================================================================
// 3. Hy41HttpServer Implementation (POSIX Socket HTTP/1.1 + SSE)
// ============================================================================
struct Hy41HttpServer::Impl {
    ServerConfig                     cfg;
    const Hy41Tokenizer*             tokenizer = nullptr;
    Hy41Engine*                      engine    = nullptr;
    ServerBackendFn                  backend_override;
    std::function<PrefixCacheStats()> prefix_stats_provider;

    std::atomic<int>                 listen_fd{-1};
    int                              wake_pipe[2] = {-1, -1};
    std::atomic<int>                 bound_port{0};
    std::atomic<bool>                running{false};
    std::atomic<bool>                stop_requested{false};
    std::atomic<bool>                in_serve_loop{false};
    std::atomic<uint64_t>            req_id_seq{1};

    mutable std::mutex               metrics_mu;
    ServerMetricsSnapshot            metrics_snap;
    std::mutex                       gen_mu;

    Impl(const ServerConfig& c, const Hy41Tokenizer* tok, Hy41Engine* eng)
        : cfg(c), tokenizer(tok), engine(eng) {}

    void close_sockets() {
        int fd = listen_fd.exchange(-1);
        if (fd >= 0) ::close(fd);
        if (wake_pipe[0] >= 0) { ::close(wake_pipe[0]); wake_pipe[0] = -1; }
        if (wake_pipe[1] >= 0) { ::close(wake_pipe[1]); wake_pipe[1] = -1; }
    }

    ~Impl() {
        stop();
        close_sockets();
    }

    int start() {
        if (running.load()) return 0;
        close_sockets();

        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;

        int opt = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        // Non-blocking listen socket ensures accept() can NEVER block on shutdown
        int fl = ::fcntl(fd, F_GETFL, 0);
        if (fl >= 0) (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
        if (cfg.host.empty() || cfg.host == "0.0.0.0") {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else {
            if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
                ::close(fd);
                return -1;
            }
        }

        if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(fd);
            return -1;
        }
        if (::listen(fd, 64) < 0) {
            ::close(fd);
            return -1;
        }

        if (::pipe(wake_pipe) == 0) {
            for (int k = 0; k < 2; ++k) {
                int pfl = ::fcntl(wake_pipe[k], F_GETFL, 0);
                if (pfl >= 0) (void)::fcntl(wake_pipe[k], F_SETFL, pfl | O_NONBLOCK);
            }
        } else {
            wake_pipe[0] = wake_pipe[1] = -1;
        }

        sockaddr_in actual{};
        socklen_t alen = sizeof(actual);
        if (::getsockname(fd, reinterpret_cast<sockaddr*>(&actual), &alen) == 0) {
            bound_port.store(static_cast<int>(ntohs(actual.sin_port)));
        } else {
            bound_port.store(cfg.port);
        }

        listen_fd.store(fd);
        stop_requested.store(false);
        running.store(true);
        return 0;
    }

    // Async-signal-safe & race-free wakeup (no close() while serve_forever() is in poll()!)
    void stop() {
        stop_requested.store(true);
        running.store(false);
        if (wake_pipe[1] >= 0) {
            const char b = 'x';
            ssize_t ignored = ::write(wake_pipe[1], &b, 1);
            (void)ignored;
        }
        if (!in_serve_loop.load()) {
            int fd = listen_fd.exchange(-1);
            if (fd >= 0) {
                ::shutdown(fd, SHUT_RDWR);
                ::close(fd);
            }
        }
    }

    ServerMetricsSnapshot snapshot_metrics() const {
        ServerMetricsSnapshot snap;
        {
            std::lock_guard<std::mutex> lk(metrics_mu);
            snap = metrics_snap;
        }
        if (prefix_stats_provider) {
            snap.prefix_cache = prefix_stats_provider();
        }
#ifndef HY41_CPU_ONLY
        else if (engine != nullptr) {
            snap.prefix_cache = engine->prefix_cache_stats();
        }
#endif
        if (snap.dfly_rounds_total > 0) {
            snap.dfly_mean_tokens_per_step =
                static_cast<double>(snap.dfly_accepted_tokens + snap.dfly_rounds_total) /
                static_cast<double>(snap.dfly_rounds_total);
        } else {
            snap.dfly_mean_tokens_per_step = 1.0;
        }
        return snap;
    }

    std::string format_prometheus() const {
        const auto m = snapshot_metrics();
        std::ostringstream oss;
        oss << "# TYPE hy41_requests_total counter\n"
            << "hy41_requests_total " << m.requests_total << "\n"
            << "# TYPE hy41_requests_in_flight gauge\n"
            << "hy41_requests_in_flight " << m.requests_in_flight << "\n"
            << "# TYPE hy41_requests_errors counter\n"
            << "hy41_requests_errors " << m.requests_errors << "\n"
            << "# TYPE hy41_prefill_tokens_total counter\n"
            << "hy41_prefill_tokens_total " << m.prefill_tokens_total << "\n"
            << "# TYPE hy41_decode_tokens_total counter\n"
            << "hy41_decode_tokens_total " << m.decode_tokens_total << "\n"
            << "# TYPE hy41_dfly_rounds_total counter\n"
            << "hy41_dfly_rounds_total " << m.dfly_rounds_total << "\n"
            << "# TYPE hy41_dfly_drafted_tokens counter\n"
            << "hy41_dfly_drafted_tokens " << m.dfly_drafted_tokens << "\n"
            << "# TYPE hy41_dfly_accepted_tokens counter\n"
            << "hy41_dfly_accepted_tokens " << m.dfly_accepted_tokens << "\n"
            << "# TYPE hy41_dfly_mean_tokens_per_step gauge\n"
            << "hy41_dfly_mean_tokens_per_step " << m.dfly_mean_tokens_per_step << "\n"
            << "# TYPE hy41_repetition_guard_trips counter\n"
            << "hy41_repetition_guard_trips " << m.repetition_guard_trips << "\n"
            << "# TYPE hy41_prefix_cache_queries counter\n"
            << "hy41_prefix_cache_queries " << m.prefix_cache.queries << "\n"
            << "# TYPE hy41_prefix_cache_hits counter\n"
            << "hy41_prefix_cache_hits " << m.prefix_cache.hits << "\n"
            << "# TYPE hy41_prefix_cache_warm_reuses counter\n"
            << "hy41_prefix_cache_warm_reuses " << m.prefix_cache.warm_reuses << "\n"
            << "# TYPE hy41_prefix_cache_cached_tokens_hit counter\n"
            << "hy41_prefix_cache_cached_tokens_hit " << m.prefix_cache.cached_tokens_hit << "\n"
            << "# TYPE hy41_prefix_cache_cached_blocks gauge\n"
            << "hy41_prefix_cache_cached_blocks " << m.prefix_cache.cached_blocks << "\n"
            << "# TYPE hy41_prefix_cache_evictions counter\n"
            << "hy41_prefix_cache_evictions " << m.prefix_cache.evictions << "\n";
        return oss.str();
    }

    std::string format_json_metrics() const {
        const auto m = snapshot_metrics();
        std::ostringstream oss;
        oss << "{"
            << "\"requests_total\":" << m.requests_total << ","
            << "\"requests_in_flight\":" << m.requests_in_flight << ","
            << "\"requests_errors\":" << m.requests_errors << ","
            << "\"prefill_tokens_total\":" << m.prefill_tokens_total << ","
            << "\"decode_tokens_total\":" << m.decode_tokens_total << ","
            << "\"dfly_rounds_total\":" << m.dfly_rounds_total << ","
            << "\"dfly_drafted_tokens\":" << m.dfly_drafted_tokens << ","
            << "\"dfly_accepted_tokens\":" << m.dfly_accepted_tokens << ","
            << "\"dfly_mean_tokens_per_step\":" << m.dfly_mean_tokens_per_step << ","
            << "\"repetition_guard_trips\":" << m.repetition_guard_trips << ","
            << "\"prefix_cache\":{"
            << "\"queries\":" << m.prefix_cache.queries << ","
            << "\"hits\":" << m.prefix_cache.hits << ","
            << "\"warm_reuses\":" << m.prefix_cache.warm_reuses << ","
            << "\"total_prompt_tokens\":" << m.prefix_cache.total_prompt_tokens << ","
            << "\"cached_tokens_hit\":" << m.prefix_cache.cached_tokens_hit << ","
            << "\"evictions\":" << m.prefix_cache.evictions << ","
            << "\"cached_blocks\":" << m.prefix_cache.cached_blocks << ","
            << "\"pinned_blocks\":" << m.prefix_cache.pinned_blocks << ","
            << "\"capacity_blocks\":" << m.prefix_cache.capacity_blocks
            << "}}";
        return oss.str();
    }

    bool check_auth(const RawHttpRequest& req) const {
        if (cfg.api_key.empty()) return true;
        auto it = req.headers.find("authorization");
        if (it != req.headers.end()) {
            const std::string expected = "Bearer " + cfg.api_key;
            if (it->second == expected) return true;
        }
        auto it2 = req.headers.find("x-api-key");
        if (it2 != req.headers.end() && it2->second == cfg.api_key) {
            return true;
        }
        return false;
    }

    int run_backend(const CompletionRequestParams& params,
                    const ServerTokenEmitFn& on_token,
                    CompletionResultStats* out_stats) {
        if (backend_override) {
            return backend_override(params, on_token, out_stats);
        }
#ifndef HY41_CPU_ONLY
        if (engine != nullptr) {
            int cached = 0;
            int gen = 0;
            int rounds = 0;
            int drafted = 0;
            int accepted = 0;
            auto t0 = std::chrono::steady_clock::now();
            int rc = engine->generate_stream(
                /*slot_id=*/0,
                params.prompt_tokens.data(),
                static_cast<int>(params.prompt_tokens.size()),
                params.max_tokens,
                params.stop_token_ids,
                params.temperature,
                params.top_p,
                params.top_k,
                params.seed,
                on_token,
                &cached,
                &gen,
                &rounds,
                &drafted,
                &accepted);
            auto t1 = std::chrono::steady_clock::now();
            if (out_stats) {
                out_stats->prompt_tokens = static_cast<int>(params.prompt_tokens.size());
                out_stats->cached_prompt_tokens = cached;
                out_stats->completion_tokens = gen;
                out_stats->draft_rounds = rounds;
                out_stats->drafted_tokens = drafted;
                out_stats->accepted_tokens = accepted;
                out_stats->decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                out_stats->finish_reason = (gen >= params.max_tokens) ? "length" : "stop";
            }
            return rc;
        }
#endif
        return -1;
    }

    // Shared SSE-capable dispatcher (`sse_sink` writes live on socket OR appends to response body)
    RawHttpResponse dispatch(const RawHttpRequest& req,
                             const std::function<bool(const std::string&)>& sse_sink) {
        RawHttpResponse resp;

        // Split path and query string
        std::string path = req.target;
        std::string query;
        const size_t qpos = req.target.find('?');
        if (qpos != std::string::npos) {
            path = req.target.substr(0, qpos);
            query = req.target.substr(qpos + 1);
        }

        if (req.method == "OPTIONS") {
            resp.status_code = 204;
            resp.status_text = "No Content";
            resp.content_type = "text/plain";
            return resp;
        }

        if (req.method == "GET" && path == "/health") {
            resp.body = "{\"status\":\"ok\"}";
            return resp;
        }

        if (req.method == "GET" && path == "/metrics") {
            if (query.find("format=json") != std::string::npos) {
                resp.content_type = "application/json";
                resp.body = format_json_metrics();
            } else {
                resp.content_type = "text/plain; version=0.0.4; charset=utf-8";
                resp.body = format_prometheus();
            }
            return resp;
        }

        // Auth guard for all /v1/* endpoints
        if (path.rfind("/v1/", 0) == 0 && !check_auth(req)) {
            {
                std::lock_guard<std::mutex> lk(metrics_mu);
                ++metrics_snap.requests_total;
                ++metrics_snap.requests_errors;
            }
            resp.status_code = 401;
            resp.status_text = "Unauthorized";
            resp.body = build_openai_error_json("Invalid API key", "authentication_error", "invalid_api_key");
            return resp;
        }

        if (req.method == "GET" && path == "/v1/models") {
            resp.body = "{\"object\":\"list\",\"data\":[{\"id\":" +
                        json_quote(cfg.served_model_name) +
                        ",\"object\":\"model\",\"created\":1735500000,\"owned_by\":\"XiaoLong\","
                        "\"max_model_len\":" + std::to_string(cfg.max_model_len) + "}]}";
            return resp;
        }

        if (req.method == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions")) {
            const bool is_chat = (path == "/v1/chat/completions");
            return handle_generation_request(req, is_chat, sse_sink);
        }

        resp.status_code = 404;
        resp.status_text = "Not Found";
        resp.body = build_openai_error_json("Not found: " + path, "invalid_request_error", "not_found");
        return resp;
    }

    RawHttpResponse handle_generation_request(
        const RawHttpRequest& req,
        bool is_chat,
        const std::function<bool(const std::string&)>& sse_sink)
    {
        RawHttpResponse resp;
        {
            std::lock_guard<std::mutex> lk(metrics_mu);
            ++metrics_snap.requests_total;
            ++metrics_snap.requests_in_flight;
        }
        struct InFlightGuard {
            std::mutex& mu;
            ServerMetricsSnapshot& snap;
            ~InFlightGuard() {
                std::lock_guard<std::mutex> lk(mu);
                if (snap.requests_in_flight > 0) --snap.requests_in_flight;
            }
        } inflight_guard{metrics_mu, metrics_snap};

        auto fail_resp = [&](int code, const char* text, const std::string& msg,
                             const std::string& etype, const std::string& ecode) -> RawHttpResponse {
            {
                std::lock_guard<std::mutex> lk(metrics_mu);
                ++metrics_snap.requests_errors;
            }
            RawHttpResponse r;
            r.status_code = code;
            r.status_text = text;
            r.body = build_openai_error_json(msg, etype, ecode);
            return r;
        };

        if (!tokenizer || !tokenizer->is_loaded()) {
            return fail_resp(503, "Service Unavailable", "Tokenizer not loaded", "server_error", "tokenizer_unavailable");
        }
        if (!backend_override && engine == nullptr) {
            return fail_resp(503, "Service Unavailable", "Inference backend not initialized", "server_error", "engine_unavailable");
        }

        json::Value root;
        std::string jerr;
        if (!json::parse_string_dom(req.body, root, &jerr) || !root.is_object()) {
            return fail_resp(400, "Bad Request", "Invalid JSON body: " + jerr, "invalid_request_error", "invalid_json");
        }

        CompletionRequestParams params;
        params.is_chat = is_chat;
        params.max_tokens = cfg.default_max_tokens;
        params.stop_token_ids = {tok::kEos, tok::kEot};

        if (const auto* v = root.get("max_tokens"); v && v->is_number()) {
            params.max_tokens = std::max(1, static_cast<int>(v->as_int(cfg.default_max_tokens)));
        }
        if (const auto* v = root.get("max_completion_tokens"); v && v->is_number()) {
            params.max_tokens = std::max(1, static_cast<int>(v->as_int(params.max_tokens)));
        }
        if (const auto* v = root.get("temperature"); v && v->is_number()) {
            params.temperature = static_cast<float>(v->as_double(0.0));
        }
        if (const auto* v = root.get("top_p"); v && v->is_number()) {
            params.top_p = static_cast<float>(v->as_double(1.0));
        }
        if (const auto* v = root.get("top_k"); v && v->is_number()) {
            params.top_k = static_cast<int>(v->as_int(-1));
        }
        if (const auto* v = root.get("seed"); v && v->is_number()) {
            params.seed = static_cast<uint64_t>(v->as_int(0));
        }
        if (const auto* v = root.get("stream"); v && v->is_bool()) {
            params.stream = v->b_val;
        }
        if (const auto* so = root.get("stream_options"); so && so->is_object()) {
            if (const auto* iu = so->get("include_usage"); iu && iu->is_bool()) {
                params.include_usage = iu->b_val;
            }
        }
        if (const auto* st = root.get("stop")) {
            if (st->is_string() && !st->s_val.empty()) {
                params.stop_strings.push_back(st->s_val);
            } else if (st->is_array()) {
                for (const auto& item : st->arr) {
                    if (item.is_string() && !item.s_val.empty()) {
                        params.stop_strings.push_back(item.s_val);
                    }
                }
            }
        }

        std::string req_model = cfg.served_model_name;
        if (const auto* mv = root.get("model"); mv && mv->is_string() && !mv->s_val.empty()) {
            req_model = mv->s_val;
        }

        if (is_chat) {
            const auto* msgs_v = root.get("messages");
            if (!msgs_v || !msgs_v->is_array() || msgs_v->arr.empty()) {
                return fail_resp(400, "Bad Request", "Missing or empty 'messages' array", "invalid_request_error", "missing_messages");
            }

            std::vector<ChatMessage> messages;
            messages.reserve(msgs_v->arr.size());
            for (const auto& mv : msgs_v->arr) {
                if (!mv.is_object()) continue;
                ChatMessage cm;
                if (const auto* r = mv.get("role"); r && r->is_string()) cm.role = r->s_val;
                cm.content = extract_message_content(mv.get("content"));
                if (const auto* rc = mv.get("reasoning_content"); rc && rc->is_string()) {
                    cm.reasoning_content = rc->s_val;
                } else if (const auto* rc2 = mv.get("reasoning"); rc2 && rc2->is_string()) {
                    cm.reasoning_content = rc2->s_val;
                }
                if (const auto* nm = mv.get("name"); nm && nm->is_string()) cm.name = nm->s_val;
                if (const auto* tid = mv.get("tool_call_id"); tid && tid->is_string()) cm.tool_call_id = tid->s_val;
                if (const auto* tcs = mv.get("tool_calls"); tcs && tcs->is_array()) {
                    for (const auto& tcv : tcs->arr) {
                        if (!tcv.is_object()) continue;
                        ToolCallSpec spec;
                        if (const auto* idv = tcv.get("id"); idv && idv->is_string()) spec.id = idv->s_val;
                        if (const auto* fn = tcv.get("function"); fn && fn->is_object()) {
                            if (const auto* fnm = fn->get("name"); fnm && fnm->is_string()) spec.name = fnm->s_val;
                            if (const auto* farg = fn->get("arguments")) {
                                spec.arguments_json = farg->is_string() ? farg->s_val : json_serialize(*farg);
                            }
                        }
                        if (!spec.name.empty()) cm.tool_calls.push_back(std::move(spec));
                    }
                }
                messages.push_back(std::move(cm));
            }

            std::vector<ToolFunctionDef> tools;
            if (const auto* tv = root.get("tools"); tv && tv->is_array()) {
                for (const auto& item : tv->arr) {
                    if (!item.is_object()) continue;
                    const json::Value* fn = item.get("function");
                    if (!fn || !fn->is_object()) fn = &item;
                    ToolFunctionDef def;
                    if (const auto* nm = fn->get("name"); nm && nm->is_string()) def.name = nm->s_val;
                    if (const auto* ds = fn->get("description"); ds && ds->is_string()) def.description = ds->s_val;
                    if (const auto* pm = fn->get("parameters")) {
                        def.parameters_json = pm->is_string() ? pm->s_val : json_serialize(*pm);
                    }
                    if (!def.name.empty()) tools.push_back(std::move(def));
                }
            }

            // Resolve & auto-normalize reasoning_effort from top-level OR chat_template_kwargs
            // (zero HTTP 400 on OpenAI "none"/"off"/"low"/"medium"/"high"/"xhigh"!)
            std::string raw_effort;
            bool has_en_think = false;
            bool en_think = true;

            if (const auto* ctk = root.get("chat_template_kwargs"); ctk && ctk->is_object()) {
                if (const auto* re = ctk->get("reasoning_effort"); re && re->is_string()) {
                    raw_effort = re->s_val;
                }
                if (const auto* et = ctk->get("enable_thinking"); et && et->is_bool()) {
                    has_en_think = true;
                    en_think = et->b_val;
                }
            }
            if (const auto* re = root.get("reasoning_effort"); re && re->is_string()) {
                raw_effort = re->s_val;
            }
            if (const auto* et = root.get("enable_thinking"); et && et->is_bool()) {
                has_en_think = true;
                en_think = et->b_val;
            }
            if (raw_effort.empty() && !has_en_think) {
                raw_effort = cfg.default_reasoning_effort;
            }

            const std::string norm_effort = normalize_hy_v4_reasoning_effort(raw_effort, has_en_think, en_think);
            ChatTemplateOptions topts;
            topts.reasoning_effort = norm_effort;
            topts.has_enable_thinking = has_en_think;
            topts.enable_thinking = en_think;
            topts.add_generation_prompt = true;

            params.start_in_thinking = (norm_effort == "high");
            params.prompt_tokens = tokenizer->apply_chat_template_and_encode(messages, tools, topts);
        } else {
            const auto* pv = root.get("prompt");
            if (!pv) {
                return fail_resp(400, "Bad Request", "Missing 'prompt' field", "invalid_request_error", "missing_prompt");
            }
            if (pv->is_string()) {
                params.prompt_tokens = tokenizer->encode(pv->s_val, /*add_special=*/false, /*parse_special=*/true);
            } else if (pv->is_array() && !pv->arr.empty()) {
                if (pv->arr[0].is_int()) {
                    for (const auto& iv : pv->arr) {
                        if (iv.is_number()) params.prompt_tokens.push_back(static_cast<int32_t>(iv.as_int()));
                    }
                } else if (pv->arr[0].is_string()) {
                    params.prompt_tokens = tokenizer->encode(pv->arr[0].s_val, false, true);
                }
            }
            if (params.prompt_tokens.empty()) {
                return fail_resp(400, "Bad Request", "Empty prompt", "invalid_request_error", "empty_prompt");
            }
            params.start_in_thinking = false;
        }

        const uint64_t rid = req_id_seq.fetch_add(1);
        const std::string comp_id = (is_chat ? "chatcmpl-hy41-" : "cmpl-hy41-") + std::to_string(rid);
        const int64_t created = unix_timestamp_sec();

        Hy41Tokenizer::StreamDecoderState dec_state;
        HyV4StreamParser parser(params.start_in_thinking);
        HyV4RepetitionGuard rep_guard(cfg.repetition_window_chars,
                                      cfg.repetition_min_period_chars,
                                      cfg.repetition_max_repeats);

        std::string raw_emitted;
        int emitted_tokens = 0;
        bool stopped_by_string = false;
        bool stopped_by_rep = false;
        bool client_aborted = false;
        bool sent_role_chunk = false;

        auto emit_sse_chunk = [&](const std::string& frame) -> bool {
            if (!params.stream) return true;
            if (sse_sink) {
                if (!sse_sink(frame)) {
                    client_aborted = true;
                    return false;
                }
            } else {
                resp.body += frame;
            }
            return true;
        };

        auto emit_chat_delta = [&](const StreamParseDelta& d) -> bool {
            if (!params.stream) return true;
            if (!sent_role_chunk) {
                sent_role_chunk = true;
                if (!emit_sse_chunk(format_chat_sse_chunk(
                        comp_id, created, req_model, "{\"role\":\"assistant\"}", "null"))) {
                    return false;
                }
            }
            if (!d.reasoning_delta.empty()) {
                const std::string q = json_quote(d.reasoning_delta);
                if (!emit_sse_chunk(format_chat_sse_chunk(
                        comp_id, created, req_model,
                        "{\"reasoning_content\":" + q + ",\"reasoning\":" + q + "}", "null"))) {
                    return false;
                }
            }
            if (!d.content_delta.empty()) {
                if (!emit_sse_chunk(format_chat_sse_chunk(
                        comp_id, created, req_model,
                        "{\"content\":" + json_quote(d.content_delta) + "}", "null"))) {
                    return false;
                }
            }
            if (!d.new_tool_calls.empty()) {
                if (!emit_sse_chunk(format_chat_sse_chunk(
                        comp_id, created, req_model,
                        "{\"tool_calls\":" + format_tool_calls_array_json(d.new_tool_calls, /*include_index=*/true) + "}",
                        "null"))) {
                    return false;
                }
            }
            return true;
        };

        ServerTokenEmitFn on_token = [&](int32_t token_id) -> bool {
            // Stop token IDs terminate cleanly without emitting markup
            for (int32_t sid : params.stop_token_ids) {
                if (token_id == sid) return false;
            }
            ++emitted_tokens;

            std::string piece = tokenizer->decode_piece(token_id, &dec_state, /*skip_special=*/false);
            if (!params.stop_strings.empty() && !piece.empty()) {
                const size_t prev_len = raw_emitted.size();
                raw_emitted += piece;
                size_t cut = std::string::npos;
                if (contains_stop_string(raw_emitted, params.stop_strings, &cut)) {
                    stopped_by_string = true;
                    std::string tail_keep = (cut > prev_len) ? raw_emitted.substr(prev_len, cut - prev_len) : "";
                    if (!tail_keep.empty()) {
                        if (is_chat) {
                            auto d = parser.feed(tail_keep);
                            (void)emit_chat_delta(d);
                        } else if (params.stream) {
                            (void)emit_sse_chunk(format_text_sse_chunk(comp_id, created, req_model, tail_keep, "null"));
                        }
                    }
                    raw_emitted.resize(cut);
                    return false;
                }
            } else {
                raw_emitted += piece;
            }

            if (is_chat) {
                if (!piece.empty()) {
                    StreamParseDelta d = parser.feed(piece);
                    if (!emit_chat_delta(d)) return false;
                }
            } else if (params.stream && !piece.empty()) {
                if (!emit_sse_chunk(format_text_sse_chunk(comp_id, created, req_model, piece, "null"))) {
                    return false;
                }
            }

            if (cfg.enable_repetition_guard) {
                if (rep_guard.observe_token(token_id) ||
                    (!piece.empty() && rep_guard.observe_text(piece))) {
                    stopped_by_rep = true;
                    return false;
                }
            }
            return emitted_tokens < params.max_tokens;
        };

        CompletionResultStats stats;
        stats.prompt_tokens = static_cast<int>(params.prompt_tokens.size());
        int brc = 0;
        {
            std::lock_guard<std::mutex> glk(gen_mu);
            brc = run_backend(params, on_token, &stats);
        }

        if (brc != 0 && !client_aborted) {
            return fail_resp(500, "Internal Server Error", "Generation backend failed", "server_error", "generation_failed");
        }

        // Flush incremental UTF-8 tail & stream parser tail
        const std::string utf8_tail = tokenizer->flush_stream_decoder(&dec_state);
        if (!utf8_tail.empty() && !stopped_by_string) {
            raw_emitted += utf8_tail;
            if (is_chat) {
                auto d = parser.feed(utf8_tail);
                (void)emit_chat_delta(d);
            } else if (params.stream) {
                (void)emit_sse_chunk(format_text_sse_chunk(comp_id, created, req_model, utf8_tail, "null"));
            }
        }
        if (is_chat) {
            auto d_end = parser.finish();
            (void)emit_chat_delta(d_end);
        }

        if (stats.completion_tokens == 0 && emitted_tokens > 0) {
            stats.completion_tokens = emitted_tokens;
        }
        std::string finish_reason = "stop";
        if (is_chat && parser.has_tool_calls()) {
            finish_reason = "tool_calls";
        } else if (!stopped_by_string && !stopped_by_rep && emitted_tokens >= params.max_tokens) {
            finish_reason = "length";
        }

        // Update server metrics
        {
            std::lock_guard<std::mutex> lk(metrics_mu);
            const int uncached_prompt = std::max(0, stats.prompt_tokens - stats.cached_prompt_tokens);
            metrics_snap.prefill_tokens_total += static_cast<uint64_t>(uncached_prompt);
            metrics_snap.decode_tokens_total += static_cast<uint64_t>(stats.completion_tokens);
            metrics_snap.dfly_rounds_total += static_cast<uint64_t>(stats.draft_rounds);
            metrics_snap.dfly_drafted_tokens += static_cast<uint64_t>(stats.drafted_tokens);
            metrics_snap.dfly_accepted_tokens += static_cast<uint64_t>(stats.accepted_tokens);
            if (stopped_by_rep) ++metrics_snap.repetition_guard_trips;
        }

        const std::string usage_json = format_usage_json(
            stats.prompt_tokens, stats.cached_prompt_tokens, stats.completion_tokens);

        if (params.stream) {
            resp.is_sse = true;
            resp.content_type = "text/event-stream";
            if (!client_aborted) {
                if (is_chat) {
                    if (!sent_role_chunk) {
                        (void)emit_sse_chunk(format_chat_sse_chunk(
                            comp_id, created, req_model, "{\"role\":\"assistant\"}", "null"));
                    }
                    (void)emit_sse_chunk(format_chat_sse_chunk(
                        comp_id, created, req_model, "{}", json_quote(finish_reason),
                        params.include_usage ? usage_json : ""));
                } else {
                    (void)emit_sse_chunk(format_text_sse_chunk(
                        comp_id, created, req_model, "", json_quote(finish_reason),
                        params.include_usage ? usage_json : ""));
                }
                (void)emit_sse_chunk("data: [DONE]\n\n");
            }
            return resp;
        }

        // Non-streaming JSON response
        if (is_chat) {
            std::string msg = "{\"role\":\"assistant\"";
            if (!parser.full_reasoning().empty()) {
                const std::string rq = json_quote(parser.full_reasoning());
                msg += ",\"reasoning_content\":" + rq + ",\"reasoning\":" + rq;
            }
            if (parser.full_content().empty() && parser.has_tool_calls()) {
                msg += ",\"content\":null";
            } else {
                msg += ",\"content\":" + json_quote(parser.full_content());
            }
            if (parser.has_tool_calls()) {
                msg += ",\"tool_calls\":" + format_tool_calls_array_json(parser.all_tool_calls(), /*include_index=*/false);
            }
            msg.push_back('}');

            resp.body = "{\"id\":" + json_quote(comp_id) +
                        ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                        ",\"model\":" + json_quote(req_model) +
                        ",\"choices\":[{\"index\":0,\"message\":" + msg +
                        ",\"finish_reason\":" + json_quote(finish_reason) + "}],\"usage\":" +
                        usage_json + "}";
        } else {
            resp.body = "{\"id\":" + json_quote(comp_id) +
                        ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                        ",\"model\":" + json_quote(req_model) +
                        ",\"choices\":[{\"index\":0,\"text\":" + json_quote(raw_emitted) +
                        ",\"logprobs\":null,\"finish_reason\":" + json_quote(finish_reason) +
                        "}],\"usage\":" + usage_json + "}";
        }
        return resp;
    }

    void handle_client_socket(int cfd) {
#ifdef SO_NOSIGPIPE
        int one = 1;
        ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        // Read HTTP request header + body
        std::string raw;
        raw.reserve(4096);
        char buf[4096];
        size_t header_end = std::string::npos;

        while (header_end == std::string::npos) {
            ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                ::close(cfd);
                return;
            }
            if (n == 0) {
                ::close(cfd);
                return;
            }
            raw.append(buf, static_cast<size_t>(n));
            if (raw.size() > 65536 && raw.find("\r\n\r\n") == std::string::npos) {
                std::string r431 = "HTTP/1.1 431 Request Header Fields Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                (void)send_all(cfd, r431);
                ::close(cfd);
                return;
            }
            header_end = raw.find("\r\n\r\n");
        }

        const std::string header_part = raw.substr(0, header_end);
        std::string body_part = raw.substr(header_end + 4);

        RawHttpRequest req;
        std::istringstream hss(header_part);
        std::string req_line;
        if (!std::getline(hss, req_line)) {
            ::close(cfd);
            return;
        }
        if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();
        {
            std::istringstream rls(req_line);
            std::string version;
            rls >> req.method >> req.target >> version;
        }

        std::string line;
        while (std::getline(hss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string k = to_lower_ascii(trim_ascii(line.substr(0, colon)));
            std::string v = trim_ascii(line.substr(colon + 1));
            req.headers[std::move(k)] = std::move(v);
        }

        bool is_chunked = false;
        if (auto it = req.headers.find("transfer-encoding"); it != req.headers.end()) {
            if (to_lower_ascii(it->second).find("chunked") != std::string::npos) {
                is_chunked = true;
            }
        }

        size_t content_len = 0;
        if (!is_chunked) {
            if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
                content_len = static_cast<size_t>(std::strtoull(it->second.c_str(), nullptr, 10));
            }
            if (content_len > cfg.max_request_bytes) {
                const std::string err_body = build_openai_error_json(
                    "Request exceeds max_request_bytes", "invalid_request_error", "payload_too_large");
                std::string hdr = "HTTP/1.1 413 Payload Too Large\r\nContent-Type: application/json\r\nContent-Length: " +
                                  std::to_string(err_body.size()) + "\r\nConnection: close\r\n\r\n";
                (void)send_all(cfd, hdr);
                (void)send_all(cfd, err_body);
                ::close(cfd);
                return;
            }
            while (body_part.size() < content_len) {
                ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    ::close(cfd);
                    return;
                }
                if (n == 0) break;
                body_part.append(buf, static_cast<size_t>(n));
            }
            if (body_part.size() > content_len) body_part.resize(content_len);
            req.body = std::move(body_part);
        } else {
            while (body_part.find("0\r\n\r\n") == std::string::npos) {
                if (body_part.size() > cfg.max_request_bytes) {
                    ::close(cfd);
                    return;
                }
                ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
                if (n <= 0) {
                    if (n < 0 && errno == EINTR) continue;
                    break;
                }
                body_part.append(buf, static_cast<size_t>(n));
            }
            std::string decoded;
            if (!decode_chunked_body(body_part, decoded, cfg.max_request_bytes)) {
                const std::string err_body = build_openai_error_json(
                    "Malformed chunked body", "invalid_request_error", "bad_chunked_encoding");
                std::string hdr = "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: " +
                                  std::to_string(err_body.size()) + "\r\nConnection: close\r\n\r\n";
                (void)send_all(cfd, hdr);
                (void)send_all(cfd, err_body);
                ::close(cfd);
                return;
            }
            req.body = std::move(decoded);
        }

        // Live SSE streaming sink: writes HTTP/1.1 SSE headers right before first chunk!
        bool sse_headers_sent = false;
        auto live_sse_sink = [&](const std::string& chunk) -> bool {
            if (!sse_headers_sent) {
                sse_headers_sent = true;
                const std::string sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "X-Accel-Buffering: no\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
                if (!send_all(cfd, sse_hdr)) return false;
            }
            return send_all(cfd, chunk);
        };

        RawHttpResponse resp = dispatch(req, live_sse_sink);
        if (!sse_headers_sent) {
            std::string hdr = "HTTP/1.1 " + std::to_string(resp.status_code) + " " +
                              resp.status_text + "\r\n" +
                              "Content-Type: " + resp.content_type + "\r\n" +
                              "Content-Length: " + std::to_string(resp.body.size()) + "\r\n" +
                              "Access-Control-Allow-Origin: *\r\n" +
                              "Connection: close\r\n\r\n";
            (void)send_all(cfd, hdr);
            if (!resp.body.empty()) (void)send_all(cfd, resp.body);
        }

        ::close(cfd);
    }

    int serve_forever() {
        if (stop_requested.load()) return 0;
        if (!running.load()) {
            int rc = start();
            if (rc != 0) return rc;
        }
        in_serve_loop.store(true);
        if (stop_requested.load()) {
            in_serve_loop.store(false);
            return 0;
        }
        while (running.load()) {
            int lfd = listen_fd.load();
            if (lfd < 0) break;

            pollfd pfds[2]{};
            nfds_t nfds = 1;
            pfds[0].fd = lfd;
            pfds[0].events = POLLIN;
            if (wake_pipe[0] >= 0) {
                pfds[1].fd = wake_pipe[0];
                pfds[1].events = POLLIN;
                nfds = 2;
            }

            int pr = ::poll(pfds, nfds, 100);
            if (!running.load()) break;
            if (pr < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (pr == 0) continue;
            if (nfds == 2 && (pfds[1].revents & POLLIN) != 0) {
                char drain[16];
                while (::read(wake_pipe[0], drain, sizeof(drain)) > 0) {}
                if (!running.load()) break;
            }
            if ((pfds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) break;
            if ((pfds[0].revents & POLLIN) == 0) continue;

            for (;;) {
                if (!running.load()) break;
                sockaddr_in cli{};
                socklen_t clen = sizeof(cli);
                int cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&cli), &clen);
                if (cfd < 0) {
                    if (errno == EINTR) continue;
                    // EAGAIN/EWOULDBLOCK on non-blocking listen socket -> return to poll()
                    break;
                }
                // Ensure accepted client socket is blocking for clean recv/send loops
                int cfl = ::fcntl(cfd, F_GETFL, 0);
                if (cfl >= 0 && (cfl & O_NONBLOCK) != 0) {
                    (void)::fcntl(cfd, F_SETFL, cfl & ~O_NONBLOCK);
                }
                handle_client_socket(cfd);
            }
        }
        in_serve_loop.store(false);
        int fd = listen_fd.exchange(-1);
        if (fd >= 0) {
            ::shutdown(fd, SHUT_RDWR);
            ::close(fd);
        }
        return 0;
    }
};

Hy41HttpServer::Hy41HttpServer(const ServerConfig& cfg,
                               const Hy41Tokenizer* tokenizer,
                               Hy41Engine* engine)
    : impl_(std::make_unique<Impl>(cfg, tokenizer, engine)) {}

Hy41HttpServer::~Hy41HttpServer() = default;

void Hy41HttpServer::set_backend_override(ServerBackendFn fn) {
    impl_->backend_override = std::move(fn);
}

void Hy41HttpServer::set_prefix_cache_stats_provider(std::function<PrefixCacheStats()> fn) {
    impl_->prefix_stats_provider = std::move(fn);
}

int Hy41HttpServer::start() {
    return impl_->start();
}

int Hy41HttpServer::serve_forever() {
    return impl_->serve_forever();
}

void Hy41HttpServer::stop() {
    impl_->stop();
}

int Hy41HttpServer::bound_port() const {
    return impl_->bound_port.load();
}

bool Hy41HttpServer::is_running() const {
    return impl_->running.load();
}

const ServerConfig& Hy41HttpServer::config() const {
    return impl_->cfg;
}

ServerMetricsSnapshot Hy41HttpServer::metrics() const {
    return impl_->snapshot_metrics();
}

std::string Hy41HttpServer::format_metrics_prometheus() const {
    return impl_->format_prometheus();
}

std::string Hy41HttpServer::format_metrics_json() const {
    return impl_->format_json_metrics();
}

Hy41HttpServer::RawHttpResponse Hy41HttpServer::handle_request_sync(const RawHttpRequest& req) {
    return impl_->dispatch(req, nullptr);
}

} // namespace hy41
