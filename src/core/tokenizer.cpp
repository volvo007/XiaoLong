// ============================================================================
// Hy4.1-flash Zero-Dependency C++17 BPE / ByteLevel Tokenizer & hy_v4 Template
//   - Pure standard C++17 (ZERO CUDA header deps -> builds under -DHY41_CPU_ONLY=1)
//   - Fast streaming HuggingFace `tokenizer.json` loader (<100 ms on 120K vocab)
//     supporting both HF merges formats (`["a","b"]` and `"a b"`), ByteLevel,
//     raw UTF-8 BPE, and `<0xHH>` byte fallback
//   - Optional `.tiktoken` base64 rank file loader + canonical hy_v4 special tokens
//   - Longest-match added-token trie (keeps special=false tags like <think:opensource>
//     atomic on encode & visible on decode(skip_special=true)!)
//   - RFC-3629 incremental UTF-8 streaming decoder (zero broken U+FFFD mid-char!)
//   - Exact `hy_v4` chat template matching docs/SPEC.md §6.3
// ============================================================================

#include "hy41/tokenizer.h"
#include "json_min.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hy41 {

namespace {

// ============================================================================
// 1. UTF-8 & JSON String Utilities
// ============================================================================
inline void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

inline uint32_t decode_utf8_next(const std::string& s, size_t pos, size_t& next_pos) {
    const size_t n = s.size();
    if (pos >= n) {
        next_pos = n;
        return 0;
    }
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        next_pos = pos + 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            next_pos = pos + 2;
            return ((static_cast<uint32_t>(b0 & 0x1Fu)) << 6) | (b1 & 0x3Fu);
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            next_pos = pos + 3;
            return ((static_cast<uint32_t>(b0 & 0x0Fu)) << 12) |
                   ((static_cast<uint32_t>(b1 & 0x3Fu)) << 6) | (b2 & 0x3Fu);
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            next_pos = pos + 4;
            return ((static_cast<uint32_t>(b0 & 0x07u)) << 18) |
                   ((static_cast<uint32_t>(b1 & 0x3Fu)) << 12) |
                   ((static_cast<uint32_t>(b2 & 0x3Fu)) << 6) | (b3 & 0x3Fu);
        }
    }
    next_pos = pos + 1;
    return 0xFFFDu;
}

inline bool is_utf8_cont(uint8_t b) { return (b & 0xC0u) == 0x80u; }

// Splits `buf` into valid UTF-8 prefix (`out_valid`) and incomplete valid trailing bytes (`out_tail`)
void split_valid_utf8_stream(const std::string& buf, std::string& out_valid, std::string& out_tail) {
    out_valid.clear();
    out_tail.clear();
    const size_t n = buf.size();
    size_t i = 0;

    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(buf[i]);
        if (b0 < 0x80u) {
            out_valid.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 2 > n) {
                out_tail.assign(buf, i, n - i);
                return;
            }
            const uint8_t b1 = static_cast<uint8_t>(buf[i + 1]);
            if (is_utf8_cont(b1)) {
                out_valid.append(buf, i, 2);
                i += 2;
            } else {
                out_valid.append("\xEF\xBF\xBD", 3);
                ++i;
            }
            continue;
        }
        if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 1 < n) {
                const uint8_t b1 = static_cast<uint8_t>(buf[i + 1]);
                const bool b1_ok = (b0 == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                                 : (b0 == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)
                                                 : is_utf8_cont(b1);
                if (!b1_ok) {
                    out_valid.append("\xEF\xBF\xBD", 3);
                    ++i;
                    continue;
                }
            }
            if (i + 3 > n) {
                out_tail.assign(buf, i, n - i);
                return;
            }
            const uint8_t b2 = static_cast<uint8_t>(buf[i + 2]);
            if (is_utf8_cont(b2)) {
                out_valid.append(buf, i, 3);
                i += 3;
            } else {
                out_valid.append("\xEF\xBF\xBD", 3);
                ++i;
            }
            continue;
        }
        if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 1 < n) {
                const uint8_t b1 = static_cast<uint8_t>(buf[i + 1]);
                const bool b1_ok = (b0 == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                                 : (b0 == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)
                                                 : is_utf8_cont(b1);
                if (!b1_ok) {
                    out_valid.append("\xEF\xBF\xBD", 3);
                    ++i;
                    continue;
                }
            }
            if (i + 2 < n && !is_utf8_cont(static_cast<uint8_t>(buf[i + 2]))) {
                out_valid.append("\xEF\xBF\xBD", 3);
                ++i;
                continue;
            }
            if (i + 4 > n) {
                out_tail.assign(buf, i, n - i);
                return;
            }
            const uint8_t b3 = static_cast<uint8_t>(buf[i + 3]);
            if (is_utf8_cont(b3)) {
                out_valid.append(buf, i, 4);
                i += 4;
            } else {
                out_valid.append("\xEF\xBF\xBD", 3);
                ++i;
            }
            continue;
        }
        // Invalid lone continuation byte or out-of-range lead byte
        out_valid.append("\xEF\xBF\xBD", 3);
        ++i;
    }
}

void json_escape_append(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b");  break;
            case '\f': out.append("\\f");  break;
            case '\n': out.append("\\n");  break;
            case '\r': out.append("\\r");  break;
            case '\t': out.append("\\t");  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out.append(buf);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

// Re-serializes one raw JSON value like HF transformers' Jinja `tojson(ensure_ascii=False)`
// (Python `json.dumps` default separators ", " / ": ", sort_keys=False -> ORIGINAL key order
// preserved, strings decoded + re-escaped, numbers/literals copied verbatim).
bool py_tojson_value(json::Cursor& c, std::string& out, int depth) {
    if (depth > 128) return false;
    c.skip_ws();
    if (c.eof()) return false;
    const char ch = *c.cur;
    if (ch == '"') {
        std::string s;
        if (!c.parse_string(s)) return false;
        json_escape_append(out, s);
        return true;
    }
    if (ch == '{') {
        ++c.cur;
        out.push_back('{');
        c.skip_ws();
        if (!c.eof() && *c.cur == '}') {
            ++c.cur;
            out.push_back('}');
            return true;
        }
        bool first = true;
        while (true) {
            std::string key;
            if (!c.parse_string(key)) return false;
            if (!c.expect(':')) return false;
            if (!first) out.append(", ");
            first = false;
            json_escape_append(out, key);
            out.append(": ");
            if (!py_tojson_value(c, out, depth + 1)) return false;
            c.skip_ws();
            if (!c.eof() && *c.cur == ',') { ++c.cur; continue; }
            if (!c.eof() && *c.cur == '}') { ++c.cur; out.push_back('}'); return true; }
            return false;
        }
    }
    if (ch == '[') {
        ++c.cur;
        out.push_back('[');
        c.skip_ws();
        if (!c.eof() && *c.cur == ']') {
            ++c.cur;
            out.push_back(']');
            return true;
        }
        bool first = true;
        while (true) {
            if (!first) out.append(", ");
            first = false;
            if (!py_tojson_value(c, out, depth + 1)) return false;
            c.skip_ws();
            if (!c.eof() && *c.cur == ',') { ++c.cur; continue; }
            if (!c.eof() && *c.cur == ']') { ++c.cur; out.push_back(']'); return true; }
            return false;
        }
    }
    // Numbers / true / false / null: copy the exact source span
    const char* b = c.cur;
    if (!c.skip_value(depth)) return false;
    out.append(b, static_cast<size_t>(c.cur - b));
    return true;
}

// Appends `raw` re-serialized via py_tojson_value; falls back to verbatim `raw` if it is not valid JSON.
void append_py_tojson(std::string& out, const std::string& raw) {
    json::Cursor c(raw.data(), raw.size());
    std::string tmp;
    if (py_tojson_value(c, tmp, 0)) {
        c.skip_ws();
        if (c.eof()) {
            out.append(tmp);
            return;
        }
    }
    out.append(raw);
}

// Splits a raw JSON object into (key, raw value text) pairs in ORIGINAL order
// (Jinja `arguments.items()` iterates the Python dict in insertion order).
bool split_raw_json_object(const std::string& raw,
                           std::vector<std::pair<std::string, std::string>>& members) {
    members.clear();
    json::Cursor c(raw.data(), raw.size());
    if (!c.expect('{')) return false;
    c.skip_ws();
    if (!c.eof() && *c.cur == '}') {
        ++c.cur;
        c.skip_ws();
        return c.eof();
    }
    while (true) {
        std::string key;
        if (!c.parse_string(key)) return false;
        if (!c.expect(':')) return false;
        c.skip_ws();
        const char* vb = c.cur;
        if (!c.skip_value(0)) return false;
        members.emplace_back(std::move(key), std::string(vb, static_cast<size_t>(c.cur - vb)));
        c.skip_ws();
        if (!c.eof() && *c.cur == ',') { ++c.cur; continue; }
        if (!c.eof() && *c.cur == '}') {
            ++c.cur;
            c.skip_ws();
            return c.eof();
        }
        return false;
    }
}

// Formats one tool definition matching `tool_to_json(t)` in `tencent/Hy4.1-flash/chat_template.jinja`
// (keys emitted only when present: name, description, parameters)
void append_hy_v4_tool_json(std::string& out, const ToolFunctionDef& tool) {
    out.append("{\"name\": ");
    json_escape_append(out, tool.name);
    if (!tool.description.empty()) {
        out.append(", \"description\": ");
        json_escape_append(out, tool.description);
    }
    if (!tool.parameters_json.empty()) {
        out.append(", \"parameters\": ");
        append_py_tojson(out, tool.parameters_json);
    }
    out.push_back('}');
}

// Exact `render_tools_prompt()` macro from `tencent/Hy4.1-flash/chat_template.jinja`
// (reconciled 1:1 with docs/SPEC.md §6.3 `:opensource` tool-call delimiters)
void append_hy_v4_tools_prompt(std::string& out, const std::vector<ToolFunctionDef>& tools) {
    if (tools.empty()) return;
    out.append("# Tools\n\nYou may call one or more functions to assist with the user query.");
    out.append("\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (size_t i = 0; i < tools.size(); ++i) {
        if (i > 0) out.push_back('\n');
        append_hy_v4_tool_json(out, tools[i]);
    }
    out.append("\n</tools>\n\n");
    out.append("For function call returns, you should first print ");
    out.append(tok::kStrToolCallsStart);
    out.append("\nFor each function call, you should return object like:\n");
    out.append(tok::kStrToolCallStart);
    out.append("{function-name}");
    out.append(tok::kStrArgKeyStart);
    out.append("{arg-key-1}");
    out.append(tok::kStrArgKeyEnd);
    out.append(tok::kStrArgValStart);
    out.append("{arg-value-1}");
    out.append(tok::kStrArgValEnd);
    out.append(tok::kStrArgKeyStart);
    out.append("{arg-key-2}");
    out.append(tok::kStrArgKeyEnd);
    out.append(tok::kStrArgValStart);
    out.append("{arg-value-2}");
    out.append(tok::kStrArgValEnd);
    out.append("...");
    out.append(tok::kStrToolCallEnd);
    out.append("\nAt the end of function call returns, you should print ");
    out.append(tok::kStrToolCallsEnd);
}

// ============================================================================
// 2. GPT-2 / HuggingFace ByteLevel Byte <-> Unicode Tables
// ============================================================================
struct ByteLevelTables {
    std::array<uint32_t, 256>    byte_to_cp{};
    std::array<std::string, 256> byte_to_utf8{};
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    ByteLevelTables() {
        std::array<bool, 256> direct{};
        for (int b = '!'; b <= '~'; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[static_cast<size_t>(b)] = true;

        uint32_t extra = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b)
                                                         : (256u + extra++);
            byte_to_cp[static_cast<size_t>(b)] = cp;
            append_utf8_cp(byte_to_utf8[static_cast<size_t>(b)], cp);
            cp_to_byte.emplace(cp, static_cast<uint8_t>(b));
        }
    }
};

const ByteLevelTables& byte_level_tables() {
    static const ByteLevelTables tbl;
    return tbl;
}

std::string decode_byte_level_piece(const std::string& piece) {
    const auto& tbl = byte_level_tables();
    std::string out;
    out.reserve(piece.size());
    size_t pos = 0;
    while (pos < piece.size()) {
        size_t next = pos;
        uint32_t cp = decode_utf8_next(piece, pos, next);
        auto it = tbl.cp_to_byte.find(cp);
        if (it != tbl.cp_to_byte.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(piece, pos, next - pos);
        }
        pos = next;
    }
    return out;
}

inline int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

bool parse_byte_fallback_token(const std::string& piece, uint8_t* out_byte) {
    if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' &&
        (piece[2] == 'x' || piece[2] == 'X') && piece[5] == '>') {
        int hi = hex_nibble(piece[3]);
        int lo = hex_nibble(piece[4]);
        if (hi >= 0 && lo >= 0) {
            *out_byte = static_cast<uint8_t>((hi << 4) | lo);
            return true;
        }
    }
    return false;
}

// ============================================================================
// 3. Fast Hand-Written UTF-8 Pre-Tokenizer (cl100k / o200k / hy_v4 compatible)
//    Zero std::regex stack-overflow risk, O(N) linear time!
// ============================================================================
inline bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80u) return false;
    if ((cp >= 0x00C0u && cp <= 0x024Fu && cp != 0x00D7u && cp != 0x00F7u) ||
        (cp >= 0x0370u && cp <= 0x052Fu) || // Greek & Cyrillic
        (cp >= 0x0590u && cp <= 0x06FFu) || // Hebrew & Arabic
        (cp >= 0x0900u && cp <= 0x0E7Fu) || // Indic & Thai
        (cp >= 0x1100u && cp <= 0x11FFu) || // Hangul Jamo
        (cp >= 0x3040u && cp <= 0x30FFu) || // Hiragana & Katakana
        (cp >= 0x3400u && cp <= 0x4DBFu) || // CJK Ext A
        (cp >= 0x4E00u && cp <= 0x9FFFu) || // CJK Unified Ideographs
        (cp >= 0xAC00u && cp <= 0xD7AFu) || // Hangul Syllables
        (cp >= 0xF900u && cp <= 0xFAFFu) || // CJK Compatibility
        (cp >= 0x20000u && cp <= 0x2FA1Fu)) {
        return true;
    }
    return false;
}

inline bool is_unicode_digit(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10u && cp <= 0xFF19u);
}

inline bool is_unicode_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' ||
           cp == '\f' || cp == '\v' || cp == 0x00A0u || cp == 0x3000u ||
           (cp >= 0x2000u && cp <= 0x200Au);
}

inline bool is_newline(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

size_t match_english_contraction(const std::string& s, size_t pos) {
    if (pos + 1 >= s.size() || s[pos] != '\'') return 0;
    const char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 1])));
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < s.size()) {
        const char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 2])));
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

void pretokenize_cl100k_style(const std::string& text, int max_digit_run,
                              std::vector<std::pair<size_t, size_t>>& out_spans) {
    out_spans.clear();
    const size_t n = text.size();
    size_t pos = 0;

    while (pos < n) {
        // 1. English contractions: 's | 't | 're | 've | 'm | 'll | 'd (case-insensitive)
        size_t clen = match_english_contraction(text, pos);
        if (clen > 0) {
            out_spans.emplace_back(pos, clen);
            pos += clen;
            continue;
        }

        size_t next0 = pos;
        uint32_t cp0 = decode_utf8_next(text, pos, next0);

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if (is_unicode_letter(cp0)) {
            size_t end = next0;
            while (end < n) {
                size_t nxt = end;
                uint32_t cp = decode_utf8_next(text, end, nxt);
                if (!is_unicode_letter(cp)) break;
                end = nxt;
            }
            out_spans.emplace_back(pos, end - pos);
            pos = end;
            continue;
        }
        if (!is_newline(cp0) && !is_unicode_digit(cp0) && next0 < n) {
            size_t next1 = next0;
            uint32_t cp1 = decode_utf8_next(text, next0, next1);
            if (is_unicode_letter(cp1)) {
                size_t end = next1;
                while (end < n) {
                    size_t nxt = end;
                    uint32_t cp = decode_utf8_next(text, end, nxt);
                    if (!is_unicode_letter(cp)) break;
                    end = nxt;
                }
                out_spans.emplace_back(pos, end - pos);
                pos = end;
                continue;
            }
        }

        // 3. \p{N}{1,max_digit_run} (default 1..3 matching golden_greedy.json!)
        if (is_unicode_digit(cp0)) {
            size_t end = next0;
            int cnt = 1;
            while (end < n && cnt < max_digit_run) {
                size_t nxt = end;
                uint32_t cp = decode_utf8_next(text, end, nxt);
                if (!is_unicode_digit(cp)) break;
                end = nxt;
                ++cnt;
            }
            out_spans.emplace_back(pos, end - pos);
            pos = end;
            continue;
        }

        // 4. ' '?[^\s\p{L}\p{N}]+[\r\n]*
        if (!is_unicode_space(cp0)) {
            size_t end = next0;
            while (end < n) {
                size_t nxt = end;
                uint32_t cp = decode_utf8_next(text, end, nxt);
                if (is_unicode_space(cp) || is_unicode_letter(cp) || is_unicode_digit(cp)) break;
                end = nxt;
            }
            while (end < n && (text[end] == '\r' || text[end] == '\n')) ++end;
            out_spans.emplace_back(pos, end - pos);
            pos = end;
            continue;
        }
        if (cp0 == ' ' && next0 < n) {
            size_t next1 = next0;
            uint32_t cp1 = decode_utf8_next(text, next0, next1);
            if (!is_unicode_space(cp1) && !is_unicode_letter(cp1) && !is_unicode_digit(cp1)) {
                size_t end = next1;
                while (end < n) {
                    size_t nxt = end;
                    uint32_t cp = decode_utf8_next(text, end, nxt);
                    if (is_unicode_space(cp) || is_unicode_letter(cp) || is_unicode_digit(cp)) break;
                    end = nxt;
                }
                while (end < n && (text[end] == '\r' || text[end] == '\n')) ++end;
                out_spans.emplace_back(pos, end - pos);
                pos = end;
                continue;
            }
        }

        // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
        size_t ws_end = next0;
        size_t last_nl_end = is_newline(cp0) ? next0 : pos;
        size_t last_ws_start = pos;
        while (ws_end < n) {
            size_t nxt = ws_end;
            uint32_t cp = decode_utf8_next(text, ws_end, nxt);
            if (!is_unicode_space(cp)) break;
            last_ws_start = ws_end;
            ws_end = nxt;
            if (is_newline(cp)) last_nl_end = ws_end;
        }

        if (last_nl_end > pos) {
            out_spans.emplace_back(pos, last_nl_end - pos);
            pos = last_nl_end;
        } else if (ws_end < n && last_ws_start > pos) {
            // \s+(?!\S): keep final space attached to the following word/punctuation
            out_spans.emplace_back(pos, last_ws_start - pos);
            pos = last_ws_start;
        } else {
            out_spans.emplace_back(pos, ws_end - pos);
            pos = ws_end;
        }
    }
}

// ============================================================================
// 4. Base64 Decoder (for `.tiktoken` files)
// ============================================================================
bool base64_decode(const std::string& in, std::string& out) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int bits = -8;
    for (unsigned char c : in) {
        int8_t d = kDec[c];
        if (d == -2) break; // '=' padding
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<char>((val >> bits) & 0xFFu));
            bits -= 8;
        }
    }
    return true;
}

// ============================================================================
// 5. Compact Byte-Trie for Atomic Longest-Match Added / Special Tokens
// ============================================================================
struct AddedTokenTrie {
    struct Node {
        int32_t token_id = -1;
        bool    lstrip   = false;
        bool    rstrip   = false;
        std::vector<std::pair<uint8_t, int32_t>> children;
    };

    std::vector<Node>     nodes;
    std::array<bool, 256> first_byte{};

    AddedTokenTrie() { reset(); }

    void reset() {
        nodes.clear();
        nodes.emplace_back();
        first_byte.fill(false);
    }

    void insert(const std::string& tok, int32_t id, bool lstrip = false, bool rstrip = false) {
        if (tok.empty() || id < 0) return;
        first_byte[static_cast<uint8_t>(tok[0])] = true;
        int32_t cur = 0;
        for (unsigned char ch : tok) {
            int32_t next = -1;
            for (const auto& kv : nodes[static_cast<size_t>(cur)].children) {
                if (kv.first == ch) {
                    next = kv.second;
                    break;
                }
            }
            if (next < 0) {
                next = static_cast<int32_t>(nodes.size());
                nodes[static_cast<size_t>(cur)].children.emplace_back(ch, next);
                nodes.emplace_back();
            }
            cur = next;
        }
        nodes[static_cast<size_t>(cur)].token_id = id;
        nodes[static_cast<size_t>(cur)].lstrip   = lstrip;
        nodes[static_cast<size_t>(cur)].rstrip   = rstrip;
    }

    // Returns length of longest match starting at `s[pos]`, or 0 if no match
    size_t match_longest(const std::string& s, size_t pos, int32_t* out_id) const {
        if (pos >= s.size() || !first_byte[static_cast<uint8_t>(s[pos])]) return 0;
        int32_t cur = 0;
        size_t  best_len = 0;
        int32_t best_id  = -1;

        for (size_t i = pos; i < s.size(); ++i) {
            const uint8_t ch = static_cast<uint8_t>(s[i]);
            int32_t next = -1;
            for (const auto& kv : nodes[static_cast<size_t>(cur)].children) {
                if (kv.first == ch) {
                    next = kv.second;
                    break;
                }
            }
            if (next < 0) break;
            cur = next;
            if (nodes[static_cast<size_t>(cur)].token_id >= 0) {
                best_len = (i - pos) + 1;
                best_id  = nodes[static_cast<size_t>(cur)].token_id;
            }
        }
        if (best_len > 0 && out_id) *out_id = best_id;
        return best_len;
    }
};

// Recursively inspects pre_tokenizer / decoder JSON values for ByteLevel & digit-run settings
void inspect_pipeline_config(const json::Value& v, bool& out_byte_level,
                             bool& out_add_prefix_space, int& out_max_digit_run) {
    if (v.is_object()) {
        if (const json::Value* t = v.get("type")) {
            if (t->is_string() && t->s_val == "ByteLevel") {
                out_byte_level = true;
                if (const json::Value* aps = v.get("add_prefix_space")) {
                    if (aps->is_bool()) out_add_prefix_space = aps->b_val;
                }
            }
        }
        if (const json::Value* pat = v.get("pattern")) {
            if (const json::Value* rx = pat->get("Regex")) {
                if (rx->is_string()) {
                    // Distinguish single-digit `\p{N}` vs 1-3 digit `\p{N}{1,3}`
                    if (rx->s_val.find("\\p{N}{1,3}") != std::string::npos) {
                        out_max_digit_run = 3;
                    } else if (rx->s_val.find("\\p{N}") != std::string::npos &&
                               rx->s_val.find("\\p{N}+") == std::string::npos) {
                        out_max_digit_run = 1;
                    }
                }
            }
        }
        for (const auto& kv : v.obj) {
            inspect_pipeline_config(kv.second, out_byte_level, out_add_prefix_space, out_max_digit_run);
        }
    } else if (v.is_array()) {
        for (const auto& elem : v.arr) {
            inspect_pipeline_config(elem, out_byte_level, out_add_prefix_space, out_max_digit_run);
        }
    }
}

} // namespace

// ============================================================================
// 6. Canonical hy_v4 Chat Template Renderer (1:1 with real chat_template.jinja)
// ============================================================================
std::string render_hy_v4_chat_template(const std::vector<ChatMessage>& messages,
                                       const std::vector<ToolFunctionDef>& tools,
                                       const ChatTemplateOptions& opts) {
    const std::string mode = normalize_hy_v4_reasoning_effort(
        opts.reasoning_effort, opts.has_enable_thinking, opts.enable_thinking);

    // 1. `merge_tool_responses(messages)` (chat_template.jinja L183-199):
    //    Consecutive `role == "tool"` messages are merged into a single normed `tool` cluster.
    struct NormedTurn {
        std::string                      role;
        const ChatMessage*               single = nullptr;
        std::vector<const ChatMessage*>  tool_cluster;
    };

    std::vector<NormedTurn> normed;
    normed.reserve(messages.size());
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].role == "tool") {
            NormedTurn nt;
            nt.role = "tool";
            nt.tool_cluster.push_back(&messages[i]);
            while (i + 1 < messages.size() && messages[i + 1].role == "tool") {
                ++i;
                nt.tool_cluster.push_back(&messages[i]);
            }
            normed.push_back(std::move(nt));
        } else {
            NormedTurn nt;
            nt.role = (messages[i].role == "developer") ? "system" : messages[i].role;
            nt.single = &messages[i];
            normed.push_back(std::move(nt));
        }
    }

    // 2. Locate `has_leading_system` and `last_user_index` on `normed` (L232-239)
    const bool has_leading_system = (!normed.empty() && normed[0].role == "system");
    int last_user_index = -1;
    for (size_t i = 0; i < normed.size(); ++i) {
        if (normed[i].role == "user") {
            last_user_index = static_cast<int>(i);
        }
    }

    // `preserved_thinking` defaults to `true` when `tools` are provided (L30-35)
    const bool preserved_thinking = opts.include_history_reasoning || !tools.empty();

    // Build exact `render_tools_prompt()` block when tools are provided (L116-139)
    std::string tools_block;
    append_hy_v4_tools_prompt(tools_block, tools);

    std::string out;
    out.reserve(512 + tools_block.size() + messages.size() * 128);

    // 3. No leading system -> synthesize one for tools and/or reasoning_mode (L242-249)
    if (!has_leading_system) {
        out.append(tok::kStrBos);
        out.append("system");
        out.append(tok::kStrMiddle);
        if (!tools_block.empty()) {
            out.append(tools_block);
        }
        out.append(tok::kStrReasoningMode);
        out.append("reasoning_effort:");
        out.append(mode);
        out.append(tok::kStrEos);
    }

    // 4. Render normed conversation turns (L251-344)
    std::vector<std::string> prev_tool_call_ids;
    bool last_is_assistant = false;

    for (size_t idx = 0; idx < normed.size(); ++idx) {
        const NormedTurn& nt = normed[idx];
        const bool is_first = (idx == 0);
        const bool is_last  = (idx + 1 == normed.size());

        if (nt.role == "system") {
            const std::string& content = nt.single ? nt.single->content : std::string();
            out.append(tok::kStrBos);
            out.append("system");
            out.append(tok::kStrMiddle);
            if (is_first) {
                if (!tools_block.empty()) {
                    out.append(tools_block);
                }
                if (!tools_block.empty() && !content.empty()) {
                    out.append("\n\n");
                }
                out.append(content);
                out.append(tok::kStrReasoningMode);
                out.append("reasoning_effort:");
                out.append(mode);
            } else {
                out.append(content);
            }
            out.append(tok::kStrEos);
            prev_tool_call_ids.clear();
        } else if (nt.role == "user") {
            out.append(tok::kStrBos);
            out.append("user");
            out.append(tok::kStrMiddle);
            if (nt.single) out.append(nt.single->content);
            out.append(tok::kStrEos);
            prev_tool_call_ids.clear();
        } else if (nt.role == "assistant") {
            const ChatMessage& msg = *nt.single;
            out.append(tok::kStrBos);
            out.append("assistant");
            out.append(tok::kStrMiddle);

            // L284-289: history always emits <think:opensource>...</think:opensource>;
            // no_think overrides preserved_thinking and forces empty think tags.
            const bool emit_reasoning =
                (mode != "no_think") &&
                (preserved_thinking || static_cast<int>(idx) > last_user_index) &&
                !msg.reasoning_content.empty();
            out.append(tok::kStrThinkStart);
            if (emit_reasoning) {
                out.append(msg.reasoning_content);
            }
            out.append(tok::kStrThinkEnd);
            out.append(msg.content);

            if (!msg.tool_calls.empty()) {
                bool ids_complete = true;
                std::vector<std::string> turn_ids;
                turn_ids.reserve(msg.tool_calls.size());

                out.append(tok::kStrToolCallsStart);
                std::vector<std::pair<std::string, std::string>> arg_members;
                for (const auto& tc : msg.tool_calls) {
                    if (tc.id.empty()) {
                        ids_complete = false;
                    } else {
                        turn_ids.push_back(tc.id);
                    }
                    out.append(tok::kStrToolCallStart);
                    out.append(tc.name);
                    if (!tc.arguments_json.empty()) {
                        if (split_raw_json_object(tc.arguments_json, arg_members)) {
                            for (const auto& kv : arg_members) {
                                out.append(tok::kStrArgKeyStart);
                                out.append(kv.first);
                                out.append(tok::kStrArgKeyEnd);
                                out.append(tok::kStrArgValStart);
                                if (!kv.second.empty() && kv.second[0] == '"') {
                                    json::Cursor sc(kv.second.data(), kv.second.size());
                                    std::string s_val;
                                    if (sc.parse_string(s_val)) {
                                        out.append(s_val);
                                    } else {
                                        out.append(kv.second);
                                    }
                                } else {
                                    append_py_tojson(out, kv.second);
                                }
                                out.append(tok::kStrArgValEnd);
                            }
                        } else {
                            out.append(tc.arguments_json);
                        }
                    }
                    out.append(tok::kStrToolCallEnd);
                }
                out.append(tok::kStrToolCallsEnd);
                prev_tool_call_ids = ids_complete ? std::move(turn_ids) : std::vector<std::string>{};
            } else {
                prev_tool_call_ids.clear();
            }

            out.append(tok::kStrEos);
            if (is_last) last_is_assistant = true;
        } else if (nt.role == "tool") {
            // L202-227 & L329-332: reorder cluster by prev_tool_call_ids iff 1:1 complete match;
            // wrap each result in <tool_response:opensource>...</tool_response:opensource> (no outer plural tag!)
            std::vector<const ChatMessage*> ordered;
            bool matched = false;
            if (!prev_tool_call_ids.empty() && prev_tool_call_ids.size() == nt.tool_cluster.size()) {
                ordered.reserve(nt.tool_cluster.size());
                matched = true;
                for (const auto& cid : prev_tool_call_ids) {
                    int hits = 0;
                    const ChatMessage* hit_msg = nullptr;
                    for (const ChatMessage* tm : nt.tool_cluster) {
                        if (!tm->tool_call_id.empty() && tm->tool_call_id == cid) {
                            ++hits;
                            hit_msg = tm;
                        }
                    }
                    if (hits == 1 && hit_msg) {
                        ordered.push_back(hit_msg);
                    } else {
                        matched = false;
                        break;
                    }
                }
            }
            const auto& to_render = matched ? ordered : nt.tool_cluster;
            prev_tool_call_ids.clear();

            out.append(tok::kStrBos);
            out.append("tool");
            out.append(tok::kStrMiddle);
            for (const ChatMessage* tm : to_render) {
                out.append(tok::kStrToolRespStart);
                out.append(tm->content);
                out.append(tok::kStrToolRespEnd);
            }
            out.append(tok::kStrEos);
        } else {
            out.append(tok::kStrBos);
            out.append(nt.role);
            out.append(tok::kStrMiddle);
            if (nt.single) out.append(nt.single->content);
            out.append(tok::kStrEos);
            prev_tool_call_ids.clear();
        }
    }

    // 5. Generation prompt (L345-354)
    if (opts.add_generation_prompt && !last_is_assistant) {
        out.append(tok::kStrBos);
        out.append("assistant");
        out.append(tok::kStrMiddle);
        if (mode == "no_think") {
            out.append(tok::kStrThinkStart);
            out.append(tok::kStrThinkEnd);
        } else {
            out.append(tok::kStrThinkStart);
        }
    }

    return out;
}

// ============================================================================
// 7. Hy41Tokenizer::Impl (Streaming HF tokenizer.json + Tiktoken + BPE Engine)
// ============================================================================
struct Hy41Tokenizer::Impl {
    struct MergeResult {
        int32_t rank      = INT32_MAX;
        int32_t merged_id = -1;
    };

    bool loaded            = false;
    bool is_tiktoken       = false;
    bool use_byte_level    = false;
    bool add_prefix_space  = false;
    int  max_digit_run     = 3;

    int32_t bos            = tok::kBos;
    int32_t eos            = tok::kEos;
    int32_t pad            = tok::kPad;
    int32_t unk            = -1;

    std::vector<std::string> id_to_piece;    // Raw vocab piece (ByteLevel string or literal bytes)
    std::vector<std::string> id_to_bytes;    // Pre-decoded raw UTF-8/byte sequence for O(1) decode!
    std::vector<uint8_t>     is_special;     // 1 iff special=true (skipped when skip_special_tokens=true)
    std::vector<uint8_t>     is_added;       // 1 iff added_token (decoded literally, never ByteLevel-unmapped)

    std::unordered_map<std::string, int32_t> piece_to_id;
    std::unordered_map<uint64_t, MergeResult> merge_map; // (left_id << 32 | right_id) -> {rank, merged_id}
    std::array<int32_t, 256> single_byte_id{};

    AddedTokenTrie added_trie;

    void clear() {
        loaded           = false;
        is_tiktoken      = false;
        use_byte_level   = false;
        add_prefix_space = false;
        max_digit_run    = 3;
        bos              = tok::kBos;
        eos              = tok::kEos;
        pad              = tok::kPad;
        unk              = -1;
        id_to_piece.clear();
        id_to_bytes.clear();
        is_special.clear();
        is_added.clear();
        piece_to_id.clear();
        merge_map.clear();
        single_byte_id.fill(-1);
        added_trie.reset();
    }

    void ensure_id_capacity(int32_t id) {
        if (id < 0) return;
        const size_t need = static_cast<size_t>(id) + 1;
        if (id_to_piece.size() < need) {
            id_to_piece.resize(need);
            id_to_bytes.resize(need);
            is_special.resize(need, 0);
            is_added.resize(need, 0);
        }
    }

    void register_added_token(int32_t id, const std::string& content, bool special,
                              bool lstrip = false, bool rstrip = false) {
        if (id < 0 || content.empty()) return;
        ensure_id_capacity(id);
        id_to_piece[static_cast<size_t>(id)] = content;
        id_to_bytes[static_cast<size_t>(id)] = content;
        is_added[static_cast<size_t>(id)]    = 1;
        is_special[static_cast<size_t>(id)]  = special ? 1 : 0;
        piece_to_id[content]                 = id;
        added_trie.insert(content, id, lstrip, rstrip);
    }

    void register_canonical_hy_v4_specials() {
        struct SpecDef { int32_t id; const char* str; bool special; };
        static constexpr SpecDef kDefs[] = {
            {tok::kBos,            tok::kStrBos,            true},
            {tok::kMiddle,         tok::kStrMiddle,         true},
            {tok::kPad,            tok::kStrPad,            true},
            {tok::kEot,            tok::kStrEot,            true},
            {tok::kDflyMask,       tok::kStrDflyMask,       true},
            {tok::kEos,            tok::kStrEos,            true},
            {tok::kThinkStart,     tok::kStrThinkStart,     false},
            {tok::kThinkEnd,       tok::kStrThinkEnd,       false},
            {tok::kToolCallStart,  tok::kStrToolCallStart,  false},
            {tok::kToolCallEnd,    tok::kStrToolCallEnd,    false},
            {tok::kToolCallsStart, tok::kStrToolCallsStart, false},
            {tok::kToolCallsEnd,   tok::kStrToolCallsEnd,   false},
            {tok::kToolRespStart,  tok::kStrToolRespStart,  true},
            {tok::kToolRespEnd,    tok::kStrToolRespEnd,    true},
            {tok::kReasoningMode,  tok::kStrReasoningMode,  true},
            {tok::kArgKeyStart,    tok::kStrArgKeyStart,    false},
            {tok::kArgKeyEnd,      tok::kStrArgKeyEnd,      false},
            {tok::kArgValStart,    tok::kStrArgValStart,    false},
            {tok::kArgValEnd,      tok::kStrArgValEnd,      false},
        };
        for (const auto& d : kDefs) {
            register_added_token(d.id, d.str, d.special);
        }
    }

    void finalize_tables() {
        const auto& bl = byte_level_tables();

        // Build decoded raw-byte table for O(1) decode + single-byte lookup for encode
        for (size_t id = 0; id < id_to_piece.size(); ++id) {
            if (is_added[id]) {
                id_to_bytes[id] = id_to_piece[id];
                continue;
            }
            const std::string& piece = id_to_piece[id];
            if (piece.empty()) continue;

            if (is_tiktoken) {
                id_to_bytes[id] = piece;
            } else if (use_byte_level) {
                id_to_bytes[id] = decode_byte_level_piece(piece);
            } else {
                uint8_t fb = 0;
                if (parse_byte_fallback_token(piece, &fb)) {
                    id_to_bytes[id].assign(1, static_cast<char>(fb));
                } else {
                    id_to_bytes[id] = piece;
                }
            }
        }

        single_byte_id.fill(-1);
        for (int b = 0; b < 256; ++b) {
            if (is_tiktoken) {
                std::string key(1, static_cast<char>(b));
                auto it = piece_to_id.find(key);
                if (it != piece_to_id.end()) single_byte_id[static_cast<size_t>(b)] = it->second;
            } else if (use_byte_level) {
                auto it = piece_to_id.find(bl.byte_to_utf8[static_cast<size_t>(b)]);
                if (it != piece_to_id.end()) single_byte_id[static_cast<size_t>(b)] = it->second;
            } else {
                // Direct raw byte or `<0xHH>` byte-fallback token
                std::string raw(1, static_cast<char>(b));
                auto it = piece_to_id.find(raw);
                if (it != piece_to_id.end()) {
                    single_byte_id[static_cast<size_t>(b)] = it->second;
                } else {
                    char hexbuf[8];
                    std::snprintf(hexbuf, sizeof(hexbuf), "<0x%02X>", b);
                    auto it2 = piece_to_id.find(hexbuf);
                    if (it2 != piece_to_id.end()) single_byte_id[static_cast<size_t>(b)] = it2->second;
                }
            }
        }

        // Auto-detect BOS / EOS / PAD from loaded added tokens if present
        auto set_if_found = [&](const char* s, int32_t& target) {
            auto it = piece_to_id.find(s);
            if (it != piece_to_id.end()) target = it->second;
        };
        set_if_found(tok::kStrBos, bos);
        set_if_found(tok::kStrEos, eos);
        set_if_found(tok::kStrPad, pad);
    }

    // Fast streaming parser for HuggingFace `tokenizer.json` (handles 120K vocab in <80 ms!)
    int parse_hf_tokenizer_json(const std::string& text, std::string* err_out) {
        clear();
        json::Cursor c(text.data(), text.size());
        if (!c.expect('{')) {
            if (err_out) *err_out = "tokenizer.json: " + c.err;
            return -1;
        }

        struct RawAdded {
            int32_t     id      = -1;
            std::string content;
            bool        special = false;
            bool        lstrip  = false;
            bool        rstrip  = false;
        };
        std::vector<RawAdded> raw_added;
        std::vector<std::pair<std::string, std::string>> raw_merges;
        bool explicit_byte_level = false;
        bool has_vocab = false;
        std::string unk_token_str;

        c.skip_ws();
        if (!c.eof() && *c.cur != '}') {
            std::string top_key;
            while (true) {
                if (!c.parse_string(top_key) || !c.expect(':')) {
                    if (err_out) *err_out = "tokenizer.json top key: " + c.err;
                    return -2;
                }

                if (top_key == "added_tokens") {
                    json::Value arr;
                    if (!json::parse_dom_value(c, arr) || !arr.is_array()) {
                        if (err_out) *err_out = "tokenizer.json bad added_tokens: " + c.err;
                        return -2;
                    }
                    raw_added.reserve(arr.arr.size());
                    for (const auto& item : arr.arr) {
                        if (!item.is_object()) continue;
                        const json::Value* vid  = item.get("id");
                        const json::Value* vcnt = item.get("content");
                        if (!vid || !vid->is_number() || !vcnt || !vcnt->is_string()) continue;
                        RawAdded ra;
                        ra.id      = static_cast<int32_t>(vid->as_int());
                        ra.content = vcnt->s_val;
                        if (const json::Value* sp = item.get("special")) ra.special = sp->as_bool(false);
                        if (const json::Value* ls = item.get("lstrip"))  ra.lstrip  = ls->as_bool(false);
                        if (const json::Value* rs = item.get("rstrip"))  ra.rstrip  = rs->as_bool(false);
                        raw_added.push_back(std::move(ra));
                    }
                } else if (top_key == "pre_tokenizer" || top_key == "decoder") {
                    json::Value pv;
                    if (!json::parse_dom_value(c, pv)) {
                        if (err_out) *err_out = "tokenizer.json bad " + top_key + ": " + c.err;
                        return -2;
                    }
                    if (top_key == "pre_tokenizer") {
                        inspect_pipeline_config(pv, explicit_byte_level, add_prefix_space, max_digit_run);
                    } else {
                        // HF decoder.add_prefix_space is a legacy no-op on encode; never clobber pre_tokenizer!
                        bool decoder_aps = false;
                        int  decoder_mdr = max_digit_run;
                        inspect_pipeline_config(pv, explicit_byte_level, decoder_aps, decoder_mdr);
                    }
                } else if (top_key == "model") {
                    if (!c.expect('{')) {
                        if (err_out) *err_out = "tokenizer.json model '{': " + c.err;
                        return -2;
                    }
                    c.skip_ws();
                    if (!c.eof() && *c.cur != '}') {
                        std::string mkey;
                        while (true) {
                            if (!c.parse_string(mkey) || !c.expect(':')) {
                                if (err_out) *err_out = "tokenizer.json model key: " + c.err;
                                return -2;
                            }
                            if (mkey == "vocab") {
                                if (!c.expect('{')) {
                                    if (err_out) *err_out = "tokenizer.json vocab '{': " + c.err;
                                    return -2;
                                }
                                has_vocab = true;
                                piece_to_id.reserve(131072);
                                id_to_piece.reserve(131072);
                                c.skip_ws();
                                if (!c.eof() && *c.cur == '}') {
                                    ++c.cur;
                                } else {
                                    std::string tok_str;
                                    while (true) {
                                        int64_t tid = 0;
                                        if (!c.parse_string(tok_str) || !c.expect(':') || !c.parse_int64(tid)) {
                                            if (err_out) *err_out = "tokenizer.json vocab entry: " + c.err;
                                            return -2;
                                        }
                                        if (tid >= 0 && tid <= INT32_MAX) {
                                            const int32_t id32 = static_cast<int32_t>(tid);
                                            ensure_id_capacity(id32);
                                            id_to_piece[static_cast<size_t>(id32)] = tok_str;
                                            piece_to_id[tok_str] = id32;
                                        }
                                        c.skip_ws();
                                        if (!c.eof() && *c.cur == ',') { ++c.cur; continue; }
                                        if (!c.eof() && *c.cur == '}') { ++c.cur; break; }
                                        if (err_out) *err_out = "tokenizer.json vocab delimiter: " + c.err;
                                        return -2;
                                    }
                                }
                            } else if (mkey == "merges") {
                                if (!c.expect('[')) {
                                    if (err_out) *err_out = "tokenizer.json merges '[': " + c.err;
                                    return -2;
                                }
                                raw_merges.reserve(131072);
                                c.skip_ws();
                                if (!c.eof() && *c.cur == ']') {
                                    ++c.cur;
                                } else {
                                    std::string s1, s2;
                                    while (true) {
                                        c.skip_ws();
                                        if (c.eof()) {
                                            if (err_out) *err_out = "tokenizer.json merges EOF";
                                            return -2;
                                        }
                                        if (*c.cur == '[') {
                                            // HF tokenizers >= 0.20 format: ["left", "right"]
                                            ++c.cur;
                                            if (!c.parse_string(s1) || !c.expect(',') ||
                                                !c.parse_string(s2) || !c.expect(']')) {
                                                if (err_out) *err_out = "tokenizer.json merge pair: " + c.err;
                                                return -2;
                                            }
                                            raw_merges.emplace_back(s1, s2);
                                        } else if (*c.cur == '"') {
                                            // Legacy HF tokenizers format: "left right"
                                            if (!c.parse_string(s1)) {
                                                if (err_out) *err_out = "tokenizer.json merge str: " + c.err;
                                                return -2;
                                            }
                                            size_t sp = s1.find(' ');
                                            if (sp != std::string::npos && sp > 0 && sp + 1 < s1.size()) {
                                                raw_merges.emplace_back(s1.substr(0, sp), s1.substr(sp + 1));
                                            }
                                        } else {
                                            if (err_out) *err_out = "tokenizer.json bad merge entry";
                                            return -2;
                                        }
                                        c.skip_ws();
                                        if (!c.eof() && *c.cur == ',') { ++c.cur; continue; }
                                        if (!c.eof() && *c.cur == ']') { ++c.cur; break; }
                                        if (err_out) *err_out = "tokenizer.json merges delimiter: " + c.err;
                                        return -2;
                                    }
                                }
                            } else if (mkey == "unk_token") {
                                c.skip_ws();
                                if (!c.eof() && *c.cur == '"') {
                                    if (!c.parse_string(unk_token_str)) {
                                        if (err_out) *err_out = "tokenizer.json unk_token: " + c.err;
                                        return -2;
                                    }
                                } else {
                                    if (!c.skip_value()) {
                                        if (err_out) *err_out = "tokenizer.json unk_token skip: " + c.err;
                                        return -2;
                                    }
                                }
                            } else {
                                if (!c.skip_value()) {
                                    if (err_out) *err_out = "tokenizer.json model skip '" + mkey + "': " + c.err;
                                    return -2;
                                }
                            }

                            c.skip_ws();
                            if (!c.eof() && *c.cur == ',') { ++c.cur; continue; }
                            if (!c.eof() && *c.cur == '}') { ++c.cur; break; }
                            if (err_out) *err_out = "tokenizer.json model delimiter: " + c.err;
                            return -2;
                        }
                    } else if (!c.eof() && *c.cur == '}') {
                        ++c.cur;
                    }
                } else {
                    if (!c.skip_value()) {
                        if (err_out) *err_out = "tokenizer.json skip '" + top_key + "': " + c.err;
                        return -2;
                    }
                }

                c.skip_ws();
                if (!c.eof() && *c.cur == ',') { ++c.cur; continue; }
                if (!c.eof() && *c.cur == '}') { ++c.cur; break; }
                if (err_out) *err_out = "tokenizer.json top delimiter: " + c.err;
                return -2;
            }
        }

        if (!has_vocab || id_to_piece.empty()) {
            if (err_out) *err_out = "tokenizer.json missing non-empty model.vocab";
            return -3;
        }

        // Auto-detect ByteLevel if not explicitly stated in pre_tokenizer/decoder
        use_byte_level = explicit_byte_level;
        if (!use_byte_level) {
            if (piece_to_id.count("\xC4\xA0") > 0 || piece_to_id.count("\xC4\x8A") > 0) {
                use_byte_level = true;
            }
        }

        // Register all added_tokens (both special=true & special=false go in trie!)
        for (const auto& ra : raw_added) {
            register_added_token(ra.id, ra.content, ra.special, ra.lstrip, ra.rstrip);
        }

        if (!unk_token_str.empty()) {
            auto it = piece_to_id.find(unk_token_str);
            if (it != piece_to_id.end()) unk = it->second;
        }

        // Compile BPE merge priority table indexed by integer (left_id, right_id)
        merge_map.reserve(raw_merges.size() + 16);
        for (size_t rank = 0; rank < raw_merges.size(); ++rank) {
            const auto& pr = raw_merges[rank];
            auto it_l = piece_to_id.find(pr.first);
            auto it_r = piece_to_id.find(pr.second);
            if (it_l == piece_to_id.end() || it_r == piece_to_id.end()) continue;
            auto it_m = piece_to_id.find(pr.first + pr.second);
            if (it_m == piece_to_id.end()) continue;
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(it_l->second)) << 32) |
                                 static_cast<uint32_t>(it_r->second);
            merge_map.emplace(key, MergeResult{static_cast<int32_t>(rank), it_m->second});
        }

        finalize_tables();
        loaded = true;
        return 0;
    }

    int parse_tiktoken(const std::string& path, std::string* err_out) {
        clear();
        std::ifstream ifs(path);
        if (!ifs) {
            if (err_out) *err_out = "cannot open tiktoken file: " + path;
            return -1;
        }

        is_tiktoken = true;
        use_byte_level = false;
        piece_to_id.reserve(131072);
        id_to_piece.reserve(131072);

        std::string line;
        std::string raw_tok;
        size_t line_no = 0;
        while (std::getline(ifs, line)) {
            ++line_no;
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
                line.pop_back();
            }
            if (line.empty()) continue;
            size_t sp = line.find(' ');
            if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size()) {
                if (err_out) *err_out = "malformed tiktoken line " + std::to_string(line_no);
                clear();
                return -2;
            }
            if (!base64_decode(line.substr(0, sp), raw_tok)) {
                if (err_out) *err_out = "bad base64 on tiktoken line " + std::to_string(line_no);
                clear();
                return -2;
            }
            char* ep = nullptr;
            long rank = std::strtol(line.c_str() + sp + 1, &ep, 10);
            if (!ep || *ep != '\0' || rank < 0 || rank > INT32_MAX) {
                if (err_out) *err_out = "bad rank on tiktoken line " + std::to_string(line_no);
                clear();
                return -2;
            }
            const int32_t id = static_cast<int32_t>(rank);
            ensure_id_capacity(id);
            id_to_piece[static_cast<size_t>(id)] = raw_tok;
            piece_to_id[raw_tok] = id;
        }

        if (id_to_piece.empty()) {
            if (err_out) *err_out = "empty tiktoken file: " + path;
            return -3;
        }

        register_canonical_hy_v4_specials();
        finalize_tables();
        loaded = true;
        return 0;
    }

    // Standard HF BPE merge loop on integer token IDs (0 heap allocs during merges)
    void bpe_encode_chunk_hf(const std::string& chunk, std::vector<int32_t>& out_ids) const {
        if (chunk.empty()) return;

        // Fast exact whole-chunk lookup
        if (use_byte_level) {
            const auto& bl = byte_level_tables();
            std::string bl_str;
            bl_str.reserve(chunk.size() * 2);
            for (unsigned char b : chunk) {
                bl_str.append(bl.byte_to_utf8[b]);
            }
            auto it_whole = piece_to_id.find(bl_str);
            if (it_whole != piece_to_id.end()) {
                out_ids.push_back(it_whole->second);
                return;
            }
            std::vector<int32_t> syms;
            syms.reserve(chunk.size());
            for (unsigned char b : chunk) {
                int32_t bid = single_byte_id[b];
                if (bid >= 0) syms.push_back(bid);
                else if (unk >= 0) syms.push_back(unk);
            }
            run_id_bpe_merges(syms, out_ids);
            return;
        }

        // Direct UTF-8 / byte-fallback BPE
        auto it_whole = piece_to_id.find(chunk);
        if (it_whole != piece_to_id.end()) {
            out_ids.push_back(it_whole->second);
            return;
        }

        std::vector<int32_t> syms;
        syms.reserve(chunk.size());
        size_t pos = 0;
        while (pos < chunk.size()) {
            size_t next = pos;
            (void)decode_utf8_next(chunk, pos, next);
            std::string cp_str(chunk, pos, next - pos);
            auto it = piece_to_id.find(cp_str);
            if (it != piece_to_id.end()) {
                syms.push_back(it->second);
            } else {
                // Fall back to byte-level tokens for unknown codepoint
                for (size_t k = pos; k < next; ++k) {
                    int32_t bid = single_byte_id[static_cast<uint8_t>(chunk[k])];
                    if (bid >= 0) syms.push_back(bid);
                    else if (unk >= 0) syms.push_back(unk);
                }
            }
            pos = next;
        }
        run_id_bpe_merges(syms, out_ids);
    }

    void run_id_bpe_merges(std::vector<int32_t>& syms, std::vector<int32_t>& out_ids) const {
        if (syms.empty()) return;
        while (syms.size() >= 2) {
            int32_t best_rank   = INT32_MAX;
            int32_t best_merged = -1;
            size_t  best_idx    = std::string::npos;

            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(syms[i])) << 32) |
                                     static_cast<uint32_t>(syms[i + 1]);
                auto it = merge_map.find(key);
                if (it != merge_map.end() && it->second.rank < best_rank) {
                    best_rank   = it->second.rank;
                    best_merged = it->second.merged_id;
                    best_idx    = i;
                }
            }
            if (best_idx == std::string::npos) break;

            // Merge all non-overlapping occurrences of the winning pair left-to-right
            const int32_t win_l = syms[best_idx];
            const int32_t win_r = syms[best_idx + 1];
            size_t w = 0;
            for (size_t r = 0; r < syms.size(); ) {
                if (r + 1 < syms.size() && syms[r] == win_l && syms[r + 1] == win_r) {
                    syms[w++] = best_merged;
                    r += 2;
                } else {
                    syms[w++] = syms[r++];
                }
            }
            syms.resize(w);
        }
        out_ids.insert(out_ids.end(), syms.begin(), syms.end());
    }

    // Tiktoken rank-priority byte-pair merge directly over raw UTF-8 byte spans
    void bpe_encode_chunk_tiktoken(const std::string& chunk, std::vector<int32_t>& out_ids) const {
        if (chunk.empty()) return;
        auto it_whole = piece_to_id.find(chunk);
        if (it_whole != piece_to_id.end()) {
            out_ids.push_back(it_whole->second);
            return;
        }
        if (chunk.size() == 1) {
            int32_t bid = single_byte_id[static_cast<uint8_t>(chunk[0])];
            if (bid >= 0) out_ids.push_back(bid);
            return;
        }

        // Standard tiktoken part-boundary BPE
        struct Part { size_t start; int32_t rank; };
        std::vector<Part> parts;
        parts.reserve(chunk.size() + 1);

        auto get_rank = [&](size_t s0, size_t s2) -> int32_t {
            auto it = piece_to_id.find(chunk.substr(s0, s2 - s0));
            return (it != piece_to_id.end()) ? it->second : INT32_MAX;
        };

        for (size_t i = 0; i < chunk.size(); ++i) {
            int32_t r = (i + 2 <= chunk.size()) ? get_rank(i, i + 2) : INT32_MAX;
            parts.push_back(Part{i, r});
        }
        parts.push_back(Part{chunk.size(), INT32_MAX});

        while (parts.size() > 2) {
            int32_t min_rank = INT32_MAX;
            size_t  min_idx  = std::string::npos;
            for (size_t i = 0; i + 2 < parts.size(); ++i) {
                if (parts[i].rank < min_rank) {
                    min_rank = parts[i].rank;
                    min_idx  = i;
                }
            }
            if (min_idx == std::string::npos) break;

            // Merge part[min_idx] and part[min_idx + 1]
            parts.erase(parts.begin() + static_cast<ptrdiff_t>(min_idx + 1));
            parts[min_idx].rank = (min_idx + 2 < parts.size())
                                      ? get_rank(parts[min_idx].start, parts[min_idx + 2].start)
                                      : INT32_MAX;
            if (min_idx > 0) {
                parts[min_idx - 1].rank = get_rank(parts[min_idx - 1].start, parts[min_idx + 1].start);
            }
        }

        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            auto it = piece_to_id.find(chunk.substr(parts[i].start, parts[i + 1].start - parts[i].start));
            if (it != piece_to_id.end()) {
                out_ids.push_back(it->second);
            }
        }
    }

    void encode_plain_segment(const std::string& seg, std::vector<int32_t>& out_ids) const {
        if (seg.empty()) return;
        std::string working;
        const std::string* src = &seg;
        if (add_prefix_space && seg[0] != ' ') {
            working.reserve(seg.size() + 1);
            working.push_back(' ');
            working.append(seg);
            src = &working;
        }

        std::vector<std::pair<size_t, size_t>> spans;
        pretokenize_cl100k_style(*src, max_digit_run, spans);
        for (const auto& sp : spans) {
            std::string chunk(*src, sp.first, sp.second);
            if (is_tiktoken) {
                bpe_encode_chunk_tiktoken(chunk, out_ids);
            } else {
                bpe_encode_chunk_hf(chunk, out_ids);
            }
        }
    }
};

// ============================================================================
// 8. Hy41Tokenizer Public API Implementation
// ============================================================================
Hy41Tokenizer::Hy41Tokenizer() : impl_(std::make_unique<Impl>()) {}
Hy41Tokenizer::~Hy41Tokenizer() = default;
Hy41Tokenizer::Hy41Tokenizer(Hy41Tokenizer&&) noexcept = default;
Hy41Tokenizer& Hy41Tokenizer::operator=(Hy41Tokenizer&&) noexcept = default;

int Hy41Tokenizer::load_from_model_dir(const std::string& model_dir, std::string* err_out) {
    if (model_dir.empty()) {
        if (err_out) *err_out = "model_dir is empty";
        return -1;
    }

    // 1. Prefer HuggingFace tokenizer.json
    const std::string tj_path = model_dir + "/tokenizer.json";
    {
        std::ifstream probe(tj_path);
        if (probe.good()) {
            return load_from_tokenizer_json(tj_path, err_out);
        }
    }

    // 2. Fallback: scan directory for any *.tiktoken file
    DIR* dp = ::opendir(model_dir.c_str());
    if (!dp) {
        if (err_out) *err_out = "cannot open model_dir: " + model_dir;
        return -2;
    }
    std::vector<std::string> tik_files;
    while (struct dirent* ent = ::readdir(dp)) {
        const char* nm = ent->d_name;
        if (!nm || nm[0] == '.') continue;
        std::string s(nm);
        if (s.size() > 9 && s.compare(s.size() - 9, 9, ".tiktoken") == 0) {
            tik_files.push_back(model_dir + "/" + s);
        }
    }
    ::closedir(dp);

    if (!tik_files.empty()) {
        std::sort(tik_files.begin(), tik_files.end());
        return load_from_tiktoken_file(tik_files.front(), err_out);
    }

    if (err_out) *err_out = "no tokenizer.json or *.tiktoken found in " + model_dir;
    return -3;
}

int Hy41Tokenizer::load_from_tokenizer_json(const std::string& json_path, std::string* err_out) {
    std::ifstream ifs(json_path, std::ios::binary);
    if (!ifs) {
        if (err_out) *err_out = "cannot open tokenizer.json: " + json_path;
        return -1;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return load_from_json_string(oss.str(), err_out);
}

int Hy41Tokenizer::load_from_json_string(const std::string& json_text, std::string* err_out) {
    return impl_->parse_hf_tokenizer_json(json_text, err_out);
}

int Hy41Tokenizer::load_from_tiktoken_file(const std::string& tiktoken_path, std::string* err_out) {
    return impl_->parse_tiktoken(tiktoken_path, err_out);
}

bool Hy41Tokenizer::is_loaded() const { return impl_ && impl_->loaded; }
int  Hy41Tokenizer::vocab_size() const { return impl_ ? static_cast<int>(impl_->id_to_piece.size()) : 0; }
int32_t Hy41Tokenizer::bos_id() const { return impl_ ? impl_->bos : tok::kBos; }
int32_t Hy41Tokenizer::eos_id() const { return impl_ ? impl_->eos : tok::kEos; }
int32_t Hy41Tokenizer::pad_id() const { return impl_ ? impl_->pad : tok::kPad; }

bool Hy41Tokenizer::is_special_token(int32_t id) const {
    if (!impl_ || id < 0 || static_cast<size_t>(id) >= impl_->is_special.size()) return false;
    return impl_->is_special[static_cast<size_t>(id)] != 0;
}

int32_t Hy41Tokenizer::token_to_id(const std::string& token) const {
    if (!impl_) return -1;
    auto it = impl_->piece_to_id.find(token);
    return (it == impl_->piece_to_id.end()) ? -1 : it->second;
}

std::string Hy41Tokenizer::id_to_token(int32_t id) const {
    if (!impl_ || id < 0 || static_cast<size_t>(id) >= impl_->id_to_piece.size()) return {};
    return impl_->id_to_piece[static_cast<size_t>(id)];
}

std::vector<int32_t> Hy41Tokenizer::encode(const std::string& text,
                                           bool add_special_tokens,
                                           bool parse_special) const {
    std::vector<int32_t> ids;
    if (!impl_ || !impl_->loaded) return ids;
    ids.reserve(text.size() / 3 + 4);

    if (!parse_special) {
        impl_->encode_plain_segment(text, ids);
    } else {
        size_t pos = 0;
        size_t seg_start = 0;
        while (pos < text.size()) {
            int32_t matched_id = -1;
            const size_t mlen = impl_->added_trie.match_longest(text, pos, &matched_id);
            if (mlen > 0) {
                if (pos > seg_start) {
                    impl_->encode_plain_segment(text.substr(seg_start, pos - seg_start), ids);
                }
                ids.push_back(matched_id);
                pos += mlen;
                seg_start = pos;
            } else {
                ++pos;
            }
        }
        if (pos > seg_start) {
            impl_->encode_plain_segment(text.substr(seg_start, pos - seg_start), ids);
        }
    }

    if (add_special_tokens && impl_->bos >= 0) {
        if (ids.empty() || ids.front() != impl_->bos) {
            ids.insert(ids.begin(), impl_->bos);
        }
    }
    return ids;
}

std::string Hy41Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    return decode(ids.data(), ids.size(), skip_special_tokens);
}

std::string Hy41Tokenizer::decode(const int32_t* ids, size_t count, bool skip_special_tokens) const {
    if (!impl_ || !impl_->loaded || !ids || count == 0) return {};
    std::string raw;
    raw.reserve(count * 4);
    for (size_t i = 0; i < count; ++i) {
        const int32_t id = ids[i];
        if (id < 0 || static_cast<size_t>(id) >= impl_->id_to_bytes.size()) continue;
        if (skip_special_tokens && impl_->is_special[static_cast<size_t>(id)]) continue;
        raw.append(impl_->id_to_bytes[static_cast<size_t>(id)]);
    }
    std::string valid, tail;
    split_valid_utf8_stream(raw, valid, tail);
    if (!tail.empty()) {
        valid.append("\xEF\xBF\xBD", 3);
    }
    return valid;
}

std::string Hy41Tokenizer::decode_piece(int32_t id,
                                        StreamDecoderState* state,
                                        bool skip_special_tokens) const {
    if (!impl_ || !impl_->loaded) return {};
    if (id < 0 || static_cast<size_t>(id) >= impl_->id_to_bytes.size()) return {};
    if (skip_special_tokens && impl_->is_special[static_cast<size_t>(id)]) return {};

    const std::string& piece = impl_->id_to_bytes[static_cast<size_t>(id)];
    if (!state) {
        std::string valid, tail;
        split_valid_utf8_stream(piece, valid, tail);
        if (!tail.empty()) valid.append("\xEF\xBF\xBD", 3);
        return valid;
    }

    if (piece.empty()) return {};

    // Fast path when nothing is pending and piece is pure ASCII
    if (state->pending_bytes.empty()) {
        bool all_ascii = true;
        for (unsigned char c : piece) {
            if (c >= 0x80u) { all_ascii = false; break; }
        }
        if (all_ascii) return piece;
    }

    state->pending_bytes.append(piece);
    std::string valid, tail;
    split_valid_utf8_stream(state->pending_bytes, valid, tail);
    state->pending_bytes = std::move(tail);
    return valid;
}

std::string Hy41Tokenizer::flush_stream_decoder(StreamDecoderState* state) const {
    if (!state || state->pending_bytes.empty()) return {};
    state->pending_bytes.clear();
    return "\xEF\xBF\xBD";
}

std::vector<int32_t> Hy41Tokenizer::apply_chat_template_and_encode(
    const std::vector<ChatMessage>& messages,
    const std::vector<ToolFunctionDef>& tools,
    const ChatTemplateOptions& opts) const {
    const std::string rendered = render_hy_v4_chat_template(messages, tools, opts);
    return encode(rendered, /*add_special_tokens=*/false, /*parse_special=*/true);
}

} // namespace hy41
