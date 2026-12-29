// ============================================================================
// Multi-Threaded Zero-Copy mmap Safetensors WeightStore
//   Scans all *.safetensors shards in model_dir, mmaps read-only, parses all
//   254,172 tensor headers in parallel via zero-DOM streaming JSON cursor.
// ============================================================================

#include "hy41/engine.h"
#include "../core/json_min.h"
#include "../core/sys_utils.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace hy41 {

namespace {

inline bool has_safetensors_suffix(const char* name) {
    if (!name || name[0] == '.') return false;
    static constexpr const char kSuffix[] = ".safetensors";
    static constexpr size_t kSuffixLen = sizeof(kSuffix) - 1;
    const size_t len = std::strlen(name);
    return len > kSuffixLen && std::memcmp(name + len - kSuffixLen, kSuffix, kSuffixLen) == 0;
}

inline DType parse_dtype_str(const std::string& s) {
    if (s == "U8")      return DType::U8;
    if (s == "I32")     return DType::I32;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    if (s == "BF16")    return DType::BF16;
    if (s == "F16")     return DType::F16;
    if (s == "F32")     return DType::F32;
    return DType::Unknown;
}

inline size_t dtype_elem_bytes(DType dt) {
    switch (dt) {
        case DType::U8:
        case DType::F8_E4M3: return 1;
        case DType::BF16:
        case DType::F16:     return 2;
        case DType::I32:
        case DType::F32:     return 4;
        default:             return 0;
    }
}

struct ShardParseResult {
    std::vector<TensorMeta> metas;
    std::string             error;
};

void parse_shard_header(const WeightStore::MappedShard& shard, ShardParseResult* out) {
    if (!shard.base || shard.size < 8) {
        out->error = "shard smaller than 8-byte header length: " + shard.path;
        return;
    }

    uint64_t header_len = 0;
    std::memcpy(&header_len, shard.base, sizeof(uint64_t));
    if (header_len == 0 || header_len > shard.size - 8) {
        out->error = "invalid safetensors header_len=" + std::to_string(header_len) +
                     " for file size=" + std::to_string(shard.size) + " in " + shard.path;
        return;
    }

    const uint64_t data_base_off = 8ULL + header_len;
    const char* hdr_ptr = static_cast<const char*>(shard.base) + 8;
    json::Cursor c(hdr_ptr, static_cast<size_t>(header_len));

    if (!c.expect('{')) {
        out->error = "header JSON error in " + shard.path + ": " + c.err;
        return;
    }

    // Heuristic reserve: ~120 bytes of JSON per tensor entry in HF safetensors
    out->metas.reserve(static_cast<size_t>(header_len / 100) + 16);

    c.skip_ws();
    if (!c.eof() && *c.cur == '}') {
        return;
    }

    std::string tensor_name;
    std::string field_key;
    std::string dtype_str;

    while (true) {
        if (!c.parse_string(tensor_name)) {
            out->error = "failed reading tensor name in " + shard.path + ": " + c.err;
            return;
        }
        if (!c.expect(':')) {
            out->error = "expected ':' after tensor name in " + shard.path + ": " + c.err;
            return;
        }

        if (tensor_name == "__metadata__") {
            if (!c.skip_value()) {
                out->error = "failed skipping __metadata__ in " + shard.path + ": " + c.err;
                return;
            }
        } else {
            if (!c.expect('{')) {
                out->error = "expected '{' for tensor '" + tensor_name + "' in " + shard.path +
                             ": " + c.err;
                return;
            }

            TensorMeta meta;
            meta.name = tensor_name;
            meta.shard_path = shard.path;
            bool has_dtype = false;
            bool has_shape = false;
            bool has_offsets = false;
            uint64_t off_beg = 0;
            uint64_t off_end = 0;

            c.skip_ws();
            if (!c.eof() && *c.cur == '}') {
                ++c.cur;
            } else {
                while (true) {
                    if (!c.parse_string(field_key)) {
                        out->error = "failed reading field key for '" + tensor_name + "' in " +
                                     shard.path + ": " + c.err;
                        return;
                    }
                    if (!c.expect(':')) {
                        out->error = "expected ':' for field '" + field_key + "' of '" +
                                     tensor_name + "' in " + shard.path + ": " + c.err;
                        return;
                    }

                    if (field_key == "dtype") {
                        if (!c.parse_string(dtype_str)) {
                            out->error = "bad dtype for '" + tensor_name + "' in " + shard.path +
                                         ": " + c.err;
                            return;
                        }
                        meta.dtype = parse_dtype_str(dtype_str);
                        has_dtype = true;
                    } else if (field_key == "shape") {
                        if (!c.expect('[')) {
                            out->error = "bad shape '[' for '" + tensor_name + "' in " +
                                         shard.path + ": " + c.err;
                            return;
                        }
                        meta.shape.clear();
                        c.skip_ws();
                        if (!c.eof() && *c.cur == ']') {
                            ++c.cur;
                        } else {
                            while (true) {
                                int64_t dim = 0;
                                if (!c.parse_int64(dim) || dim < 0) {
                                    out->error = "bad shape dim for '" + tensor_name + "' in " +
                                                 shard.path + ": " + c.err;
                                    return;
                                }
                                meta.shape.push_back(dim);
                                c.skip_ws();
                                if (!c.eof() && *c.cur == ',') {
                                    ++c.cur;
                                    continue;
                                }
                                if (!c.eof() && *c.cur == ']') {
                                    ++c.cur;
                                    break;
                                }
                                out->error = "expected ',' or ']' in shape of '" + tensor_name +
                                             "' in " + shard.path;
                                return;
                            }
                        }
                        has_shape = true;
                    } else if (field_key == "data_offsets") {
                        if (!c.expect('[') || !c.parse_uint64(off_beg) || !c.expect(',') ||
                            !c.parse_uint64(off_end) || !c.expect(']')) {
                            out->error = "bad data_offsets for '" + tensor_name + "' in " +
                                         shard.path + ": " + c.err;
                            return;
                        }
                        has_offsets = true;
                    } else {
                        if (!c.skip_value()) {
                            out->error = "failed skipping unknown field '" + field_key + "' in " +
                                         shard.path + ": " + c.err;
                            return;
                        }
                    }

                    c.skip_ws();
                    if (!c.eof() && *c.cur == ',') {
                        ++c.cur;
                        continue;
                    }
                    if (!c.eof() && *c.cur == '}') {
                        ++c.cur;
                        break;
                    }
                    out->error = "expected ',' or '}' in tensor object '" + tensor_name + "' in " +
                                 shard.path;
                    return;
                }
            }

            if (!has_dtype || !has_shape || !has_offsets) {
                out->error = "incomplete tensor metadata for '" + tensor_name + "' in " +
                             shard.path;
                return;
            }
            if (off_end < off_beg || off_end > shard.size - data_base_off) {
                out->error = "out-of-bounds data_offsets [" + std::to_string(off_beg) + ", " +
                             std::to_string(off_end) + "] for '" + tensor_name + "' in " +
                             shard.path;
                return;
            }

            meta.data_off = data_base_off + off_beg;
            meta.nbytes   = off_end - off_beg;

            const size_t elem_sz = dtype_elem_bytes(meta.dtype);
            if (elem_sz > 0) {
                uint64_t numel = 1;
                for (int64_t d : meta.shape) {
                    numel *= static_cast<uint64_t>(d);
                }
                if (numel * elem_sz != meta.nbytes) {
                    out->error = "byte length mismatch for '" + tensor_name + "' in " + shard.path +
                                 ": offsets say " + std::to_string(meta.nbytes) +
                                 ", shape*dtype says " + std::to_string(numel * elem_sz);
                    return;
                }
            }

            out->metas.push_back(std::move(meta));
        }

        c.skip_ws();
        if (!c.eof() && *c.cur == ',') {
            ++c.cur;
            continue;
        }
        if (!c.eof() && *c.cur == '}') {
            ++c.cur;
            return;
        }
        out->error = "expected ',' or '}' at top-level of " + shard.path + " (byte " +
                     std::to_string(c.offset()) + ")";
        return;
    }
}

} // namespace

int WeightStore::open(const std::string& dir) {
    close();
    model_dir = dir;

    const double t0 = now_ms();

    DIR* dp = ::opendir(dir.c_str());
    if (!dp) {
        log_error("[safetensors] cannot open model directory '%s': %s",
                  dir.c_str(), std::strerror(errno));
        return -1;
    }

    std::vector<std::string> shard_paths;
    while (struct dirent* ent = ::readdir(dp)) {
        if (has_safetensors_suffix(ent->d_name)) {
            shard_paths.push_back(dir + "/" + ent->d_name);
        }
    }
    ::closedir(dp);

    if (shard_paths.empty()) {
        log_error("[safetensors] no *.safetensors files found in '%s'", dir.c_str());
        return -2;
    }
    std::sort(shard_paths.begin(), shard_paths.end());

    // Map all shard files read-only
    shards.reserve(shard_paths.size());
    for (const std::string& path : shard_paths) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            log_error("[safetensors] open('%s') failed: %s", path.c_str(), std::strerror(errno));
            close();
            return -3;
        }

        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 8) {
            log_error("[safetensors] fstat('%s') failed or file < 8 B", path.c_str());
            ::close(fd);
            close();
            return -3;
        }

        const size_t fsize = static_cast<size_t>(st.st_size);
        void* base = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) {
            log_error("[safetensors] mmap('%s', %zu B) failed: %s",
                      path.c_str(), fsize, std::strerror(errno));
            ::close(fd);
            close();
            return -4;
        }

        (void)::madvise(base, fsize, MADV_SEQUENTIAL);

        MappedShard ms;
        ms.fd = fd;
        ms.base = base;
        ms.size = fsize;
        ms.path = path;
        shard_idx_by_path.emplace(ms.path, shards.size());
        shards.push_back(std::move(ms));
    }

    // Parallel JSON header parsing across all shards
    const size_t n_shards = shards.size();
    std::vector<ShardParseResult> results(n_shards);
    if (n_shards == 1) {
        parse_shard_header(shards[0], &results[0]);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_shards);
        for (size_t i = 0; i < n_shards; ++i) {
            threads.emplace_back([this, i, &results]() {
                parse_shard_header(shards[i], &results[i]);
            });
        }
        for (auto& th : threads) {
            th.join();
        }
    }

    size_t total_tensors = 0;
    for (size_t i = 0; i < n_shards; ++i) {
        if (!results[i].error.empty()) {
            log_error("[safetensors] %s", results[i].error.c_str());
            close();
            return -5;
        }
        total_tensors += results[i].metas.size();
    }

    tensors.reserve(total_tensors + 16);
    for (size_t i = 0; i < n_shards; ++i) {
        for (auto& meta : results[i].metas) {
            std::string key = meta.name;
            auto ins = tensors.emplace(std::move(key), std::move(meta));
            if (!ins.second) {
                log_error("[safetensors] duplicate tensor '%s' across shards ('%s' vs '%s')",
                          ins.first->first.c_str(),
                          ins.first->second.shard_path.c_str(),
                          shards[i].path.c_str());
                close();
                return -6;
            }
        }
    }

    const double elapsed_ms = now_ms() - t0;
    log_info("[safetensors] mapped %zu shards (%zu tensors) from '%s' in %.1f ms",
             n_shards, tensors.size(), dir.c_str(), elapsed_ms);
    return 0;
}

void WeightStore::close() {
    for (auto& ms : shards) {
        if (ms.base && ms.base != MAP_FAILED) {
            (void)::munmap(ms.base, ms.size);
            ms.base = nullptr;
        }
        if (ms.fd >= 0) {
            ::close(ms.fd);
            ms.fd = -1;
        }
        ms.size = 0;
    }
    shards.clear();
    tensors.clear();
    shard_idx_by_path.clear();
    model_dir.clear();
}

const TensorMeta* WeightStore::find(const std::string& name) const {
    auto it = tensors.find(name);
    return (it == tensors.end()) ? nullptr : &it->second;
}

const void* WeightStore::data_ptr(const TensorMeta& meta) const {
    auto it = shard_idx_by_path.find(meta.shard_path);
    if (it == shard_idx_by_path.end()) return nullptr;
    const MappedShard& ms = shards[it->second];
    if (!ms.base || meta.data_off > ms.size || meta.nbytes > ms.size - meta.data_off) {
        return nullptr;
    }
    return static_cast<const uint8_t*>(ms.base) + meta.data_off;
}

void WeightStore::advise_dontneed_all() {
    for (const auto& ms : shards) {
        if (ms.base && ms.base != MAP_FAILED && ms.size > 0) {
            (void)::madvise(ms.base, ms.size, MADV_DONTNEED);
        }
    }
}

} // namespace hy41
