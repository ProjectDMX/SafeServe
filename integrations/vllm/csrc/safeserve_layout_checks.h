// Host-side dimension contracts shared by the page-mass decode entry and the step-end reducer.
// Header-only and free of torch / CUDA so it can be unit-tested on its own.
#pragma once

#include <cstdint>
#include <limits>

namespace safeserve {

constexpr int64_t kPageTokens = 16;

inline bool float4_aligned(const void *ptr) {
    return reinterpret_cast<uintptr_t>(ptr) % 16 == 0;
}

// kBlockN of the stock FlashAttention split-KV dispatch for a head dimension.
inline int kblock_n_for_head_dim(int64_t head_dim) {
    return head_dim <= 64 ? 256 : (head_dim <= 128 ? 128 : 64);
}

inline bool fits_int32(int64_t v) { return v > 0 && v <= std::numeric_limits<int32_t>::max(); }

// nullptr when q[batch, q_heads, head_dim] / K,V[.., .., kv_heads, head_dim] are a supported decode shape.
inline const char *decode_dims_error(int64_t batch, int64_t q_heads, int64_t kv_heads, int64_t head_dim) {
    if (!fits_int32(batch) || !fits_int32(q_heads) || !fits_int32(kv_heads) || !fits_int32(head_dim)) {
        return "batch, q_heads, kv_heads and head_dim must be positive 32-bit values";
    }
    if (head_dim != 128 && head_dim != 256) { return "head_dim must be 128 or 256"; }
    if (q_heads % kv_heads != 0) { return "q_heads must be a multiple of kv_heads"; }
    if (q_heads / kv_heads > 64) { return "GQA group must fit one kBlockM = 64 row block"; }
    return nullptr;
}

// nullptr when raw[L, B, H, T, PPT] is a supported reducer input.
inline const char *reducer_dims_error(int64_t L, int64_t B, int64_t H, int64_t T, int64_t PPT) {
    if (L < 1 || L > 64) { return "1 <= layers <= 64"; }
    if (!fits_int32(B) || B > 65535 || !fits_int32(H) || H > 65535) { return "rows and heads must be in [1, 65535]"; }
    if (!fits_int32(T)) { return "max_tiles must be positive"; }
    if (PPT != 4 && PPT != 8) { return "pages per tile must be 4 (head_dim 256) or 8 (head_dim 128)"; }
    return nullptr;
}

// Shape checks take 64-bit tensor extents before any launch parameter narrowing.
inline bool emitter_shape_ok(int64_t batch, int64_t heads, int64_t tiles, int64_t ppt,
                             int64_t raw_b, int64_t raw_h, int64_t raw_t, int64_t raw_ppt,
                             int64_t max_b, int64_t max_h, int64_t max_t) {
    return raw_b == batch && raw_h == heads && raw_ppt == ppt && raw_t >= tiles &&
           fits_int32(raw_t) && raw_b == max_b && raw_h == max_h && raw_t == max_t;
}

inline bool reducer_output_ok(int64_t rows, int64_t tiles, int64_t ppt, int64_t out_rows,
                              int64_t out_pages, int64_t lengths) {
    return rows == out_rows && rows == lengths && fits_int32(out_pages) &&
           fits_int32(tiles) && (ppt == 4 || ppt == 8) && out_pages == tiles * ppt;
}

}  // namespace safeserve
