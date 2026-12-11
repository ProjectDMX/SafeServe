// SafeServe inline page-mass emitter for the FlashAttention split-KV decode mainloop.
//
// build.py injects this header into the staged copy of flash_fwd_kernel.h, right before
// compute_attn_1rowblock_splitkv, and calls it after softmax_rescale_o() for every KV tile the
// split-KV kernel visits (masked and unmasked loops). It reads the FP32 unnormalized attention
// weights that are already in registers and never writes into (m, z, o) or the LSE, so the
// attention output stays bitwise identical to the stock kernel (Algorithm 1, lines 5 and 9).
//
// Register layout (SM80 m16n8k16 F32 accumulator, warps tile M only):
//   lane l, value v:  row = (l >> 2) + 8 * (v >> 1),  col = 2 * (l & 3) + (v & 1)
//   After convert_layout_acc_rowcol, a 16-token page pg covers columns ni in [4pg, 4pg + 4) of the
//   lane's row. The 4 lanes of a quad hold disjoint column sets of the same row, so
//   page sum = (sum of the lane's 4 values) all-reduced with __shfl_xor 1 and 2.
//   Pages per tile = kBlockN / 16: 8 for head_dim 128 (kBlockN 128), 4 for head_dim 256 (kBlockN 64).
//
// Output contract:
//   raw [B, H_q, T, kBlockN / 16] fp32  per-tile page sums of exp2(s * scale_log2 - max_scaled)
//   m   [B, H_q, T]               fp32  max_scaled of the tile (log2 domain), the same reference
//                                       point the kernel's own scale_apply_exp2 used
//   With seqlenq_ngroups_swapped (GQA decode) row_global = b * H_q + (kv_head * G + g), which is
//   vLLM's query-head order. Rows g >= G are never written.
#pragma once

#ifndef SAFESERVE_PAGEMASS
#define SAFESERVE_PAGEMASS 0
#endif

#if SAFESERVE_PAGEMASS
template <typename Kernel_traits, typename Params, typename TensorS, typename TensorM>
__forceinline__ __device__ void safeserve_emit_pagemass(
    const Params &params, TensorS &acc_s, TensorM &row_max,
    const int bidb, const int bidh, const int m_block, const int n_block,
    const int valid_rows, const int tidx) {
    constexpr int kBlockM = Kernel_traits::kBlockM;
    constexpr int kBlockN = Kernel_traits::kBlockN;
    constexpr int kNWarps = Kernel_traits::kNWarps;
    static_assert(kBlockN == 128 || kBlockN == 64, "page-mass capture supports head_dim 128 and 256");
    constexpr int kPagesPerTile = kBlockN / 16;
    constexpr int kVec4PerTile = kPagesPerTile / 4;

    const int T = params.safeserve_pm_max_tiles;
    if (n_block >= T) { return; }
    Tensor scores = make_tensor(acc_s.data(), FLASH_NAMESPACE::convert_layout_acc_rowcol(acc_s.layout()));
    static_assert(decltype(size<1>(scores))::value == 4 * kPagesPerTile, "4 columns per page per lane");

    const int lane = tidx & 31;
    #pragma unroll
    for (int mi = 0; mi < size<0>(scores); ++mi) {
        // Warp-uniform: the full-mask shuffles below are safe.
        const int slab_first_row = (tidx >> 5) * 16 + (mi >> 1) * kNWarps * 16 + (mi & 1) * 8;
        if (slab_first_row >= valid_rows) { continue; }
        const int row = slab_first_row + (lane >> 2);
        const bool leader = ((lane & 3) == 0) && row < valid_rows;
        const long row_global = (long(bidb) * params.h + bidh) * params.seqlen_q + long(m_block) * kBlockM + row;
        const long tile_idx = row_global * T + n_block;
        float4 *raw4 = reinterpret_cast<float4 *>(params.safeserve_pm_raw_ptr) + tile_idx * kVec4PerTile;
        #pragma unroll
        for (int v = 0; v < kVec4PerTile; ++v) {
            float p4[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pg = 4 * v + j;
                float w = scores(mi, 4 * pg + 0) + scores(mi, 4 * pg + 1)
                        + scores(mi, 4 * pg + 2) + scores(mi, 4 * pg + 3);
                w += __shfl_xor_sync(0xffffffffu, w, 1);
                w += __shfl_xor_sync(0xffffffffu, w, 2);
                p4[j] = w;
            }
            if (leader) { raw4[v] = make_float4(p4[0], p4[1], p4[2], p4[3]); }
        }
        if (leader) {
            const float max_scaled = (row_max(mi) == -INFINITY ? 0.f : row_max(mi) * params.scale_softmax_log2);
            reinterpret_cast<float *>(params.safeserve_pm_m_ptr)[tile_idx] = max_scaled;
        }
    }
}
#endif
