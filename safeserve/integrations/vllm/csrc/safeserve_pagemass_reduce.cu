// SafeServe step-end page-mass reducer (Algorithm 1, lines 10 and 11).
//
//   raw  [L, B, H, T, PPT] fp32  per-tile page sums of exp2(x - m_t) from the emitter
//   m    [L, B, H, T]      fp32  m_t, the tile's max_scaled (log2 domain)
//   seq  [B]               int32 KV lengths
//   out  [B, P]            fp32  alpha[b, p] = (1 / head_norm) * sum_{l, h} P_{l, h}(page p)
//   ws   [L, B, H, 2]      fp64  scratch {M, Z} per (layer, row, head)
//
// For one (layer, row, head): M = max over non-empty visited tiles of m_t and
//   Z = sum_t (sum_p raw[t, p]) * 2^(m_t - M)      (accumulated in FP64)
// so P(page p of tile t) = raw[t, p] * 2^(m_t - M) / Z is the exact softmax page mass without
// subtracting two independently rounded large logs. Empty tiles (zero or non-finite sums) are
// skipped before any multiplication. Pages at or beyond ceil(seq / 16) are written as 0.
//
// head_norm = L * H_q_global. Under tensor parallelism each rank passes L * H_local * tp and the
// per-rank outputs are combined by one SUM all-reduce.
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "safeserve_layout_checks.h"

namespace {

template <int PPT>
__device__ __forceinline__ bool tile_sum(const float *__restrict__ raw_tile, const float m, double &rs) {
    double s = 0.0;
    #pragma unroll
    for (int p = 0; p < PPT; ++p) { s += double(raw_tile[p]); }
    rs = s;
    return isfinite(m) && isfinite(s) && s > 0.0;
}

// Pass A: one warp per (head, row, layer) computes M and Z.
template <int PPT>
__global__ void pagemass_row_norm_kernel(
    const float *__restrict__ raw, const float *__restrict__ m_buf, const int *__restrict__ seq_lens,
    double *__restrict__ ws, const int H, const int max_tiles,
    const long raw_stride_l, const long m_stride_l, const long ws_stride_l, const long ws_stride_b) {
    const int h = blockIdx.x, b = blockIdx.y, l = blockIdx.z, lane = threadIdx.x;
    int tiles = (seq_lens[b] + PPT * 16 - 1) / (PPT * 16);
    tiles = tiles < 0 ? 0 : (tiles > max_tiles ? max_tiles : tiles);
    const long t0 = (long(b) * H + h) * max_tiles;
    const float *m_row = m_buf + long(l) * m_stride_l + t0;
    const float *r_row = raw + long(l) * raw_stride_l + t0 * PPT;

    float M = -INFINITY;
    for (int t = lane; t < tiles; t += 32) {
        double rs;
        if (tile_sum<PPT>(r_row + long(t) * PPT, m_row[t], rs)) { M = fmaxf(M, m_row[t]); }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) { M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, mask)); }

    double Z = 0.0;
    if (M != -INFINITY) {
        for (int t = lane; t < tiles; t += 32) {
            double rs;
            if (tile_sum<PPT>(r_row + long(t) * PPT, m_row[t], rs)) { Z += rs * exp2(double(m_row[t]) - double(M)); }
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) { Z += __shfl_xor_sync(0xffffffffu, Z, mask); }
    if (lane == 0) {
        double *w = ws + long(l) * ws_stride_l + long(b) * ws_stride_b + long(h) * 2;
        w[0] = (M == -INFINITY) ? 0.0 : double(M);
        w[1] = Z;
    }
}

// Pass B: one warp per (tile, row); lanes stride over heads; layers accumulate in FP64.
template <int PPT>
__global__ void pagemass_reduce_kernel(
    const float *__restrict__ raw, const float *__restrict__ m_buf, const int *__restrict__ seq_lens,
    const double *__restrict__ ws, float *__restrict__ out,
    const int L, const int H, const int max_tiles, const int out_pages,
    const long raw_stride_l, const long m_stride_l, const long ws_stride_l, const long ws_stride_b,
    const long out_stride_b, const double inv_norm) {
    const int tile = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    const int active_pages = (seq_lens[b] + 15) >> 4;
    const int p_base = tile * PPT;
    float *out_row = out + long(b) * out_stride_b;
    if (p_base >= active_pages) {
        if (lane < PPT && p_base + lane < out_pages) { out_row[p_base + lane] = 0.f; }
        return;
    }
    double acc[PPT];
    #pragma unroll
    for (int pg = 0; pg < PPT; ++pg) { acc[pg] = 0.0; }
    for (int h = lane; h < H; h += 32) {
        for (int l = 0; l < L; ++l) {
            const double *w = ws + long(l) * ws_stride_l + long(b) * ws_stride_b + long(h) * 2;
            if (!(w[1] > 0.0)) { continue; }
            const long t_idx = (long(b) * H + h) * max_tiles + tile;
            const float m = m_buf[long(l) * m_stride_l + t_idx];
            const float *r = raw + long(l) * raw_stride_l + t_idx * PPT;
            double rs;
            if (!tile_sum<PPT>(r, m, rs)) { continue; }
            const double scale = exp2(double(m) - w[0]) / w[1];
            #pragma unroll
            for (int pg = 0; pg < PPT; ++pg) { acc[pg] += double(r[pg]) * scale; }
        }
    }
    #pragma unroll
    for (int pg = 0; pg < PPT; ++pg) {
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) { acc[pg] += __shfl_xor_sync(0xffffffffu, acc[pg], mask); }
    }
    if (lane == 0) {
        #pragma unroll
        for (int pg = 0; pg < PPT; ++pg) {
            const int p = p_base + pg;
            if (p < out_pages) { out_row[p] = (p < active_pages) ? float(acc[pg] * inv_norm) : 0.f; }
        }
    }
}

template <int PPT>
void launch(const at::Tensor &raw, const at::Tensor &m, const at::Tensor &seq_lens, at::Tensor &out,
            at::Tensor &ws, int B, double inv_norm, cudaStream_t stream) {
    const int L = static_cast<int>(raw.size(0));
    const int H = static_cast<int>(raw.size(2));
    const int T = static_cast<int>(raw.size(3));
    pagemass_row_norm_kernel<PPT><<<dim3(H, B, L), 32, 0, stream>>>(
        raw.data_ptr<float>(), m.data_ptr<float>(), seq_lens.data_ptr<int>(), ws.data_ptr<double>(), H, T,
        raw.stride(0), m.stride(0), ws.stride(0), ws.stride(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int grid_tiles = static_cast<int>((out.size(1) + PPT - 1) / PPT);
    pagemass_reduce_kernel<PPT><<<dim3(grid_tiles, B), 32, 0, stream>>>(
        raw.data_ptr<float>(), m.data_ptr<float>(), seq_lens.data_ptr<int>(), ws.data_ptr<double>(),
        out.data_ptr<float>(), L, H, T, static_cast<int>(out.size(1)),
        raw.stride(0), m.stride(0), ws.stride(0), ws.stride(1), out.stride(0), inv_norm);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// Reduce the captured layers of one decode step into per-row page mass. Graph-safe: no host sync,
// no allocation (ws is a static workspace owned by the plugin).
void safeserve_reduce_pagemass(const at::Tensor &raw, const at::Tensor &m, const at::Tensor &seq_lens,
                               at::Tensor out, at::Tensor ws, int64_t head_norm) {
    TORCH_CHECK(raw.is_cuda() && m.is_cuda() && seq_lens.is_cuda() && out.is_cuda() && ws.is_cuda(),
                "safeserve_reduce_pagemass: CUDA tensors required");
    TORCH_CHECK(raw.scalar_type() == at::kFloat && m.scalar_type() == at::kFloat && out.scalar_type() == at::kFloat,
                "safeserve_reduce_pagemass: raw / m / out must be float32");
    TORCH_CHECK(seq_lens.scalar_type() == at::kInt && ws.scalar_type() == at::kDouble,
                "safeserve_reduce_pagemass: seq_lens int32, ws float64");
    TORCH_CHECK(raw.dim() == 5 && m.dim() == 4 && out.dim() == 2 && ws.dim() == 4,
                "safeserve_reduce_pagemass: expected raw[L,B,H,T,PPT], m[L,B,H,T], out[B,P], ws[L,B,H,2]");
    const int L = static_cast<int>(raw.size(0));
    TORCH_CHECK(raw.device() == m.device() && raw.device() == seq_lens.device() &&
                raw.device() == out.device() && raw.device() == ws.device(), "mixed reduction devices");
    TORCH_CHECK(safeserve::reducer_dims_error(raw.size(0), raw.size(1), raw.size(2), raw.size(3),
                                             raw.size(4)) == nullptr, "invalid reduction dimensions");
    TORCH_CHECK(raw.sizes().slice(0, 4) == m.sizes() &&
                seq_lens.dim() == 1 && seq_lens.is_contiguous() &&
                safeserve::reducer_output_ok(raw.size(1), raw.size(3), raw.size(4),
                                              out.size(0), out.size(1), seq_lens.size(0)) &&
                ws.size(0) == raw.size(0) && ws.size(1) >= raw.size(1) &&
                ws.size(2) == raw.size(2) && ws.size(3) == 2, "mismatched reduction buffers");
    // The active batch is a prefix of each layer's statically allocated workspace.
    for (const auto &t : {raw, m, ws}) {
        TORCH_CHECK(t[0].is_contiguous() && t.stride(0) >= t[0].numel(), "invalid per-layer strides");
    }
    TORCH_CHECK(out.is_contiguous(), "expected contiguous page-mass output");
    const int B = static_cast<int>(out.size(0));
    const int H = static_cast<int>(raw.size(2));
    const int PPT = static_cast<int>(raw.size(4));
    const double norm = head_norm > 0 ? double(head_norm) : double(L) * H;
    c10::cuda::CUDAGuard guard(raw.device());
    auto stream = c10::cuda::getCurrentCUDAStream(raw.device().index()).stream();
    if (PPT == 4) {
        launch<4>(raw, m, seq_lens, out, ws, B, 1.0 / norm, stream);
    } else {
        launch<8>(raw, m, seq_lens, out, ws, B, 1.0 / norm, stream);
    }
}
