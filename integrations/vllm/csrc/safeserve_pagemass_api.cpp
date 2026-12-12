// PyTorch bindings for SafeServe inline page-mass capture on FlashAttention split-KV decode.
//
// The same source is compiled twice by build.py:
//   observer: -DSAFESERVE_PAGEMASS=1  (register emitter compiled in)
//   control : -DSAFESERVE_PAGEMASS=0  (emitter compiled out; stock split-KV decode)
//
// fwd_pagemass runs one paged GQA decode step with the stock split-KV dispatch and, when
// observe is set, writes per-tile page sums (raw) and tile maxima (m) for the step-end reducer.
#include <algorithm>
#include <cmath>
#include <vector>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cutlass/numeric_types.h>
#include <torch/python.h>

#include "flash.h"
#include "namespace_config.h"
#include "safeserve_layout_checks.h"

#ifndef SAFESERVE_HDIM128
#define SAFESERVE_HDIM128 1
#endif
#ifndef SAFESERVE_HDIM256
#define SAFESERVE_HDIM256 1
#endif

namespace FLASH_NAMESPACE {
template <typename T, int Headdim, bool Is_causal>
void run_mha_fwd_splitkv_dispatch(Flash_fwd_params &params, cudaStream_t stream);
}

void safeserve_reduce_pagemass(const at::Tensor &raw, const at::Tensor &m, const at::Tensor &seq_lens,
                               at::Tensor out, at::Tensor ws, int64_t head_norm);

namespace {

int round_multiple(int x, int m) { return (x + m - 1) / m * m; }

// The stock FlashAttention num_splits heuristic (85% of the best wave efficiency).
int stock_num_splits(int work, int sms, int blocks, int max_splits = 128) {
    if (work >= 0.8f * sms) { return 1; }
    max_splits = std::min({max_splits, sms, blocks});
    auto ceildiv = [](int a, int b) { return (a + b - 1) / b; };
    auto eligible = [&](int s) { return s == 1 || ceildiv(blocks, s) != ceildiv(blocks, s - 1); };
    std::vector<float> eff;
    float best = 0.f;
    for (int s = 1; s <= max_splits; ++s) {
        const float waves = float(work * s) / sms;
        const float e = eligible(s) ? waves / std::ceil(waves) : 0.f;
        best = std::max(best, e);
        eff.push_back(e);
    }
    for (int s = 1; s <= max_splits; ++s) {
        if (eligible(s) && eff[s - 1] >= 0.85f * best) { return s; }
    }
    return 1;
}

int num_sms(const at::Tensor &t) {
    static int dev = -1, sms = 0;
    if (t.get_device() != dev) {
        cudaDeviceProp prop{};
        TORCH_CHECK(cudaGetDeviceProperties(&prop, t.get_device()) == cudaSuccess, "cudaGetDeviceProperties failed");
        dev = t.get_device();
        sms = prop.multiProcessorCount;
    }
    return sms;
}

template <int kHeadDim>
void run_splitkv(FLASH_NAMESPACE::Flash_fwd_params &params, cudaStream_t stream) {
    FLASH_NAMESPACE::run_mha_fwd_splitkv_dispatch<cutlass::bfloat16_t, kHeadDim, false>(params, stream);
}

std::vector<int64_t> decode_geometry(int64_t batch, int64_t q_heads, int64_t kv_heads, int64_t head_dim,
                                     int64_t max_seqlen_k, int64_t sms) {
    const char *err = safeserve::decode_dims_error(batch, q_heads, kv_heads, head_dim);
    TORCH_CHECK(err == nullptr, "decode_geometry: ", err ? err : "");
    const int groups = static_cast<int>(q_heads / kv_heads);
    const int kblock_n = safeserve::kblock_n_for_head_dim(head_dim);
    const int tiles = static_cast<int>((max_seqlen_k + kblock_n - 1) / kblock_n);
    const int splits = stock_num_splits(static_cast<int>(batch * kv_heads * ((groups + 63) / 64)),
                                        static_cast<int>(sms) * 2, tiles);
    return {kblock_n, kblock_n / 16, tiles, splits};
}

void fwd_pagemass(at::Tensor query,              // [B, H_q, D] bf16
                  const at::Tensor &key_cache,   // [num_blocks, block_size, H_kv, D] bf16
                  const at::Tensor &value_cache, // [num_blocks, block_size, H_kv, D] bf16
                  const at::Tensor &block_table, // [B, max_blocks] int32
                  const at::Tensor &seq_lens,    // [B] int32
                  at::Tensor out,                // [B, H_q, D] bf16
                  at::Tensor lse,                // [H_q, B] fp32 (may be a strided view)
                  at::Tensor partial_lse,        // >= splits * B * H_q fp32
                  at::Tensor accum,              // >= splits * B * H_q * D fp32
                  at::Tensor pm_raw,             // [B, H_q, T, kBlockN / 16] fp32
                  at::Tensor pm_m,               // [B, H_q, T] fp32
                  double softmax_scale, int64_t max_seqlen_k, bool observe) {
    TORCH_CHECK(query.is_cuda() && query.scalar_type() == at::kBFloat16, "fwd_pagemass: bf16 CUDA query required");
    TORCH_CHECK(query.dim() == 3 && key_cache.dim() == 4 && value_cache.dim() == 4, "fwd_pagemass: bad ranks");
    for (const auto &t : {key_cache, value_cache, block_table, seq_lens, out, lse,
                          partial_lse, accum, pm_raw, pm_m}) {
        TORCH_CHECK(t.device() == query.device(), "fwd_pagemass: mixed devices");
    }
    TORCH_CHECK(safeserve::decode_dims_error(query.size(0), query.size(1), key_cache.size(2), query.size(2))
                == nullptr && query.size(0) <= 65535 && query.size(1) <= 65535 &&
                query.size(0) * query.size(1) <= INT32_MAX, "fwd_pagemass: invalid decode dimensions");
    TORCH_CHECK(max_seqlen_k > 0 && max_seqlen_k <= INT32_MAX - 256 &&
                std::isfinite(softmax_scale) && softmax_scale > 0, "invalid context bound or scale");
    TORCH_CHECK(out.sizes() == query.sizes() && out.is_contiguous(), "invalid output layout");
    TORCH_CHECK(key_cache.sizes() == value_cache.sizes() && key_cache.size(3) == query.size(2)
                && safeserve::fits_int32(key_cache.size(0)) && safeserve::fits_int32(key_cache.size(1)),
                "mismatched KV layout");
    for (const auto &t : {query, key_cache, value_cache, out}) {
        TORCH_CHECK(t.scalar_type() == at::kBFloat16 && t.stride(-1) == 1 &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "expected aligned BF16 rows");
        for (int i = 0; i < t.dim() - 1; ++i) {
            TORCH_CHECK(t.stride(i) % 8 == 0 && t.stride(i) > 0, "unaligned BF16 stride");
        }
    }
    TORCH_CHECK(block_table.dim() == 2 && block_table.scalar_type() == at::kInt &&
                block_table.size(0) == query.size(0) && block_table.stride(1) == 1 &&
                block_table.stride(0) >= block_table.size(1) && block_table.stride(0) <= INT32_MAX,
                "expected int32 block_table[B, max_blocks]");
    TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.scalar_type() == at::kInt &&
                seq_lens.size(0) == query.size(0) && seq_lens.is_contiguous(), "expected int32 seq_lens[B]");
    for (const auto &t : {partial_lse, accum}) {
        TORCH_CHECK(t.dim() == 1 && t.scalar_type() == at::kFloat && t.is_contiguous(),
                    "expected contiguous flat fp32 workspace");
    }
    const int batch = static_cast<int>(query.size(0));
    const int q_heads = static_cast<int>(query.size(1));
    const int head_dim = static_cast<int>(query.size(2));
    const int kv_heads = static_cast<int>(key_cache.size(2));
    TORCH_CHECK(key_cache.size(1) % 16 == 0, "fwd_pagemass: KV block size must be a multiple of 16");
    TORCH_CHECK(block_table.size(1) * key_cache.size(1) >= max_seqlen_k, "fwd_pagemass: block table too narrow");
    TORCH_CHECK(lse.scalar_type() == at::kFloat && lse.dim() == 2 && lse.size(0) == query.size(1) &&
                lse.size(1) == query.size(0) && lse.stride(1) == 1 && lse.stride(0) >= batch, "fwd_pagemass: lse must be fp32 [H_q, B]");
    c10::cuda::CUDAGuard guard(query.device());

    const int groups = q_heads / kv_heads;
    const int kblock_n = safeserve::kblock_n_for_head_dim(head_dim);
    const int max_len = static_cast<int>(max_seqlen_k);
    const int tiles = (max_len + kblock_n - 1) / kblock_n;
    const int splits = stock_num_splits(batch * kv_heads * ((groups + 63) / 64), num_sms(query) * 2, tiles);
    TORCH_CHECK(partial_lse.numel() >= int64_t(splits) * batch * q_heads, "fwd_pagemass: partial_lse too small");
    TORCH_CHECK(splits == 1 || accum.numel() >= int64_t(splits) * batch * q_heads * head_dim,
                "fwd_pagemass: accum too small");
    if (observe) {
        TORCH_CHECK(SAFESERVE_PAGEMASS, "fwd_pagemass: observe=True on a control build");
        TORCH_CHECK(safeserve::float4_aligned(pm_raw.data_ptr()),
                    "fwd_pagemass: pm_raw must be 16-byte aligned for float4 stores");
        TORCH_CHECK(pm_raw.dim() == 4 && pm_m.dim() == 3 && pm_raw.scalar_type() == at::kFloat &&
                    pm_m.scalar_type() == at::kFloat && pm_raw.is_contiguous() && pm_m.is_contiguous() &&
                    safeserve::emitter_shape_ok(batch, q_heads, tiles, kblock_n / 16,
                        pm_raw.size(0), pm_raw.size(1), pm_raw.size(2), pm_raw.size(3),
                        pm_m.size(0), pm_m.size(1), pm_m.size(2)),
                    "fwd_pagemass: mismatched pm_raw[B,H,T,PPT] or pm_m[B,H,T]");
    }

    FLASH_NAMESPACE::Flash_fwd_params params = {};
    params.q_ptr = query.data_ptr();
    params.k_ptr = key_cache.data_ptr();
    params.v_ptr = value_cache.data_ptr();
    params.o_ptr = out.data_ptr();
    const bool lse_via_partial = splits == 1 && batch > 1 && groups > 1;
    // The kernel writes a dense [H_q, B] LSE; a strided slice of a larger buffer is staged.
    at::Tensor lse_dense = lse.is_contiguous() ? lse : at::empty({q_heads, batch}, lse.options());
    params.softmax_lse_ptr = lse_via_partial ? partial_lse.data_ptr() : lse_dense.data_ptr();
    params.q_row_stride = query.stride(1);
    params.k_row_stride = key_cache.stride(-3);
    params.v_row_stride = value_cache.stride(-3);
    params.o_row_stride = out.stride(1);
    params.q_head_stride = groups * query.stride(1);
    params.k_head_stride = key_cache.stride(-2);
    params.v_head_stride = value_cache.stride(-2);
    params.o_head_stride = groups * out.stride(1);
    params.q_batch_stride = query.stride(0);
    params.o_batch_stride = out.stride(0);
    params.k_batch_stride = key_cache.stride(0);
    params.v_batch_stride = value_cache.stride(0);
    // GQA decode folds the query group into the sequence dimension (seqlenq_ngroups_swapped).
    params.b = batch;
    params.h = kv_heads;
    params.h_k = kv_heads;
    params.h_h_k_ratio = 1;
    params.seqlen_q = groups;
    params.seqlen_k = max_len;
    params.seqlen_q_rounded = round_multiple(groups, 128);
    params.seqlen_k_rounded = round_multiple(max_len, 128);
    params.d = head_dim;
    params.d_rounded = head_dim;
    params.total_q = batch * groups;
    params.scale_softmax = static_cast<float>(softmax_scale);
    params.scale_softmax_log2 = static_cast<float>(softmax_scale * M_LOG2E);
    params.p_dropout = 1.0f;
    params.p_dropout_in_uint8_t = 255;
    params.rp_dropout = 1.0f;
    params.scale_softmax_rp_dropout = params.scale_softmax;
    params.window_size_left = -1;
    params.window_size_right = -1;
    params.is_bf16 = true;
    params.is_seqlens_k_cumulative = true;
    params.unpadded_lse = true;
    params.seqlenq_ngroups_swapped = true;
    params.seqused_k = seq_lens.data_ptr<int>();
    params.block_table = block_table.data_ptr<int>();
    params.block_table_batch_stride = block_table.stride(0);
    params.page_block_size = static_cast<int>(key_cache.size(1));
    params.num_splits = splits;
    if (splits > 1) {
        params.softmax_lseaccum_ptr = partial_lse.data_ptr();
        params.oaccum_ptr = accum.data_ptr();
    }
    params.safeserve_pm_raw_ptr = observe ? pm_raw.data_ptr() : nullptr;
    params.safeserve_pm_m_ptr = observe ? pm_m.data_ptr() : nullptr;
    params.safeserve_pm_max_tiles = observe ? static_cast<int>(pm_m.size(2)) : 0;

    auto stream = c10::cuda::getCurrentCUDAStream(query.device().index()).stream();
    if (head_dim == 128) {
#if SAFESERVE_HDIM128
        run_splitkv<128>(params, stream);
#else
        TORCH_CHECK(false, "fwd_pagemass: built without head_dim 128");
#endif
    } else {
#if SAFESERVE_HDIM256
        run_splitkv<256>(params, stream);
#else
        TORCH_CHECK(false, "fwd_pagemass: built without head_dim 256");
#endif
    }
    if (lse_via_partial) {  // un-swap [H_kv, B, G] -> [H_kv, G, B]
        lse.copy_(partial_lse.reshape(-1).narrow(0, 0, int64_t(q_heads) * batch)
                      .view({kv_heads, batch, groups}).transpose(1, 2).reshape({q_heads, batch}));
    } else if (!lse.is_contiguous()) {
        lse.copy_(lse_dense);
    }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("pagemass_instrumented") = bool(SAFESERVE_PAGEMASS);
    std::vector<int> hdims;
    if (SAFESERVE_HDIM128) hdims.push_back(128);
    if (SAFESERVE_HDIM256) hdims.push_back(256);
    m.attr("head_dims") = hdims;
    m.def("fwd_pagemass", &fwd_pagemass, "Paged GQA split-KV decode with inline page-mass capture");
    m.def("reduce_pagemass", &safeserve_reduce_pagemass, "Step-end multi-layer page-mass reduction",
          py::arg("raw"), py::arg("m"), py::arg("seq_lens"), py::arg("out"), py::arg("ws"), py::arg("head_norm") = -1);
    m.def("decode_geometry", &decode_geometry, py::arg("batch"), py::arg("q_heads"), py::arg("kv_heads"),
          py::arg("head_dim"), py::arg("max_seqlen_k"), py::arg("num_sms"));
    m.def("stock_num_splits", &stock_num_splits, py::arg("work"), py::arg("sms"), py::arg("blocks"),
          py::arg("max_splits") = 128);
}
