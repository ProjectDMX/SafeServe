#!/usr/bin/env python3
"""Stage, patch, and build the SafeServe page-mass FlashAttention extension for vLLM.

Steps:
  1. copy the vendored FlashAttention ``csrc/flash_attn`` tree used by vLLM into ``--stage-dir``;
  2. add three fields to ``Flash_fwd_params`` (``flash.h``);
  3. inject ``safeserve_pagemass_emitter.cuh`` before ``compute_attn_1rowblock_splitkv`` and call
     it after both ``softmax_rescale_o`` sites of that function (``flash_fwd_kernel.h``);
  4. apply two upstream split-KV fixes for ragged paged decode (see ``UPSTREAM_FIXES``);
  5. compile ``safeserve_pagemass_api.cpp``, the reducer, and the split-KV instantiations twice:
     an observer build (emitter in) and a control build (emitter out) for paired measurements.

Usage:
  python build.py --flash-src /path/to/vllm-flash-attn/csrc/flash_attn --cutlass /path/to/cutlass/include
  python build.py --stage-only --flash-src ...        # patch only (no nvcc)
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from typing import List, Sequence

CSRC = Path(__file__).resolve().parent
EMITTER = CSRC / "safeserve_pagemass_emitter.cuh"
API_CPP = CSRC / "safeserve_pagemass_api.cpp"
REDUCE_CU = CSRC / "safeserve_pagemass_reduce.cu"
SPLIT_CU = {128: "flash_fwd_split_hdim128_bf16_sm80.cu", 256: "flash_fwd_split_hdim256_bf16_sm80.cu"}

PARAMS_ANCHOR = re.compile(r"^(\s*)int \* __restrict__ seqused_k;.*$", re.M)
PARAMS_FIELDS = (
    "{indent}// SafeServe page-mass capture: per-tile 16-token page sums and tile maxima.\n"
    "{indent}void * __restrict__ safeserve_pm_raw_ptr;\n"
    "{indent}void * __restrict__ safeserve_pm_m_ptr;\n"
    "{indent}int safeserve_pm_max_tiles;\n"
)
SPLITKV_FN = re.compile(r"inline __device__ void compute_attn_1rowblock_splitkv\(")
RESCALE_SITE = re.compile(r"softmax\.template softmax_rescale_o<[^;]*;\n")
EMIT_CALL = """
#if SAFESERVE_PAGEMASS
        if (params.safeserve_pm_raw_ptr != nullptr) {
            safeserve_emit_pagemass<Kernel_traits>(params, acc_s, softmax.row_max, bidb, bidh, m_block, n_block,
                                                   binfo.actual_seqlen_q - m_block * kBlockM, tidx);
        }
#endif
"""


# Two upstream split-KV fixes for ragged paged decode, applied when the stock text is present.
#  * utils.h: the paged-slice clamp rounded the last thread slice up and could read one block-table
#    entry past a tight table (for example 15 or 16 tokens with a 16-token block); round down instead.
#  * flash_fwd_launch_template.h: Is_even_MN must stay false when per-row K lengths (seqused_k) are
#    ragged, otherwise a tile-aligned batch maximum disables the per-row K tail mask.
UPSTREAM_FIXES = {
    "utils.h": (
        "        auto final_thread_row_offset = \n"
        "          ceil_div(final_row_offset, kGmemRowsPerThread) * kGmemRowsPerThread;\n",
        "        auto final_thread_row_offset =\n"
        "          (final_row_offset / kGmemRowsPerThread) * kGmemRowsPerThread;\n",
    ),
    "flash_fwd_launch_template.h": (
        "params.seqlen_q % Kernel_traits::kBlockM == 0;\n",
        "params.seqlen_q % Kernel_traits::kBlockM == 0\n        && params.seqused_k == nullptr;\n",
    ),
}
FIX_SCOPE = {"flash_fwd_launch_template.h": "void run_flash_splitkv_fwd("}


def apply_upstream_fixes(src: Path) -> None:
    for name, (old, new) in UPSTREAM_FIXES.items():
        path = src / name
        text = path.read_text()
        start = text.find(FIX_SCOPE[name]) if name in FIX_SCOPE else 0
        if start < 0 or (name in FIX_SCOPE and text.count(FIX_SCOPE[name]) != 1):
            raise RuntimeError(f"{name}: missing or ambiguous patch scope")
        end = text.find("\n}", start) if name in FIX_SCOPE else -1
        scope = text[start:end if end >= 0 else None]
        if scope.count(new) + scope.count(old) != 1:
            raise RuntimeError(f"{name}: unsupported or ambiguous upstream revision")
        if old in scope:
            at = start + scope.index(old)
            path.write_text(text[:at] + new + text[at + len(old):])
            print(f"[safeserve] applied split-KV fix to {name}")


def patch_flash_h(text: str) -> str:
    m = PARAMS_ANCHOR.search(text)
    if len(PARAMS_ANCHOR.findall(text)) != 1 or "safeserve_pm_raw_ptr" in text:
        raise RuntimeError("flash.h: Flash_fwd_params anchor not found (or already patched)")
    return text[: m.end() + 1] + PARAMS_FIELDS.format(indent=m.group(1)) + text[m.end() + 1:]


def patch_flash_fwd_kernel(text: str, emitter: str) -> str:
    m = SPLITKV_FN.search(text)
    if len(SPLITKV_FN.findall(text)) != 1 or "safeserve_emit_pagemass" in text:
        raise RuntimeError("flash_fwd_kernel.h: split-KV kernel not found (or already patched)")
    decl = text.rfind("template", 0, m.start())
    end = text.find("\n}", m.end())
    if decl < 0 or end < 0:
        raise RuntimeError("unsupported split-KV definition")
    body = text[m.start():end + 1]
    sites = list(RESCALE_SITE.finditer(body))
    if len(sites) != 2:
        raise RuntimeError(f"expected 2 softmax_rescale_o sites in the split-KV kernel, found {len(sites)}")
    for s in reversed(sites):
        body = body[: s.end()] + EMIT_CALL + body[s.end():]
    head = text[:decl] + emitter + "\n" + text[decl:m.start()]
    return head + body + text[end + 1:]


def stage(flash_src: Path, stage_dir: Path) -> Path:
    if not (flash_src / "src" / "flash_fwd_kernel.h").is_file():
        raise FileNotFoundError(f"{flash_src} is not a FlashAttention csrc/flash_attn tree")
    source, target = flash_src.resolve(), stage_dir.resolve()
    if (stage_dir.name in ("", ".", "..") or stage_dir.is_symlink() or source == target or target in source.parents or source in target.parents
            or target == CSRC or target in CSRC.parents):
        raise ValueError("unsafe staging directory")
    marker = stage_dir / ".safeserve-stage"
    if stage_dir.exists() and any(stage_dir.iterdir()):
        if marker.is_symlink() or not marker.is_file() or marker.read_text() != str(target):
            raise ValueError("refusing to replace an unowned directory")
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(str(target))
    shutil.copytree(flash_src, stage_dir, dirs_exist_ok=True)
    src = stage_dir / "src"
    (src / "flash.h").write_text(patch_flash_h((src / "flash.h").read_text()))
    kernel = src / "flash_fwd_kernel.h"
    kernel.write_text(patch_flash_fwd_kernel(kernel.read_text(), EMITTER.read_text()))
    apply_upstream_fixes(src)
    shutil.copy(CSRC / "safeserve_layout_checks.h", src / "safeserve_layout_checks.h")
    print(f"[safeserve] staged and patched {flash_src} -> {stage_dir}")
    return stage_dir


def defines(observer: bool, hdims: Sequence[int]) -> List[str]:
    return [
        "-DFLASHATTENTION_DISABLE_DROPOUT", "-DFLASHATTENTION_DISABLE_ALIBI",
        "-DFLASHATTENTION_DISABLE_SOFTCAP", "-DFLASHATTENTION_DISABLE_UNEVEN_K",
        "-DFLASHATTENTION_DISABLE_LOCAL",
        f"-DSAFESERVE_PAGEMASS={int(observer)}",
        f"-DSAFESERVE_HDIM128={int(128 in hdims)}",
        f"-DSAFESERVE_HDIM256={int(256 in hdims)}",
    ]


def build(name: str, stage_dir: Path, cutlass: Path, out_dir: Path, observer: bool,
          hdims: Sequence[int], archs: Sequence[str]):
    from torch.utils.cpp_extension import load

    out_dir.mkdir(parents=True, exist_ok=True)
    nvcc = ["-O3", "-std=c++17", "--use_fast_math", "--expt-relaxed-constexpr", "--expt-extended-lambda",
            "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            *defines(observer, hdims), *[f"-gencode=arch=compute_{a},code=sm_{a}" for a in archs]]
    sources = [str(API_CPP), str(REDUCE_CU)] + [str(stage_dir / "src" / SPLIT_CU[h]) for h in sorted(hdims)]
    mod = load(name=name, sources=sources, extra_include_paths=[str(stage_dir / "src"), str(cutlass), str(CSRC)],
               extra_cflags=["-O3", "-std=c++17", *defines(observer, hdims)], extra_cuda_cflags=nvcc,
               build_directory=str(out_dir), verbose=False)
    print(f"[safeserve] built {mod.__file__} (instrumented={mod.pagemass_instrumented}, head_dims={list(mod.head_dims)})")
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flash-src", type=Path, required=True, help="vendored csrc/flash_attn tree")
    ap.add_argument("--cutlass", type=Path, help="CUTLASS include directory")
    ap.add_argument("--stage-dir", type=Path, default=CSRC / "_staged")
    ap.add_argument("--out-dir", type=Path, default=CSRC / "_build")
    ap.add_argument("--hdims", default="128,256")
    ap.add_argument("--archs", default="80,89,90")
    ap.add_argument("--stage-only", action="store_true")
    a = ap.parse_args()
    stage(a.flash_src, a.stage_dir)
    if a.stage_only:
        return 0
    if a.cutlass is None:
        ap.error("--cutlass is required to build")
    hdims = [int(x) for x in a.hdims.split(",")]
    archs = [x.strip() for x in a.archs.split(",")]
    build("safeserve_pagemass_observer", a.stage_dir, a.cutlass, a.out_dir / "observer", True, hdims, archs)
    build("safeserve_pagemass_control", a.stage_dir, a.cutlass, a.out_dir / "control", False, hdims, archs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
