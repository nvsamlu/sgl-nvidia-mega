# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-5.4 back-unit attention: sparse MLA decode over the FP8 top-2048 prefix bank (+ the
128-token window bank of cycle-1 loop slots) with the W_UV fold and an MXFP8 o_proj-input
epilogue, one 16-CTA cluster per row (``csrc/glm54_back_attn.cuh``).

Numerics follow stock SGLang's ``sparse_mla_decode_fp8`` (BF16 query, FP8 KV converted exactly,
FP32 softmax/accumulation; P enters P.V in FP16 here, BF16 there) and its
``bf16_bmm_small_m_mxfp8`` (UE8M0 from the FP32 amax of each 32-wide group).
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

CUH = Path(__file__).resolve().parent / "csrc" / "glm54_back_attn.cuh"
WINDOW = 128
TOPK = 2048
V_HEAD = 256

_modules: Dict[Tuple, Any] = {}
# Front -> back flag handoff (``hand=(counters, head_target, kv_target)``): u32 words [0, 64) per query head,
# 64 the KV rows, 65 the back's own arrival count (its last CTA zeroes all 66 for the next launch).
HAND_WORDS = 66


def module(heads: int, fold: bool, mx: bool, dual: bool, flag: bool = False) -> Any:
    from sglang.kernels.jit.utils import is_arch_support_pdl, make_cpp_args

    from sgl_nvidia_mega.glm5_3.ll import jit

    pdl = bool(is_arch_support_pdl())
    key = (heads, pdl, fold, mx, dual, flag)
    if key not in _modules:
        args = make_cpp_args(heads, pdl, fold, mx, dual, flag)
        cls = f"Glm54BackAttn<{args}>"
        _modules[key] = jit.load(
            "glm54_back_attn",
            str(CUH),
            [("run", f"{cls}::run"), ("smem_bytes", f"{cls}::smem_bytes")],
            marker=tuple(args) if isinstance(args, (list, tuple)) else (args,),
        )
    return _modules[key]


# 16-CTA clusters resident at once at one CTA per SM (cudaOccupancyMaxActiveClusters on GB300, k30).
RESIDENT_CLUSTERS = 7
_SPREAD_SMEM = 116 * 1024  # > half an SM's shared memory: one CTA per SM


def _smem(mod, clusters: int) -> int:
    """Up to RESIDENT_CLUSTERS clusters run one CTA per SM (two co-located CTAs cost 1.4-2 us at R7, k32);
    beyond that the minimum, so that two waves pack."""
    base = int(mod.smem_bytes())
    return max(base, _SPREAD_SMEM) if clusters <= RESIDENT_CLUSTERS else base


def scale_rows(rows: int, cols: int = 8 * V_HEAD) -> int:
    """Bytes of the 128x4 swizzled scale buffer for ``rows`` x ``cols`` (allocate zeroed)."""
    return ((rows + 127) // 128) * 512 * ((cols // 32 + 3) // 4)


def decode(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    *,
    kv_b: Optional[torch.Tensor] = None,
    idx_b: Optional[torch.Tensor] = None,
    vb_proj: Optional[torch.Tensor] = None,
    mx_out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    out: Optional[torch.Tensor] = None,
    bf16_out: bool = True,
    q_rope: Optional[torch.Tensor] = None,
    cluster_heads: int = 8,
    hand: Optional[Tuple[torch.Tensor, int, int]] = None,
    dbg: Optional[torch.Tensor] = None,
):
    """q [rows, H, 576] bf16 (or the absorbed nope [rows, H, >=512] with ``q_rope`` [rows, H, 64]); kv [slots, 576] e4m3; indices [rows, >=2048] int32; seq_lens [>=rows]
    int32; kv_b/idx_b: the window bank (dual); vb_proj [8, 256, 512] bf16 (fold); mx_out
    (q_out [rows, 2048] e4m3, sf_out zeroed swizzled scales) for the MXFP8 epilogue.
    ``hand`` = (int32 counters [>= 66], head_target, kv_target): instead of the PDL dependency wait, every CTA
    acquire-spins until counters[h] >= head_target for its heads and counters[64] >= kv_target (the producer counts
    each finished piece with a release add), then waits on the producer grid only at its end.
    Returns ``out`` ([rows, H, 512] bf16, or the fold's [rows, 2048] bf16; None when
    ``mx_out`` is given and ``bf16_out`` is False)."""
    import math

    rows, heads = q.shape[0], q.shape[1]
    fold = vb_proj is not None
    mx = mx_out is not None
    dual = kv_b is not None
    if heads % 8:
        raise ValueError(f"glm54 back attention: heads {heads} not a multiple of 8")
    # Clusters hold 8 heads (the measured best at R <= 7 for 16 heads too); the 16-head cluster
    # instance stays available through ``cluster_heads=16`` for the plain (non-fold) path.
    if hand is not None and (hand[0].dtype != torch.int32 or hand[0].numel() < HAND_WORDS):
        raise ValueError(f"hand counters: int32 [>= {HAND_WORDS}]")
    mod = module(cluster_heads, fold, mx, dual, hand is not None)
    if out is None:
        if fold and mx and not bf16_out:
            out = q.new_empty((0, 0), dtype=torch.bfloat16)
        elif fold:
            out = q.new_empty((rows, heads * V_HEAD), dtype=torch.bfloat16)
        else:
            out = q.new_empty((rows, heads, 512), dtype=torch.bfloat16)
    dummy_i = indices
    q_out, sf_out = mx_out if mx else (kv, kv)
    mod.run(
        out,
        q,
        q if q_rope is None else q_rope,
        kv,
        indices,
        seq_lens,
        kv_b if dual else kv,
        idx_b if dual else dummy_i,
        vb_proj if fold else q,
        q_out,
        sf_out,
        hand[0] if hand is not None else indices,
        hand[1] if hand is not None else 0,
        hand[2] if hand is not None else 0,
        dbg if dbg is not None else (hand[0] if hand is not None else indices),
        sm_scale * math.log2(math.e),
        1.0,
        _smem(mod, rows * (heads // cluster_heads)),
    )
    return out if out.numel() else None
