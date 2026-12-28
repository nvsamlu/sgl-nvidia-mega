# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Routed-expert predictor for the speculative L2 prefetch (stage 2a).

Before a layer's attention runs, predict the experts its MoE will route to from the pre-attention residual ``h``
(the stream the MoE's input is ``h + attn_out`` of): ``score_e = sigmoid(w_e . (rmsnorm(h) * gamma_post)) + bias_e``
with the layer's own router ``w`` ([E, H] BF16), its ``post_attention_layernorm`` weight ``gamma_post`` and its
correction bias, then the top-``topk`` per row (one expert group, as GLM-5.4 routes). Its output only steers L2
prefetches, so its arithmetic is free (FP32 FMAs in any order, ``rsqrt.approx``, ``ex2.approx``).

One launch: ``E / experts_per_cta`` CTAs, one warp per expert, every warp folding all rows (``rows <= max_rows``;
rows past ``rows`` read row ``rows - 1`` and are not written). Each CTA writes its experts' scores to ``scores``
([max_rows, E] FP32), counts itself in ``counter`` (acq_rel); the last CTA selects each row's top-``topk`` (warp
argmax, ties to the lower id) and writes them **rank-major** to ``out_ids`` (``out_ids[k * rows + r]``: every row's
top-1, then every row's top-2, ...), so a prefetch budget truncates the lowest-ranked predictions first, then resets
``counter`` to 0 for the next launch (graph replays).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from ..primitives import ptx_core as core
from ..primitives import ptx_sys as sys_ops

LOG2E = 1.4426950408889634


@core.ptx_arith(Int32)
def min_s32(a, b):
    return "min.s32 $0, $1, $2;", "=r,r,r", (Int32(a), Int32(b))


@core.ptx_arith((Float32, Int32))
def argmax_step(val, idx, oval, oidx):
    """(val, idx) of the better of two candidates: the greater value, the lower id on a tie."""
    code = (
        "{ .reg .pred p, q, e; "
        "setp.gt.f32 p, $4, $2; setp.eq.f32 e, $4, $2; setp.lt.s32 q, $5, $3; "
        "and.pred q, q, e; or.pred p, p, q; "
        "selp.f32 $0, $4, $2, p; selp.b32 $1, $5, $3, p; }"
    )
    return code, "=f,=r,f,r,f,r", (val, Int32(idx), oval, Int32(oidx))


@core.ptx_arith(Float32)
def drop_if(val, idx, target):
    """-inf when ``idx == target``, else ``val``."""
    code = "{ .reg .pred p; setp.eq.s32 p, $2, $3; selp.f32 $0, 0fFF800000, $1, p; }"
    return code, "=f,f,r,r", (val, Int32(idx), Int32(target))


def _static_smem_i32(n: int):
    ptr = cute.arch.alloc_smem(Int32, n, 16)
    return cute.make_tensor(ptr, cute.make_layout((n,)))


class RouterPredict:
    def __init__(
        self,
        *,
        hidden: int = 6144,
        experts: int = 256,
        topk: int = 8,
        max_rows: int = 16,
        experts_per_cta: int = 8,
        eps: float = 1e-5,
        use_pdl: bool = False,
    ):
        if hidden % 256:
            raise ValueError("hidden must be a multiple of 256 (32 lanes x 8 bf16)")
        if experts % experts_per_cta or experts % 32:
            raise ValueError("experts must be a multiple of 32 and of experts_per_cta")
        if topk > experts // 32 * 32:
            raise ValueError("topk too large")
        self.hidden = hidden
        self.experts = experts
        self.topk = topk
        self.max_rows = max_rows
        self.epc = experts_per_cta
        self.threads = 32 * experts_per_cta
        self.n_cta = experts // experts_per_cta
        self.eps = eps
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        h: Int64,  # bf16 [rows, h_stride]: the pre-attention residual
        h_stride: Int64,  # elements
        gamma: Int64,  # bf16 [H]: post_attention_layernorm.weight
        w: Int64,  # bf16 [E, H]: the router (mlp.gate.weight)
        bias: Int64,  # fp32 [E]: mlp.gate.e_score_correction_bias
        scores: Int64,  # fp32 [max_rows, E] scratch
        counter: Int64,  # u32, 0 between launches
        out_ids: Int64,  # int32 [topk * rows], rank-major
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(h, h_stride, gamma, w, bias, scores, counter, out_ids, rows).launch(
            grid=[self.n_cta, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=self.use_pdl
        )

    @cute.kernel
    def kernel(
        self,
        h: Int64,
        h_stride: Int64,
        gamma: Int64,
        w: Int64,
        bias: Int64,
        scores: Int64,
        counter: Int64,
        out_ids: Int64,
        rows: Int32,
    ):
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        tid = Int32(t)
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        e = Int32(b) * Int32(self.epc) + warp
        last = _static_smem_i32(4)
        H = self.hidden
        E = self.experts
        R = self.max_rows

        # the router row of this warp's expert and gamma are constant: read them before the dependency wait
        if cutlass.const_expr(self.use_pdl):
            core.pdl_wait()
        row_of = [min_s32(Int32(r), rows - Int32(1)) for r in range(R)]
        acc = [Float32(0.0) for _ in range(R)]
        ss = [Float32(0.0) for _ in range(R)]
        for i in cutlass.range_constexpr(H // 256):
            v = lane + Int32(32 * i)  # 16-byte vector index along H
            wv = core.ld_global_nc_v4(w + (Int64(e) * Int64(H) + Int64(v) * Int64(8)) * Int64(2))
            gv = core.ld_global_nc_v4(gamma + Int64(v) * Int64(16))
            wg = []
            for q in cutlass.range_constexpr(4):
                w0, w1 = core.bf16x2_to_f32x2(wv[q])
                g0, g1 = core.bf16x2_to_f32x2(gv[q])
                wg.append(w0 * g0)
                wg.append(w1 * g1)
            for r in cutlass.range_constexpr(R):
                hv = core.ld_global_v4(h + (Int64(row_of[r]) * h_stride + Int64(v) * Int64(8)) * Int64(2))
                for q in cutlass.range_constexpr(4):
                    x0, x1 = core.bf16x2_to_f32x2(hv[q])
                    acc[r] = core.fma_rn(x0, wg[2 * q], acc[r])
                    acc[r] = core.fma_rn(x1, wg[2 * q + 1], acc[r])
                    ss[r] = core.fma_rn(x0, x0, ss[r])
                    ss[r] = core.fma_rn(x1, x1, ss[r])
        for r in cutlass.range_constexpr(R):
            for k in cutlass.range_constexpr(5):
                acc[r] = acc[r] + cute.arch.shuffle_sync_bfly(acc[r], 16 >> k)
                ss[r] = ss[r] + cute.arch.shuffle_sync_bfly(ss[r], 16 >> k)
        be = core.ld_global_nc_f32(bias + Int64(e) * Int64(4))
        for r in cutlass.range_constexpr(R):
            inv = core.rsqrt_approx(ss[r] * Float32(1.0 / H) + Float32(self.eps))
            logit = acc[r] * inv
            sig = core.div_full(Float32(1.0), Float32(1.0) + core.ex2_approx(logit * Float32(-LOG2E)))
            if (lane == Int32(0)) & (Int32(r) < rows):
                core.st_global_f32(scores + (Int64(r) * Int64(E) + Int64(e)) * Int64(4), sig + be)

        # the last CTA to finish selects the top-k of every row
        sys_ops.fence_acq_rel_gpu()
        core.sync_threads()
        if tid == Int32(0):
            prev = sys_ops.atom_add_acq_rel_gpu_u32(counter, Uint32(1))
            last[0] = Int32(0)
            if prev == Uint32(self.n_cta - 1):
                last[0] = Int32(1)
        core.sync_threads()
        if last[0] == Int32(1):
            sys_ops.fence_acq_rel_gpu()
            per_lane = E // 32
            for rr in cutlass.range_constexpr((R + self.epc - 1) // self.epc):
                r = warp + Int32(rr * self.epc)
                src = min_s32(r, rows - Int32(1))
                s = [
                    core.bits_f32(
                        sys_ops.ld_cg_u32(scores + (Int64(src) * Int64(E) + Int64(lane + Int32(32 * j))) * Int64(4))
                    )
                    for j in range(per_lane)
                ]
                for k in cutlass.range_constexpr(self.topk):
                    bv = s[0]
                    bi = lane
                    for j in cutlass.range_constexpr(1, per_lane):
                        bv, bi = argmax_step(bv, bi, s[j], lane + Int32(32 * j))
                    for o in cutlass.range_constexpr(5):
                        ov = cute.arch.shuffle_sync_bfly(bv, 16 >> o)
                        oi = cute.arch.shuffle_sync_bfly(bi, 16 >> o)
                        bv, bi = argmax_step(bv, bi, ov, oi)
                    if (lane == Int32(0)) & (r < rows):
                        core.st_global_u32(out_ids + (Int64(k) * Int64(rows) + Int64(r)) * Int64(4), Uint32(bi))
                    for j in cutlass.range_constexpr(per_lane):
                        s[j] = drop_if(s[j], bi, lane + Int32(32 * j))
            if tid == Int32(0):
                sys_ops.st_relaxed_gpu_u32(counter, Uint32(0))
        if cutlass.const_expr(self.use_pdl):
            core.pdl_launch_dependents()
