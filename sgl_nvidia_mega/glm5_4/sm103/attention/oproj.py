# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Stage 3 (piece 1): o_proj with its weights staged in shared memory while the attention runs.

The stock o_proj (cutlass MXFP8 GEMM, 7.0 us at TP4 R4 in the profile) reads its 25.2 MB (TP4) / 12.6 MB (TP8) of
weights from HBM after the attention has finished. Here every CTA (152, one per SM) bulk-copies its 2-3 tiles of 16
output features x K before ``griddepcontrol.wait``: launched with PDL behind a latency-bound attention, the copies
land while it runs, and after the wait only the activations (the W_UV output, MXFP8 g32 with the swizzled scale
atoms) are read. One K pass computes all of a CTA's tiles (``mma.sync`` m16n8k32 E4M3, per-block scales in FP32, K
over 8 warps, fixed-order cross-warp sum), BF16 out ``[rows, 6144]``.

v0 writes a plain BF16 partial; the in-server unit pushes it into the hop's slots (stock push contract) instead.
No flags, no completion atomic: each CTA stamps its own end (``stamps[16 + cta]``) for the bench.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from ..primitives import ptx_core as core
from ..primitives import ptx_sys as sys_ops
from .front import _frag_e4m3, _frag_scales, ld_cg_v2_u32, pow2_bits

N_OUT = 6144
TILE = 16
GRID = 152
WARPS = 8
THREADS = 32 * WARPS
NT = N_OUT // TILE  # 384
TPC = (NT + GRID - 1) // GRID  # 3 tiles per CTA at most
N_STAMPS = 16 + 3 * GRID  # per CTA: end [16 + c], wait return [16 + GRID + c], weights landed [16 + 2 GRID + c]


def tile_bytes(k_in: int) -> int:
    return TILE * k_in + (k_in // 32) * TILE


class OProjStaged:
    def __init__(self, *, k_in: int = 2048, max_rows: int = 8, use_pdl: bool = True):
        if k_in % (32 * WARPS * 4):
            raise ValueError("k_in: a multiple of 1024")
        if max_rows not in (8, 16):
            raise ValueError("max_rows: 8 or 16")
        self.k_in = k_in
        self.kb = k_in // 32
        self.tb = tile_bytes(k_in)
        self.nb = max_rows // 8
        self.use_pdl = use_pdl
        if TPC * self.tb > 220 * 1024:
            raise ValueError("weights do not fit shared memory")

    @cute.jit
    def __call__(
        self,
        blob: Int64,  # u8 [GRID, TPC * tile_bytes] (pack_oproj_weights)
        x: Int64,  # e4m3 [rows, k_in]
        x_sf: Int64,  # u8 swizzled ue8m0 atoms [k_in / 128, 512]
        out: Int64,  # bf16 [rows, N_OUT]
        stamps: Int64,  # u64 [N_STAMPS]
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(blob, x, x_sf, out, stamps, rows).launch(
            grid=[GRID, 1, 1],
            block=[THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
            max_number_threads=[THREADS, 1, 1],
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(self, blob: Int64, x: Int64, x_sf: Int64, out: Int64, stamps: Int64, rows: Int32):
        NB = self.nb
        KW = self.kb // WARPS
        TB = self.tb
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        tid = Int32(t)
        cta = Int32(b)
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        g = lane // Int32(4)
        q = lane % Int32(4)

        smem = cutlass.utils.SmemAllocator()
        wbuf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout(TPC * TB), byte_alignment=128)
        scratch = smem.allocate_tensor(Float32, cute.make_layout(TPC * WARPS * NB * 32 * 4), byte_alignment=16)
        mbar = smem.allocate_array(Int64, 2)
        w_s = core.shared_address(wbuf.iterator)
        scratch_s = core.shared_address(scratch.iterator)
        bar = core.shared_address(mbar)

        nt = Int32(0)
        for k in cutlass.range_constexpr(TPC):
            if cta + Int32(k * GRID) < Int32(NT):
                nt = nt + Int32(1)
        if tid == Int32(0):
            if cta == Int32(0):
                core.st_global_u64(stamps, sys_ops.globaltimer())
            core.mbarrier_init(bar, 1)
            core.fence_mbarrier_init_release_cluster()
            nbytes = nt * Int32(TB)
            core.mbarrier_arrive_expect_tx(bar, nbytes)
            core.bulk_copy_g2s(w_s, blob + Int64(cta) * Int64(TPC * TB), nbytes, bar)
        core.sync_threads()
        core.pdl_launch_dependents()
        if cutlass.const_expr(self.use_pdl):
            core.pdl_wait()
        if tid == Int32(0):
            core.st_global_u64(stamps + Int64(16 + GRID + cta) * Int64(8), sys_ops.globaltimer())
            if cta == Int32(0):
                core.st_global_u64(stamps + Int64(8), sys_ops.globaltimer())

        kb0 = warp * Int32(KW)
        sxw = []
        for nb in cutlass.range_constexpr(NB):
            cols = []
            for c in cutlass.range_constexpr(2):
                r = cutlass.min(Int32(nb * 8 + c) + q * Int32(2), rows - Int32(1))
                words = []
                for w4 in cutlass.range_constexpr(KW // 4):
                    kt = warp * Int32(KW // 4) + Int32(w4)
                    off = kt * Int32(512) + (r % Int32(32)) * Int32(16) + (r // Int32(32)) * Int32(4)
                    words.append(sys_ops.ld_cg_u32(x_sf + Int64(off)))
                cols.append(words)
            sxw.append(cols)
        xf = []
        for nb in cutlass.range_constexpr(NB):
            r = cutlass.min(Int32(nb * 8) + g, rows - Int32(1))
            xrow = x + Int64(r) * Int64(self.k_in) + Int64(q) * Int64(8) + Int64(kb0) * Int64(32)
            xf.append([ld_cg_v2_u32(xrow + Int64(kk * 32)) for kk in range(KW)])
        core.mbarrier_wait_parity(bar, 0)
        if tid == Int32(0):
            core.st_global_u64(stamps + Int64(16 + 2 * GRID + cta) * Int64(8), sys_ops.globaltimer())
            if cta == Int32(0):
                core.st_global_u64(stamps + Int64(16), sys_ops.globaltimer())

        # one K pass over all of the CTA's tiles (a missing tile's MMAs read whatever its slot holds; discarded)
        acc = [[[Float32(0.0) for _ in range(4)] for _ in range(NB)] for _ in range(TPC)]
        for i in cutlass.range_constexpr(TPC):
            wb = w_s + Int32(i * TB)
            af = []
            sf = []
            for kk in cutlass.range_constexpr(KW):
                kb = kb0 + Int32(kk)
                af.append(core.ld_shared_v4(wb + (kb * Int32(32) + lane) * Int32(16)))
                sf.append(Int32(core.ld_shared_u16(wb + Int32(TILE * self.k_in) + kb * Int32(16) + g * Int32(2))))
            for kk in cutlass.range_constexpr(KW):
                ew = [sf[kk] & Int32(0xFF), (sf[kk] >> Int32(8)) & Int32(0xFF)]
                for nb in cutlass.range_constexpr(NB):
                    zero = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
                    cm = core.mma_m16n8k32_e4m3(af[kk], xf[nb][kk], zero)
                    for e in cutlass.range_constexpr(4):
                        word = sxw[nb][e % 2][kk // 4]
                        ex = Int32(word >> Uint32(8 * (kk % 4))) & Int32(0xFF)
                        s = pow2_bits(ew[e // 2] + ex - Int32(127))
                        acc[i][nb][e] = core.fma_rn(cm[e], s, acc[i][nb][e])
        for i in cutlass.range_constexpr(TPC):
            for nb in cutlass.range_constexpr(NB):
                addr = scratch_s + (((Int32(i * WARPS) + warp) * Int32(NB) + Int32(nb)) * Int32(32) + lane) * Int32(16)
                core.st_shared_v4(addr, [core.f32_bits(acc[i][nb][e]) for e in range(4)])
        core.sync_threads()
        # reduce: thread (i, nb, lane) sums the 8 warps of tile i in order
        if tid < Int32(TPC * NB * 32):
            ti = tid // Int32(NB * 32)
            nbd = (tid // Int32(32)) % Int32(NB)
            ln = tid % Int32(32)
            if ti < nt:
                s4 = [Float32(0.0) for _ in range(4)]
                for w in cutlass.range_constexpr(WARPS):
                    v = core.ld_shared_v4(scratch_s + (((ti * Int32(WARPS) + Int32(w)) * Int32(NB) + nbd) * Int32(32) + ln) * Int32(16))
                    for e in cutlass.range_constexpr(4):
                        s4[e] = s4[e] + core.bits_f32(v[e])
                tile = cta + ti * Int32(GRID)
                gg = ln // Int32(4)
                qq = ln % Int32(4)
                for e in cutlass.range_constexpr(4):
                    n = nbd * Int32(8) + qq * Int32(2) + Int32(e % 2)
                    f = tile * Int32(TILE) + gg + Int32(8 * (e // 2))
                    if n < rows:
                        core.st_global_b16(out + (Int64(n) * Int64(N_OUT) + Int64(f)) * Int64(2), core.cvt_rn_bf16_f32(s4[e]))
        core.sync_threads()
        if tid == Int32(0):
            core.st_global_u64(stamps + Int64(16 + cta) * Int64(8), sys_ops.globaltimer())


def pack_oproj_weights(w, s):
    """w uint8 [N_OUT, k_in] (e4m3 bits), s uint8 [N_OUT, k_in / 32] -> [GRID, TPC * tile_bytes] uint8."""
    import torch

    k_in = w.shape[1]
    tb = tile_bytes(k_in)
    out = torch.zeros(GRID, TPC * tb, dtype=torch.uint8, device=w.device)
    for c in range(GRID):
        for i in range(TPC):
            t = c + i * GRID
            if t < NT:
                r = slice(t * TILE, (t + 1) * TILE)
                out[c, i * tb : (i + 1) * tb] = torch.cat([_frag_e4m3(w[r]), _frag_scales(s[r])])
    return out
