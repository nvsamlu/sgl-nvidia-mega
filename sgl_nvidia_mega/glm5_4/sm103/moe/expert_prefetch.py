# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Speculative routed-expert L2 prefetch (stage 2a of the GLM-5.4 plan) and a bandwidth-bound expert reader.

``ExpertL2Prefetch``: ``slices`` CTAs per entry of an expert-id list (any order, duplicates and ids outside this
rank's experts allowed; CTA ``(i, s)`` takes chunks ``s, s + slices, ...``, so the issue spreads over many SMs' TMA
units: one SM issues bulk prefetches at only ~0.1 TB/s, measured). A CTA whose id is valid, local (``lo <= id < lo + n_local``), first in the list (no equal id at a
lower position) and placed before ``max_pos`` issues ``cp.async.bulk.prefetch.L2`` for that expert's slice of up to
four weight regions (per-rank W13, its scales, W2, its scales), ``CHUNK`` bytes per instruction, with an L2
``evict_last`` policy so the lines outlive the attention chain's own weight streams until the MoE reads them. The
prefetches are hints: no output depends on them, so the MoE that follows is bit-identical with or without them. The
caller orders the list by priority (the predictor writes rank-major: every row's top-1, then every row's top-2, ...),
and ``max_pos`` bounds the bytes to what the L2 can hold.

``StreamReadExperts``: reads every byte of the listed experts' regions with 16-byte loads and folds them into one
word per CTA: the pure-bandwidth stand-in for an MoE kernel in the stage 2a bench (it measures how much an L2-resident
expert set speeds up a reader, independent of any MoE kernel's own efficiency).

Region layout: region ``r`` of local expert ``e`` starts at ``base_r + e * stride_r`` and spans ``region_bytes[r]``
bytes (a multiple of 16), the layout of a ``[E, ...]`` tensor whose expert slices are contiguous.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32

from ..primitives import ptx_core as core
from ..primitives import ptx_sys as sys_ops

CHUNK = 32768  # bytes per bulk prefetch instruction (GLM-5.3's shared-expert L2 staging uses the same)
MAX_REGIONS = 4


def _static_smem_i32(n: int):
    ptr = cute.arch.alloc_smem(Int32, n, 16)
    return cute.make_tensor(ptr, cute.make_layout((n,)))


def _regions(region_bytes) -> tuple:
    rb = tuple(int(b) for b in region_bytes)
    if not 1 <= len(rb) <= MAX_REGIONS:
        raise ValueError(f"1 to {MAX_REGIONS} regions, got {len(rb)}")
    for b in rb:
        if b <= 0 or b % 16:
            raise ValueError(f"region bytes must be a positive multiple of 16, got {b}")
        if b >= 2**31:
            raise ValueError(f"region of {b} bytes: one expert's region must stay below 2 GiB")
    return rb + (0,) * (MAX_REGIONS - len(rb))


class ExpertL2Prefetch:
    """L2 prefetch of the per-rank weight slices of listed experts (see the module docstring)."""

    def __init__(self, region_bytes, *, threads: int = 128, evict_last: bool = True, use_pdl: bool = False):
        self.region_bytes = _regions(region_bytes)
        self.threads = threads
        self.evict_last = evict_last
        self.use_pdl = use_pdl

    def bytes_per_expert(self) -> int:
        return sum(self.region_bytes)

    @cute.jit
    def __call__(
        self,
        ids: Int64,  # int32 [n_ids] global expert ids
        n_ids: Int32,
        slices: Int32,  # CTAs per expert
        max_pos: Int32,  # only positions < max_pos are prefetched (L2 budget)
        lo: Int32,  # first local expert id
        n_local: Int32,
        base0: Int64,
        stride0: Int64,
        base1: Int64,
        stride1: Int64,
        base2: Int64,
        stride2: Int64,
        base3: Int64,
        stride3: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            ids, slices, max_pos, lo, n_local, base0, stride0, base1, stride1, base2, stride2, base3, stride3
        ).launch(grid=[n_ids, slices, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=self.use_pdl)

    @cute.jit
    def issue(self, base: Int64, stride: Int64, local: Int32, tid: Int32, s: Int32, slices: Int32,
              nbytes: cutlass.Constexpr[int]):
        """This thread's share of this CTA's chunks of one region (chunks s, s + slices, ...)."""
        n_chunks = (nbytes + CHUNK - 1) // CHUNK
        src = base + Int64(local) * stride
        if cutlass.const_expr(self.evict_last):
            policy = core.l2_policy("evict_last")
            for c in cutlass.range(s + tid * slices, n_chunks, self.threads * slices, unroll=1):
                off = c * CHUNK
                size = Int32(CHUNK)
                if off + CHUNK > nbytes:
                    size = Int32(nbytes) - off
                core.bulk_prefetch_l2(src + Int64(off), size, policy)
        else:
            for c in cutlass.range(s + tid * slices, n_chunks, self.threads * slices, unroll=1):
                off = c * CHUNK
                size = Int32(CHUNK)
                if off + CHUNK > nbytes:
                    size = Int32(nbytes) - off
                core.bulk_prefetch_l2(src + Int64(off), size)

    @cute.kernel
    def kernel(
        self,
        ids: Int64,
        slices: Int32,
        max_pos: Int32,
        lo: Int32,
        n_local: Int32,
        base0: Int64,
        stride0: Int64,
        base1: Int64,
        stride1: Int64,
        base2: Int64,
        stride2: Int64,
        base3: Int64,
        stride3: Int64,
    ):
        t, _, _ = cute.arch.thread_idx()
        b, bs, _ = cute.arch.block_idx()
        tid = Int32(t)
        pos = Int32(b)
        s = Int32(bs)
        flag = _static_smem_i32(4)

        if cutlass.const_expr(self.use_pdl):
            core.pdl_wait()
        mine = core.ld_global_s32(ids + Int64(pos) * Int64(4))
        # first occurrence: no equal id at a lower position
        dup = Int32(0)
        for j in cutlass.range(tid, pos, self.threads, unroll=1):
            if core.ld_global_s32(ids + Int64(j) * Int64(4)) == mine:
                dup = Int32(1)
        if tid == Int32(0):
            flag[0] = Int32(0)
        core.sync_threads()
        if dup != Int32(0):
            flag[0] = Int32(1)
        core.sync_threads()
        local = mine - lo
        take = (flag[0] == Int32(0)) & (local >= Int32(0)) & (local < n_local) & (pos < max_pos)
        if take:
            if cutlass.const_expr(self.region_bytes[0] > 0):
                self.issue(base0, stride0, local, tid, s, slices, self.region_bytes[0])
            if cutlass.const_expr(self.region_bytes[1] > 0):
                self.issue(base1, stride1, local, tid, s, slices, self.region_bytes[1])
            if cutlass.const_expr(self.region_bytes[2] > 0):
                self.issue(base2, stride2, local, tid, s, slices, self.region_bytes[2])
            if cutlass.const_expr(self.region_bytes[3] > 0):
                self.issue(base3, stride3, local, tid, s, slices, self.region_bytes[3])
        if cutlass.const_expr(self.use_pdl):
            core.pdl_launch_dependents()


class StreamReadExperts:
    """Bandwidth-bound reader of the listed local experts' regions (bench consumer; see the module docstring).

    Grid ``(n_experts, slices)``: CTA ``(i, s)`` reads chunks ``s, s + slices, ...`` of every region of local expert
    ``ids[i]``; each warp writes the XOR of every word its lanes read to ``out[(i * slices + s) * warps + warp]``
    (``out`` holds ``n_experts * slices * threads / 32`` words). ``ids`` must hold distinct local ids (the bench
    dedups on the host)."""

    def __init__(self, region_bytes, *, threads: int = 256, unroll: int = 8, evict_last: bool = False):
        self.region_bytes = _regions(region_bytes)
        self.evict_last = evict_last  # loads carry an L2 evict_last policy: a load-based L2 prefetch
        self.threads = threads
        self.unroll = unroll
        self.tile = threads * 16 * unroll  # bytes one CTA reads per iteration
        if CHUNK % self.tile:
            raise ValueError(f"CHUNK {CHUNK} must be a multiple of the CTA tile {self.tile}")

    @cute.jit
    def __call__(
        self,
        ids: Int64,
        n_experts: Int32,
        slices: Int32,
        out: Int64,
        base0: Int64,
        stride0: Int64,
        base1: Int64,
        stride1: Int64,
        base2: Int64,
        stride2: Int64,
        base3: Int64,
        stride3: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(ids, slices, out, base0, stride0, base1, stride1, base2, stride2, base3, stride3).launch(
            grid=[n_experts, slices, 1], block=[self.threads, 1, 1], stream=stream
        )

    @cute.jit
    def read_region(self, acc: Uint32, base: Int64, stride: Int64, local: Int32, s: Int32, slices: Int32,
                    tid: Int32, nbytes: cutlass.Constexpr[int]):
        n_chunks = (nbytes + CHUNK - 1) // CHUNK
        src = base + Int64(local) * stride
        policy = core.l2_policy("evict_last")
        for c in cutlass.range(s, n_chunks, slices, unroll=1):
            for it in cutlass.range_constexpr(CHUNK // self.tile):
                for u in cutlass.range_constexpr(self.unroll):
                    off = Int64(c) * CHUNK + Int64(it * self.tile + u * self.threads * 16) + Int64(tid) * 16
                    if off < Int64(nbytes):
                        if cutlass.const_expr(self.evict_last):
                            w0, w1, w2, w3 = sys_ops.ld_nc_hint_v4_u32(src + off, policy)
                        else:
                            w0, w1, w2, w3 = core.ld_global_nc_v4(src + off)
                        acc = acc ^ w0 ^ w1 ^ w2 ^ w3
        return acc

    @cute.kernel
    def kernel(
        self,
        ids: Int64,
        slices: Int32,
        out: Int64,
        base0: Int64,
        stride0: Int64,
        base1: Int64,
        stride1: Int64,
        base2: Int64,
        stride2: Int64,
        base3: Int64,
        stride3: Int64,
    ):
        t, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        tid = Int32(t)
        i = Int32(bx)
        s = Int32(by)
        local = core.ld_global_s32(ids + Int64(i) * Int64(4))
        acc = Uint32(0)
        if cutlass.const_expr(self.region_bytes[0] > 0):
            acc = self.read_region(acc, base0, stride0, local, s, slices, tid, self.region_bytes[0])
        if cutlass.const_expr(self.region_bytes[1] > 0):
            acc = self.read_region(acc, base1, stride1, local, s, slices, tid, self.region_bytes[1])
        if cutlass.const_expr(self.region_bytes[2] > 0):
            acc = self.read_region(acc, base2, stride2, local, s, slices, tid, self.region_bytes[2])
        if cutlass.const_expr(self.region_bytes[3] > 0):
            acc = self.read_region(acc, base3, stride3, local, s, slices, tid, self.region_bytes[3])
        # every lane's loads stay live: XOR across the warp, one word per warp
        for k in cutlass.range_constexpr(5):
            acc = acc ^ cute.arch.shuffle_sync_bfly(acc, 16 >> k)
        warps = self.threads // 32
        if tid % Int32(32) == Int32(0):
            slot = (Int64(i) * Int64(slices) + Int64(s)) * Int64(warps) + Int64(tid // Int32(32))
            core.st_global_u32(out + slot * Int64(4), acc)
