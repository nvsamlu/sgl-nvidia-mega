# SPDX-License-Identifier: Apache-2.0
"""attnk-2 a1-lite: plmk-2's fused back pair (back_tc.BackTc: W_UV + MXFP8 + o_proj + one-shot push) fed by the decode
attention through a Lamport buffer instead of a PDL grid boundary.

The attention (sglang ``glm_loop_fp8_sparse_decode`` run_lamport, the stock kernel with its output stores retargeted)
writes its bf16 output words with st.relaxed.gpu into half ``ph`` of ``att`` [2][16][heads][512] (0xFFFFFFFF =
empty), ``ph`` = bit 0 of the high word of ``tctr`` read after its PDL wait. This kernel:
  * puts the V CTAs first (blk 0..NV-1; O = blk - NV, clusters of 2 unchanged), so they land on the SMs free beside
    the attention's 96 CTAs with their W_UV slab preloaded;
  * reads the X / XS phase and re-arms the other X / XS halves at entry, and commits xctr there (BackTc_n launches
    only after every attention CTA passed its PDL wait, so BackTc_{n-1} is complete: the property stock relies on);
  * V CTAs (only they: an O CTA resident only after the attention exits may see tctr already flipped) read the att
    phase, re-arm the other att half, poll att[ph] (every 32-bit word non-empty) instead of a PDL wait + plain loads,
    then commit tctr after a CTA-wide barrier (the flip follows every attention CTA's phase read: each V CTA reads
    all of them);
  * O CTAs poll X as stock (``o_wait``: griddepcontrol.wait first, so they do not spin through the attention);
  * every CTA ends with griddepcontrol.wait, so this grid completes only after the attention grid (chain property).
Arithmetic, partition, pushed bytes: back_tc's (o_role is reused unchanged; v_role differs only in its input poll and
the commit). Options: ``opref`` = number of leading O CTAs assumed resident early; V CTAs L2-prefetch the weight slabs
of the rest during the attention. ``backoff`` = ns slept between V poll rounds (0 = spin). ``skew`` = fuzz build: every
CTA spins skew[blk] ns before its role work.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass.memory import SmemAllocator

from sgl_nvidia_mega.glm5_3.sm103.primitives import ptx_tc as T
from sgl_nvidia_mega.glm5_3.sm103.primitives.ptx_core import ptx_op
from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_core as core
from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_sys as sys_ops

from . import tc_ptx as P
from .back_tc import (MB_ACCF, MB_BFULL, MB_RFULL, MB_TMEM, MB_VFULL, MB_WFULL, OUT_PLAIN, OUT_PUSH, TMEM_COLS,
                      TOK_MAX, BackCfg, BackRunner, BackTc)
from .pingpong_tc import BLKB, NO, SLOT, THREADS

__all__ = ["BackTcLite", "BackLiteRunner", "OUT_PLAIN", "OUT_PUSH"]

ATT_ROWS = 16
_POLL_B = {}


def _poll_backoff_code(n: int, ns: int):
    nw = 4 * n
    lines = ["{", ".reg .pred p, q;", ".reg .u64 t0, t1;", "mov.u64 t0, %globaltimer;", "PT4P_${:uid}:"]
    for i in range(n):
        lines.append(f"ld.relaxed.gpu.global.v4.u32 {{${4 * i}, ${4 * i + 1}, ${4 * i + 2}, ${4 * i + 3}}}, "
                     f"[${nw + i}];")
    lines.append("setp.eq.u32 p, $0, 0xffffffff;")
    for w in range(1, nw):
        lines.append(f"setp.eq.or.u32 p, ${w}, 0xffffffff, p;")
    lines += ["@!p bra PT4D_${:uid};", f"nanosleep.u32 {ns};", "mov.u64 t1, %globaltimer;", "sub.u64 t1, t1, t0;",
              f"setp.gt.u64 q, t1, {P.DEADLINE_NS};", "@q trap;", "bra PT4P_${:uid};", "PT4D_${:uid}:", "}"]
    return "\n".join(lines), nw


def poll_v4_backoff(addrs, ns: int):
    """tc_ptx.poll_v4(addrs, True) with a nanosleep of ``ns`` between rounds."""
    n = len(addrs)
    key = (n, ns)
    if key not in _POLL_B:
        code, nw = _poll_backoff_code(n, ns)

        @ptx_op(tuple([Uint32] * nw))
        def _op(*a, _code=code, _nw=nw, _n=n):
            return _code, ",".join(["=r"] * _nw + ["l"] * _n), tuple(Int64(x) for x in a)

        _POLL_B[key] = _op
    out = _POLL_B[key](*addrs)
    return list(out) if isinstance(out, (tuple, list)) else [out]


class BackTcLite(BackTc):
    def __init__(self, cfg: BackCfg, out_mode: int = OUT_PUSH, world: int = 8, mcast: bool = False,
                 o_wait: bool = True, opref: int = 0, backoff: int = 0, skew: bool = False):
        super().__init__(cfg, out_mode, world, mcast)
        self.o_wait = o_wait
        self.opref = opref
        self.backoff = backoff
        self.skew = skew
        self.att_half = ATT_ROWS * cfg.heads * 512 * 2  # bytes of one att half

    @cute.jit
    def __call__(self, wo: Int64, wv: Int64, att: Int64, rows: Int32, xb: Int64, xsb: Int64, xctr: Int64,
                 tctr: Int64, yout: Int64, peers: Int64, mc: Int64, actr: Int64, slot_bytes: Int32, rank: Int32,
                 skew: Int64, stream: cuda.CUstream):
        self.kernel(wo, wv, att, rows, xb, xsb, xctr, tctr, yout, peers, mc, actr, slot_bytes, rank,
                    skew).launch(grid=[self.c.grid, 1, 1], block=[THREADS, 1, 1], cluster=[2, 1, 1], stream=stream,
                                 use_pdl=True, min_blocks_per_mp=1)

    # ------------------------------------------------------------------ role V (input from the att Lamport half)

    @cute.jit
    def v_role_lite(self, base: Int32, xin: Int64, rows: Int32, xl: Int64, xsl: Int64, tctr: Int64, j: Int32,
                    tid: Int32, warp: Int32, lane: Int32):
        """back_tc.BackTc.v_role with the attention rows polled as Lamport words (stock layout [16][heads][512]) and
        the tctr commit after the first CTA-wide barrier past the poll."""
        C = self.c
        TOK = C.tok
        NB = C.nb
        VT = C.vt
        VG = C.vg
        s_row = C.heads * 512
        s_head = 512
        mb = base
        vring = base + Int32(C.off_vring)
        red = base + Int32(C.off_red)
        sout = base + Int32(C.off_out)
        sx = base + Int32(C.off_x)
        sxs = base + Int32(C.off_xs)
        g0 = j * Int32(VG)
        head = g0 // Int32(8)
        kw = warp
        g = lane // Int32(4)
        q4 = lane % Int32(4)
        addrs = []
        for nb in cutlass.range_constexpr(NB):
            t = Int32(nb * 8) + g
            tc = t
            if t >= rows:
                tc = rows - Int32(1)
            for c in cutlass.range_constexpr(2):
                addrs.append(xin + (Int64(tc) * Int64(s_row) + Int64(head) * Int64(s_head)
                                    + Int64(kw * Int32(64) + Int32(c * 32) + q4 * Int32(8))) * Int64(2))
        if cutlass.const_expr(self.backoff > 0):
            xw = poll_v4_backoff(addrs, self.backoff)
        else:
            xw = P.poll_v4(addrs, True)
        core.mbarrier_wait_parity(mb + Int32(MB_VFULL), Int32(0))
        st = vring
        for ti in cutlass.range_constexpr(VT):
            acc = [[Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)] for _ in range(NB)]
            for c in cutlass.range_constexpr(2):
                wb = st + ((((Int32(ti * 8) + kw) * Int32(2) + Int32(c)) * Int32(2)) * Int32(32) + lane) * Int32(16)
                lo = P.ld_shared_v4_u32(wb)
                hi = P.ld_shared_v4_u32(wb + Int32(512))
                for nb in cutlass.range_constexpr(NB):
                    x0 = xw[4 * (nb * 2 + c)]
                    x1 = xw[4 * (nb * 2 + c) + 1]
                    x2 = xw[4 * (nb * 2 + c) + 2]
                    x3 = xw[4 * (nb * 2 + c) + 3]
                    a1 = core.mma_m16n8k16_bf16((lo[0], hi[0], lo[1], hi[1]), (x0, x1), tuple(acc[nb]))
                    a2 = core.mma_m16n8k16_bf16((lo[2], hi[2], lo[3], hi[3]), (x2, x3), a1)
                    acc[nb] = [a2[0], a2[1], a2[2], a2[3]]
            rb = red + ((Int32(ti * 8) + kw) * Int32(16)) * Int32(TOK * 4)
            for nb in cutlass.range_constexpr(NB):
                tk = Int32(nb * 8) + Int32(2) * q4
                P.st_shared_v2_f32(rb + (g * Int32(TOK) + tk) * Int32(4), acc[nb][0], acc[nb][1])
                P.st_shared_v2_f32(rb + ((g + Int32(8)) * Int32(TOK) + tk) * Int32(4), acc[nb][2], acc[nb][3])
        core.sync_threads()
        # every thread of this CTA has read its att words: every attention CTA has read its phase -> commit tctr
        if tid == Int32(0):
            inc = Int64(1)
            if j == Int32(0):
                inc = Int64((1 << 32) - (C.nv - 1))
            P.red_add_u64(tctr, inc)
        NQ = VT * 16 * (TOK // 4)
        for e0 in cutlass.range_constexpr((NQ + THREADS - 1) // THREADS):
            e = tid + Int32(e0 * THREADS)
            if e < Int32(NQ):
                ti = e // Int32(16 * (TOK // 4))
                rem = e % Int32(16 * (TOK // 4))
                col = rem // Int32(TOK // 4)
                t4 = rem % Int32(TOK // 4)
                sacc = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                for k in cutlass.range_constexpr(8):
                    pv = P.ld_shared_v4_f32(red + (((ti * Int32(8) + Int32(k)) * Int32(16) + col) * Int32(TOK)
                                                   + t4 * Int32(4)) * Int32(4))
                    for u in cutlass.range_constexpr(4):
                        sacc[u] = core.add_rn(sacc[u], pv[u])
                gi = ti // Int32(2)
                cg = (ti % Int32(2)) * Int32(16) + col
                for u in cutlass.range_constexpr(4):
                    core.st_shared_f32(sout + ((gi * Int32(TOK) + t4 * Int32(4) + Int32(u)) * Int32(32) + cg)
                                       * Int32(4), P.bf16_round(sacc[u]))
        core.sync_threads()
        for i0 in cutlass.range_constexpr((VG * TOK) // 8):
            rr = kw + Int32(8 * i0)
            gi = rr // Int32(TOK)
            t = rr % Int32(TOK)
            val = core.ld_shared_f32(sout + ((gi * Int32(TOK) + t) * Int32(32) + lane) * Int32(4))
            a = core.abs_f32(val)
            for sh in cutlass.range_constexpr(5):
                a = core.max_f32(a, cute.arch.shuffle_sync_bfly(a, 1 << sh))
            sf, inv = P.ue8m0_stock(a)
            P.st_shared_u8(sx + (gi * Int32(TOK) + t) * Int32(32) + lane, P.e4m3_byte(val, inv))
            if lane == Int32(0):
                P.st_shared_u8(sxs + gi * Int32(32) + t, sf)
        core.sync_threads()
        if tid < Int32(VG * TOK * 2):
            gi = tid // Int32(2 * TOK)
            t = (tid // Int32(2)) % Int32(TOK)
            hf = tid % Int32(2)
            wv4 = P.ld_shared_v4_u32(sx + (gi * Int32(TOK) + t) * Int32(32) + hf * Int32(16))
            P.st_relaxed_v4(xl + Int64(t * Int32(C.k_o) + (g0 + gi) * Int32(32) + hf * Int32(16)),
                            wv4[0], wv4[1], wv4[2], wv4[3])
        elif tid >= Int32(THREADS - 2 * VG):
            u = tid - Int32(THREADS - 2 * VG)
            gi = u // Int32(2)
            hf = u % Int32(2)
            wv4 = P.ld_shared_v4_u32(sxs + gi * Int32(32) + hf * Int32(16))
            P.st_relaxed_v4(xsl + Int64((g0 + gi) * Int32(32) + hf * Int32(16)), wv4[0], wv4[1], wv4[2], wv4[3])

    # ------------------------------------------------------------------ kernel

    @cute.kernel
    def kernel(self, wo: Int64, wv: Int64, att: Int64, rows: Int32, xb: Int64, xsb: Int64, xctr: Int64,
               tctr: Int64, yout: Int64, peers: Int64, mc: Int64, actr: Int64, slot_bytes: Int32, rank: Int32,
               skew: Int64):
        C = self.c
        NV = C.nv
        t_, _, _ = cute.arch.thread_idx()
        b_, _, _ = cute.arch.block_idx()
        tid = Int32(t_)
        blk = Int32(b_)
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        sm = SmemAllocator().allocate_tensor(Uint8, cute.make_layout(C.smem), 1024)
        base = Int32(sm.iterator.toint())
        mb = base
        is_v = blk < Int32(NV)
        is_o = blk >= Int32(NV)
        ob = blk - Int32(NV)
        if tid == Int32(0):
            if is_o:
                for s in cutlass.range_constexpr(C.kbl):
                    core.mbarrier_init(mb + Int32(MB_WFULL + 8 * s), 1)
                for qq in cutlass.range_constexpr(4):
                    core.mbarrier_init(mb + Int32(MB_BFULL + 8 * qq), 1)
                core.mbarrier_init(mb + Int32(MB_ACCF), 1)
                core.mbarrier_init(mb + Int32(MB_RFULL), 1)
                core.mbarrier_arrive_expect_tx(mb + Int32(MB_RFULL), Int32(64 * C.tok * 4))
            else:
                core.mbarrier_init(mb + Int32(MB_VFULL), 1)
                for u in cutlass.range_constexpr(C.v_xs // 4):
                    core.st_shared_u32(base + Int32(C.off_xs + 4 * u), Uint32(0))
            core.fence_mbarrier_init_release_cluster()
        if is_o:
            if warp == Int32(4):
                T.tmem_alloc(mb + Int32(MB_TMEM), TMEM_COLS)
        T.tc_fence_before()
        core.sync_threads()
        T.tc_fence_after()
        tm = Int32(core.ld_shared_u32(mb + Int32(MB_TMEM)))
        # constant weights (and the late O CTAs' slabs into L2)
        if is_o:
            if warp == Int32(5):
                if lane == Int32(0):
                    pol = core.l2_policy("evict_first")
                    wsrc = wo + Int64(ob) * Int64(C.kbl * BLKB)
                    for s in cutlass.range_constexpr(C.kbl):
                        core.mbarrier_arrive_expect_tx(mb + Int32(MB_WFULL + 8 * s), Int32(BLKB))
                        core.bulk_copy_g2s(base + Int32(C.off_ring + s * SLOT), wsrc + Int64(s * BLKB), Int32(BLKB),
                                           mb + Int32(MB_WFULL + 8 * s), pol)
        else:
            if tid == Int32(0):
                core.mbarrier_arrive_expect_tx(mb + Int32(MB_VFULL), Int32(C.vstage))
                core.bulk_copy_g2s(base + Int32(C.off_vring), wv + Int64(blk) * Int64(C.vstage), Int32(C.vstage),
                                   mb + Int32(MB_VFULL), core.l2_policy("evict_first"))
            if cutlass.const_expr(self.opref > 0 and self.opref < NO):
                NCH = (NO - self.opref) * C.kbl
                PERV = (NCH + NV - 1) // NV
                u = tid - Int32(32)
                if (u >= Int32(0)) & (u < Int32(PERV)):
                    ch = blk * Int32(PERV) + u
                    if ch < Int32(NCH):
                        core.bulk_prefetch_l2(wo + Int64(Int32(self.opref * C.kbl) + ch) * Int64(BLKB), BLKB)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        core.pdl_launch_dependents()
        if cutlass.const_expr(self.skew):
            d0 = Uint64(P.ld_relaxed_u32(skew + Int64(4) * Int64(blk)))
            dl = sys_ops.globaltimer()
            dn = sys_ops.globaltimer()
            while dn - dl < d0:
                dn = sys_ops.globaltimer()
        # phases (the previous call of this kernel is complete, see the module docstring); re-arm the other halves.
        # xctr: every CTA reads it before its own commit and the flip needs every CTA's commit -> one phase for all.
        # tctr: only V CTAs read it (before their own commit; the flip needs every V commit). An O CTA landing after
        # the attention's CTAs exit could read the already flipped phase, so O CTAs never touch att / tctr.
        ph = Int32(P.ld_relaxed_u32(xctr + Int64(4)) & Uint32(1))
        oth = Int32(1) - ph
        NXV = C.xb // 16
        NSV = C.xsb // 16
        TOTV = NXV + NSV
        PER = (TOTV + C.grid - 1) // C.grid
        ff = Uint32(0xFFFFFFFF)
        if tid < Int32(PER):
            i = blk * Int32(PER) + tid
            if i < Int32(TOTV):
                if i < Int32(NXV):
                    P.st_plain_v4(xb + Int64(oth) * Int64(C.xb) + Int64(i) * Int64(16), ff, ff, ff, ff)
                else:
                    P.st_plain_v4(xsb + Int64(oth) * Int64(C.xsb) + Int64(i - Int32(NXV)) * Int64(16), ff, ff, ff, ff)
        tph = Int32(0)
        if is_v:
            tph = Int32(P.ld_relaxed_u32(tctr + Int64(4)) & Uint32(1))
            toth = Int32(1) - tph
            NAV = self.att_half // 16
            APER = (NAV + NV - 1) // NV
            for e0 in cutlass.range_constexpr((APER + THREADS - 1) // THREADS):
                u = tid + Int32(e0 * THREADS)
                if u < Int32(APER):
                    i = blk * Int32(APER) + u
                    if i < Int32(NAV):
                        P.st_plain_v4(att + Int64(toth) * Int64(self.att_half) + Int64(i) * Int64(16), ff, ff, ff, ff)
        if tid == Int32(0):
            inc = Int64(1)
            if blk == Int32(0):
                inc = Int64((1 << 32) - (C.grid - 1))
            P.red_add_u64(xctr, inc)
        xl = xb + Int64(ph) * Int64(C.xb)
        xsl = xsb + Int64(ph) * Int64(C.xsb)
        if is_o:
            if cutlass.const_expr(self.o_wait):
                core.pdl_wait()
            aoff = Int64(0)
            if cutlass.const_expr(self.out_mode == OUT_PUSH):
                aph = Int32(P.ld_relaxed_u32(actr + Int64(4)) & Uint32(1))
                aoff = Int64(rank) * Int64(slot_bytes) + Int64(aph) * Int64(slot_bytes) * Int64(self.world)
            self.o_role(base, tm, xl, xsl, rows, yout, peers, mc, aoff, ob, warp, lane)
        else:
            self.v_role_lite(base, att + Int64(tph) * Int64(self.att_half), rows, xl, xsl, tctr, blk, tid, warp,
                             lane)
        # completion of this grid implies completion of the attention grid (the PDL chain property)
        core.pdl_wait()
        core.sync_threads()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if is_o:
            if warp == Int32(4):
                T.tc_fence_after()
                T.tmem_free(tm, TMEM_COLS)



# ---------------------------------------------------------------- host side


class BackLiteRunner(BackRunner):
    """BackRunner plus the a1-lite att Lamport halves [2][16][heads][512] bf16 (0xFF) and their phase counter tctr.
    Every call on one device's buffers must be stream ordered; stock (run) and lite (run_lite) calls may mix (they
    share xb/xsb/xctr; only lite calls touch att/tctr). The attention writing att must be
    sparse_mla_decode_fp8_lamport(att=self.att, phase_ctr=self.tctr), immediately before run_lite in the stream."""

    def __init__(self, device, heads: int = 8):
        import torch

        super().__init__(device, heads)
        self.att = torch.full((2, ATT_ROWS, heads, 512), -1, dtype=torch.int16, device=device).view(torch.bfloat16)
        self.tctr = torch.zeros(1, dtype=torch.int64, device=device)
        self._kl = {}

    def kernel_lite(self, tok: int, out_mode: int, world: int, mcast: bool, o_wait: bool = True, opref: int = 0,
                    backoff: int = 0, skew: bool = False):
        key = (tok, out_mode, world, mcast, o_wait, opref, backoff, skew)
        k = self._kl.get(key)
        if k is None:
            z = Int64(0)
            k = cute.compile(BackTcLite(BackCfg(self.heads, tok), out_mode, world, mcast, o_wait, opref, backoff,
                                        skew), z, z, z, Int32(1), z, z, z, z, z, z, z, z, Int32(0), Int32(0), z,
                             cuda.CUstream(0))
            self._kl[key] = k
        return k

    def att_view(self, phase: int, rows: int):
        return self.att[phase, :rows]

    def phase(self) -> int:
        return (int(self.tctr.item()) >> 32) & 1

    def run_lite(self, tok, out_mode, world, mcast, wo_blob, wv_blob, rows, yout=None, peers=None, mc=0, actr=None,
                 slot_bytes=0, rank=0, stream=None, o_wait=True, opref=0, backoff=0, skew=None):
        import torch

        k = self.kernel_lite(tok, out_mode, world, mcast, o_wait, opref, backoff, skew is not None)
        s = stream if stream is not None else torch.cuda.current_stream(self.device).cuda_stream
        k(Int64(wo_blob.data_ptr()), Int64(wv_blob.data_ptr()), Int64(self.att.data_ptr()), Int32(rows),
          Int64(self.xb.data_ptr()), Int64(self.xsb.data_ptr()), Int64(self.xctr.data_ptr()),
          Int64(self.tctr.data_ptr()), Int64(yout.data_ptr() if yout is not None else 0),
          Int64(peers.data_ptr() if peers is not None else 0), Int64(mc),
          Int64(actr.data_ptr() if actr is not None else 0), Int32(slot_bytes), Int32(rank),
          Int64(skew.data_ptr() if skew is not None else 0), cuda.CUstream(s))
