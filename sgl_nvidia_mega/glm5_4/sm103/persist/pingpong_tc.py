# SPDX-License-Identifier: Apache-2.0
"""plmk-2 S1': persistent W_UV <-> o_proj ping-pong with a tcgen05 block-scaled MXF8 o_proj unit and a stock-exact
mma.sync W_UV unit, at TP16 (heads 4, TOK 8) and TP8 (heads 8, TOK 16) shapes. Drop-in for plmk-1's ping-pong
(pingpong2.py): same Lamport handoff (0xFFFFFFFF-armed buffers, st.relaxed.gpu producers writing whole 32 B sectors,
consumers polling the data with ld.relaxed.gpu), same stamp layout, same harness.

Role O (o_proj, 96 CTAs = 48 clusters of 2): CTA blk owns m-tile p = blk / 2 (128 output features) and K half
r = blk % 2 -- the stock small-M kernel's (tok, 8, split-K 2) partition. Its weight K-blocks (SW128 128 x 128 B image +
the stock SFA atom) stream through a ring of NS slots (producer warp 5, one bulk copy per K-block, a slot freed by
tcgen05.commit). Warps 0-3 poll X (one K quarter each) into a no-swizzle K-major B image + SFB atoms (stock 128x4
layout) and arrive on a per-quarter mbarrier; MMA warp 4 copies all SFA atoms as the weights land, then per K-block
the SFB atom + 4 MMAs M128 x N TOK x K32 (stock order). Epilogue (warps 0-3): TMEM -> registers; rows of the peer's
half [64 (1 - r), +64) are pushed to the peer (st.async, double-buffered receive slots, a free signal back), the own
64 rows sum sk0 + sk1 (stock's push reduce order), round to bf16, and are written by lane pairs as whole sectors.
Role V (W_UV + MXFP8, NV CTAs x VG groups of 32 columns): 8 warps = stock bf16_bmm_small_m_mxfp8's 8-way K split
(64 per warp, 2 chunks, the stock K permutation); each warp polls its own Y fragments into registers; per 16-column
tile fp32 partials -> smem, warp-order sum from 0.0, bf16 rounding, stock ue8m0 + satfinite e4m3. Outputs: X [TOK,
K_O] e4m3 (32 B per token per group) and XS [KS_O][32] u8 (bytes 0..TOK-1 = the tokens' scales).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32
from cutlass.memory import SmemAllocator

from sgl_nvidia_mega.glm5_3.sm103.primitives import ptx_tc as T
from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_core as core
from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_sys as sysx

from . import pmk_ptx as Q
from . import tc_ptx as P

HID = 6144
KVL = 512
SLOT = 17408  # 16384 SW128 weight image + 512 SFA atom, padded to 1 KB
BLKB = 16896
STAMP_SLOT = 64
SMEM_MAX = 232448
NO = 96
THREADS = 256

LAM, ONLYO, ONLYV = 0, 3, 4
REFILL, REFILL_NONE = 0, 2
ARMS = {"lam": (LAM, REFILL), "lamN": (LAM, REFILL_NONE), "onlyO": (ONLYO, REFILL), "onlyV": (ONLYV, REFILL)}

# mbarrier offsets (bytes) in the first 1 KB of shared memory
MB_WFULL, MB_WEMPTY, MB_BFULL, MB_ACCF, MB_ACCE, MB_RFULL, MB_RFREE, MB_TMEM = 0, 128, 256, 288, 296, 304, 320, 336
MB_VFULL = 0
T_D, T_SFA, T_SFB = 0, 32, 96  # SFA double-buffered by layer parity (2 x 32 columns)
TMEM_COLS = 128


class TcCfg:
    def __init__(self, heads: int, tok: int, vg: int | None = None, ns: int | None = None, sv: int | None = None):
        if heads not in (4, 8) or tok not in (8, 16):
            raise ValueError("heads 4|8, tok 8|16")
        self.heads, self.tok, self.nb = heads, tok, tok // 8
        self.k_o = heads * 256
        self.ks_o = self.k_o // 32
        self.kh = self.k_o // 2
        self.kbl = self.kh // 128  # K-blocks per O CTA per layer
        self.qkb = self.kbl // 4  # K-blocks per poll quarter
        self.qb = self.kh // 4  # bytes of K per token per quarter
        self.cpt = self.qb // 16  # 16-B chunks per token per quarter
        self.nch = tok * self.cpt // 32  # X chunks per lane per quarter
        self.qg = self.qb // 32  # groups per quarter
        self.ngr = heads * 8
        self.vg = vg or (2 if heads == 8 else 1)
        self.vt = 2 * self.vg
        self.nv = self.ngr // self.vg
        if self.nv % 2:
            raise ValueError("NV must be even (clusters of 2)")
        self.grid = NO + self.nv
        # O layout
        self.o_bimg = tok * self.kh
        self.o_sfb = self.kbl * 512
        self.o_recv = 2 * 64 * tok * 4
        o_other = 1024 + self.o_bimg + self.o_sfb + self.o_recv
        self.ns = ns or min(16, (SMEM_MAX - 1024 - o_other) // SLOT)
        if self.ns < self.kbl:
            raise ValueError("ring smaller than one layer")
        self.off_ring = 1024
        self.off_bimg = self.off_ring + self.ns * SLOT
        self.off_sfb = self.off_bimg + self.o_bimg
        self.off_recv = self.off_sfb + self.o_sfb
        o_total = self.off_recv + self.o_recv
        # V layout
        self.vstage = self.vt * 16384
        self.v_red = self.vt * 8 * 16 * tok * 4
        self.v_out = self.vg * tok * 32 * 4
        self.v_x = self.vg * tok * 32
        self.v_xs = self.vg * 32
        v_other = 1024 + self.v_red + self.v_out + self.v_x + self.v_xs
        self.sv = sv or min(4, (SMEM_MAX - 1024 - v_other) // self.vstage)
        if self.sv < 1:
            raise ValueError("V shared memory")
        self.off_vring = 1024
        self.off_red = self.off_vring + self.sv * self.vstage
        self.off_out = self.off_red + self.v_red
        self.off_x = self.off_out + self.v_out
        self.off_xs = self.off_x + self.v_x
        v_total = self.off_xs + self.v_xs
        self.smem = max(o_total, v_total)
        if self.smem > SMEM_MAX - 1024:
            raise ValueError(f"shared memory {self.smem}")

    def desc(self):
        return dict(heads=self.heads, tok=self.tok, no=NO, kbl=self.kbl, ns=self.ns, nv=self.nv, vg=self.vg,
                    sv=self.sv, grid=self.grid, threads=THREADS, smem=self.smem)


class PingPongTc:
    def __init__(self, cfg: TcCfg, mode: int = LAM, refill: int = REFILL, stamp: bool = False):
        self.c = cfg
        self.mode = mode
        self.refill = refill
        self.stamp = stamp
        self.chk = mode == LAM

    @cute.jit
    def __call__(self, wo: Int64, wv: Int64, ybuf: Int64, xbuf: Int64, xsbuf: Int64, nl: Int32, stamps: Int64,
                 stream: cuda.CUstream):
        self.kernel(wo, wv, ybuf, xbuf, xsbuf, nl, stamps).launch(
            grid=[self.c.grid, 1, 1], block=[THREADS, 1, 1], cluster=[2, 1, 1], stream=stream, use_pdl=True,
            min_blocks_per_mp=1)

    @cute.jit
    def mark(self, stp: Int64, k: int, on):
        if cutlass.const_expr(self.stamp):
            if on:
                core.st_global_u64(stp + Int64(8 * k), sysx.globaltimer())

    @cute.jit
    def st4(self, addr: Int64, a: Uint32, b: Uint32, c: Uint32, d: Uint32):
        if cutlass.const_expr(self.chk):
            P.st_relaxed_v4(addr, a, b, c, d)
        else:
            P.st_plain_v4(addr, a, b, c, d)

    @cute.jit
    def st1(self, addr: Int64, a: Uint32):
        if cutlass.const_expr(self.chk):
            P.st_relaxed_u32(addr, a)
        else:
            P.st_plain_u32(addr, a)

    # ------------------------------------------------------------------ role O

    @cute.jit
    def o_poll(self, base: Int32, xl: Int64, xsl: Int64, r: Int32, q: Int32, lane: Int32):
        """Warp q: X K quarter q of half r (all tokens) -> B image; XS rows of the quarter's groups -> SFB atoms."""
        C = self.c
        TOK = C.tok
        addrs = []
        for j in cutlass.range_constexpr(C.nch):
            cidx = Int32(j * 32) + lane
            t = cidx // Int32(C.cpt)
            kc = cidx % Int32(C.cpt)
            addrs.append(xl + Int64(t * Int32(C.k_o) + r * Int32(C.kh) + q * Int32(C.qb) + kc * Int32(16)))
        gl = lane % Int32(C.qg)
        addrs.append(xsl + Int64((r * Int32(C.kh // 32) + q * Int32(C.qg) + gl) * Int32(32)))
        w = P.poll_v4(addrs, self.chk)
        bimg = base + Int32(C.off_bimg)
        for j in cutlass.range_constexpr(C.nch):
            cidx = Int32(j * 32) + lane
            t = cidx // Int32(C.cpt)
            kc = cidx % Int32(C.cpt)
            kcore = q * Int32(C.cpt) + kc
            P.st_shared_v4_u32(bimg + kcore * Int32(TOK * 16) + (t // Int32(8)) * Int32(128) + (t % Int32(8)) * Int32(16),
                               w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3])
        if lane < Int32(C.qg):
            g = q * Int32(C.qg) + lane
            ab = base + Int32(C.off_sfb) + (g // Int32(4)) * Int32(512) + (g % Int32(4))
            for t in cutlass.range_constexpr(TOK):
                wd = w[4 * C.nch + t // 4]
                P.st_shared_u8(ab + Int32(t * 16), (wd >> Uint32(8 * (t % 4))) & Uint32(0xFF))
        core.fence_proxy_async_shared_cta()
        cute.arch.sync_warp()

    @cute.jit
    def o_role(self, base: Int32, tm: Int32, wo: Int64, ybuf: Int64, xbuf: Int64, xsbuf: Int64, nl: Int32,
               stamps: Int64, blk: Int32, tid: Int32, warp: Int32, lane: Int32):
        C = self.c
        TOK = C.tok
        YB = TOK * HID * 2
        XB = TOK * C.k_o
        XSB = C.ks_o * 32
        KBL = C.kbl
        NS = C.ns
        p = blk // Int32(2)
        r = blk % Int32(2)
        mb = base
        ring = base + Int32(C.off_ring)
        wsrc = wo + Int64(blk) * Int64(KBL * BLKB)
        lstride = Int64(NO * KBL * BLKB)
        if warp == Int32(5):
            if lane == Int32(0):
                pol = core.l2_policy("evict_first")
                total = nl * Int32(KBL)
                if cutlass.const_expr(self.refill == REFILL_NONE):
                    for s in cutlass.range_constexpr(KBL):
                        core.mbarrier_arrive_expect_tx(mb + Int32(MB_WFULL + 8 * s), Int32(BLKB))
                        core.bulk_copy_g2s(ring + Int32(s * SLOT), wsrc + Int64(s * BLKB), Int32(BLKB),
                                           mb + Int32(MB_WFULL + 8 * s), pol)
                else:
                    for i in cutlass.range(total, unroll=1):
                        s = i % Int32(NS)
                        if i >= Int32(NS):
                            core.mbarrier_wait_parity(mb + Int32(MB_WEMPTY) + s * Int32(8), ((i // Int32(NS)) - Int32(1))
                                                      & Int32(1))
                        l = i // Int32(KBL)
                        kb = i % Int32(KBL)
                        core.mbarrier_arrive_expect_tx(mb + Int32(MB_WFULL) + s * Int32(8), Int32(BLKB))
                        core.bulk_copy_g2s(ring + s * Int32(SLOT), wsrc + Int64(l) * lstride + Int64(kb * Int32(BLKB)),
                                           Int32(BLKB), mb + Int32(MB_WFULL) + s * Int32(8), pol)
        elif warp == Int32(4):
            lead = T.elect_leader()
            idesc = Uint32(P.idesc_mxf8(128, TOK))
            bstep = (2 * TOK * 16) >> 4
            for l in cutlass.range(nl, unroll=1):
                stp = stamps + (Int64(l) * Int64(2 * 128) + Int64(blk)) * Int64(STAMP_SLOT)
                slots = []
                sfa = tm + Int32(T_SFA) + (l & Int32(1)) * Int32(32)
                for kb in cutlass.range_constexpr(KBL):
                    if cutlass.const_expr(self.refill == REFILL_NONE):
                        s = Int32(kb)
                        core.mbarrier_wait_parity(mb + Int32(MB_WFULL + 8 * kb), Int32(0))
                    else:
                        i = l * Int32(KBL) + Int32(kb)
                        s = i % Int32(NS)
                        core.mbarrier_wait_parity(mb + Int32(MB_WFULL) + s * Int32(8), (i // Int32(NS)) & Int32(1))
                    slots.append(s)
                    T.tc_fence_after()
                    P.cp_sf(lead, sfa + Int32(4 * kb), T.smem_desc(ring + s * Int32(SLOT) + Int32(16384), 0, 128, 0))
                self.mark(stp, 1, lane == Int32(0))
                if l > Int32(0):
                    core.mbarrier_wait_parity(mb + Int32(MB_ACCE), (l - Int32(1)) & Int32(1))
                    T.tc_fence_after()
                for qq in cutlass.range_constexpr(4):
                    core.mbarrier_wait_parity(mb + Int32(MB_BFULL + 8 * qq), l & Int32(1))
                    T.tc_fence_after()
                    for kq in cutlass.range_constexpr(C.qkb):
                        kb = qq * C.qkb + kq
                        s = slots[kb]
                        P.okb_burst(lead, tm + Int32(T_D), T.smem_desc(ring + s * Int32(SLOT), 16, 1024, 2),
                                    T.smem_desc(base + Int32(C.off_bimg + kb * 8 * TOK * 16), TOK * 16, 128, 0),
                                    sfa + Int32(4 * kb), tm + Int32(T_SFB + 4 * kb), Int32(1 if kb > 0 else 0),
                                    idesc, T.smem_desc(base + Int32(C.off_sfb + kb * 512), 0, 128, 0),
                                    mb + Int32(MB_WEMPTY) + s * Int32(8), bstep=bstep,
                                    commit=self.refill != REFILL_NONE)
                P.tc_commit(lead, mb + Int32(MB_ACCF))
                self.mark(stp, 5, lane == Int32(0))
                cute.arch.sync_warp()
        elif warp < Int32(4):
            q = warp
            peer = r ^ Int32(1)
            row64 = Int32(32) * (warp % Int32(2)) + lane
            f = p * Int32(128) + r * Int32(64) + row64  # owner rows only
            odd = lane & Int32(1)
            recv = base + Int32(C.off_recv)
            for l in cutlass.range(nl, unroll=1):
                stp = stamps + (Int64(l) * Int64(2 * 128) + Int64(blk)) * Int64(STAMP_SLOT)
                self.mark(stp, 0, tid == Int32(0))
                self.o_poll(base, xbuf + Int64(l) * Int64(XB), xsbuf + Int64(l) * Int64(XSB), r, q, lane)
                if lane == Int32(0):
                    core.mbarrier_arrive(mb + Int32(MB_BFULL) + q * Int32(8))
                self.mark(stp, 2, tid == Int32(0))
                core.mbarrier_wait_parity(mb + Int32(MB_ACCF), l & Int32(1))
                T.tc_fence_after()
                ta = tm + Int32(T_D) + ((warp * Int32(32)) << Int32(16))
                if cutlass.const_expr(TOK == 8):
                    v = Q.tmem_rows1(ta)
                else:
                    v = Q.tmem_rows2(ta)
                T.tc_fence_before()
                cute.arch.sync_warp()
                if lane == Int32(0):
                    core.mbarrier_arrive(mb + Int32(MB_ACCE))
                self.mark(stp, 3, tid == Int32(0))
                b = l % Int32(2)
                if (warp // Int32(2)) != r:
                    if l >= Int32(2):
                        core.mbarrier_wait_parity(mb + Int32(MB_RFREE) + b * Int32(8), ((l // Int32(2)) - Int32(1))
                                                  & Int32(1))
                    rbar = core.mapa_shared_cluster(mb + Int32(MB_RFULL) + b * Int32(8), peer)
                    for c4 in cutlass.range_constexpr(TOK // 4):
                        dst = core.mapa_shared_cluster(
                            recv + ((b * Int32(TOK // 4) + Int32(c4)) * Int32(64) + row64) * Int32(16), peer)
                        core.st_async_v4_b32(dst, core.f32_bits(v[4 * c4]), core.f32_bits(v[4 * c4 + 1]),
                                             core.f32_bits(v[4 * c4 + 2]), core.f32_bits(v[4 * c4 + 3]), rbar)
                else:
                    core.mbarrier_wait_parity(mb + Int32(MB_RFULL) + b * Int32(8), (l // Int32(2)) & Int32(1),
                                              ".acquire.cluster")
                    self.mark(stp, 6, (lane == Int32(0)) & (warp == Int32(2) * r))
                    sm = []
                    for c4 in cutlass.range_constexpr(TOK // 4):
                        pv = P.ld_shared_v4_f32(recv + ((b * Int32(TOK // 4) + Int32(c4)) * Int32(64) + row64)
                                                * Int32(16))
                        for e in cutlass.range_constexpr(4):
                            mine = v[4 * c4 + e]
                            s0 = mine
                            s1 = pv[e]
                            if r != Int32(0):
                                s0 = pv[e]
                                s1 = mine
                            sm.append(core.add_rn(s0, s1))
                    P.bar_named(1, 64)
                    if (lane == Int32(0)) & (warp == Int32(2) * r):
                        core.mbarrier_arrive_expect_tx(mb + Int32(MB_RFULL) + b * Int32(8), Int32(64 * TOK * 4))
                        P.mbarrier_arrive_remote(core.mapa_shared_cluster(mb + Int32(MB_RFREE) + b * Int32(8), peer))
                    yl = ybuf + Int64(l + Int32(1)) * Int64(YB)
                    for j in cutlass.range_constexpr(TOK // 2):
                        snd = sm[2 * j]
                        if odd == Int32(0):
                            snd = sm[2 * j + 1]
                        rcv = cute.arch.shuffle_sync_bfly(snd, 1)
                        lo = sm[2 * j]
                        hi = rcv
                        if odd != Int32(0):
                            lo = rcv
                            hi = sm[2 * j + 1]
                        self.st1(yl + Int64(((Int32(2 * j) + odd) * Int32(HID) + f - odd) * Int32(2)),
                                 P.pack_bf16x2(lo, hi))
                    self.mark(stp, 4, (lane == Int32(0)) & (warp == Int32(2) * r))

    # ------------------------------------------------------------------ role V

    @cute.jit
    def v_role(self, base: Int32, wv: Int64, ybuf: Int64, xbuf: Int64, xsbuf: Int64, nl: Int32, stamps: Int64,
               j: Int32, tid: Int32, warp: Int32, lane: Int32):
        C = self.c
        TOK = C.tok
        NB = C.nb
        VT = C.vt
        VG = C.vg
        YB = TOK * HID * 2
        XB = TOK * C.k_o
        XSB = C.ks_o * 32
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
        wsrc = wv + Int64(j) * Int64(C.vstage)
        lstride = Int64(C.nv * C.vstage)
        for l in cutlass.range(nl, unroll=1):
            stp = stamps + (Int64(l) * Int64(2 * 128) + Int64(128) + Int64(j)) * Int64(STAMP_SLOT)
            self.mark(stp, 0, tid == Int32(0))
            if cutlass.const_expr(self.refill == REFILL_NONE):
                s = Int32(0)
                core.mbarrier_wait_parity(mb + Int32(MB_VFULL), Int32(0))
            else:
                s = l % Int32(C.sv)
                core.mbarrier_wait_parity(mb + Int32(MB_VFULL) + s * Int32(8), (l // Int32(C.sv)) & Int32(1))
            self.mark(stp, 1, tid == Int32(0))
            yl = ybuf + Int64(l) * Int64(YB)
            addrs = []
            for nb in cutlass.range_constexpr(NB):
                for c in cutlass.range_constexpr(2):
                    addrs.append(yl + Int64(((Int32(nb * 8) + g) * Int32(HID) + head * Int32(KVL) + kw * Int32(64)
                                             + Int32(c * 32) + q4 * Int32(8)) * Int32(2)))
            xw = P.poll_v4(addrs, self.chk)
            self.mark(stp, 2, tid == Int32(0))
            st = vring + s * Int32(C.vstage)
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
            self.mark(stp, 3, tid == Int32(0))
            core.sync_threads()
            if cutlass.const_expr(self.refill != REFILL_NONE):
                if tid == Int32(0):
                    if l + Int32(C.sv) < nl:
                        core.fence_proxy_async_shared_cta()
                        core.mbarrier_arrive_expect_tx(mb + Int32(MB_VFULL) + s * Int32(8), Int32(C.vstage))
                        core.bulk_copy_g2s(st, wsrc + Int64(l + Int32(C.sv)) * lstride, Int32(C.vstage),
                                           mb + Int32(MB_VFULL) + s * Int32(8), core.l2_policy("evict_first"))
            # warp-order sum over the 8 K-split warps, bf16 rounding -> sout [gi][tok][32]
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
            # quantization: warp kw takes rows (gi, t) = kw, kw + 8, ...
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
            xl = xbuf + Int64(l) * Int64(XB)
            xsl = xsbuf + Int64(l) * Int64(XSB)
            if tid < Int32(VG * TOK * 2):
                gi = tid // Int32(2 * TOK)
                t = (tid // Int32(2)) % Int32(TOK)
                hf = tid % Int32(2)
                wv4 = P.ld_shared_v4_u32(sx + (gi * Int32(TOK) + t) * Int32(32) + hf * Int32(16))
                self.st4(xl + Int64(t * Int32(C.k_o) + (g0 + gi) * Int32(32) + hf * Int32(16)),
                         wv4[0], wv4[1], wv4[2], wv4[3])
            elif tid >= Int32(THREADS - 2 * VG):
                u = tid - Int32(THREADS - 2 * VG)
                gi = u // Int32(2)
                hf = u % Int32(2)
                wv4 = P.ld_shared_v4_u32(sxs + gi * Int32(32) + hf * Int32(16))
                self.st4(xsl + Int64((g0 + gi) * Int32(32) + hf * Int32(16)), wv4[0], wv4[1], wv4[2], wv4[3])
            self.mark(stp, 4, tid == Int32(0))

    # ------------------------------------------------------------------ kernel

    @cute.kernel
    def kernel(self, wo: Int64, wv: Int64, ybuf: Int64, xbuf: Int64, xsbuf: Int64, nl: Int32, stamps: Int64):
        C = self.c
        MODE = self.mode
        t_, _, _ = cute.arch.thread_idx()
        b_, _, _ = cute.arch.block_idx()
        tid = Int32(t_)
        blk = Int32(b_)
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        sm = SmemAllocator().allocate_tensor(Uint8, cute.make_layout(C.smem), 1024)
        base = Int32(sm.iterator.toint())
        mb = base
        is_o = blk < Int32(NO)
        if tid == Int32(0):
            if is_o:
                for s in cutlass.range_constexpr(C.ns):
                    core.mbarrier_init(mb + Int32(MB_WFULL + 8 * s), 1)
                    core.mbarrier_init(mb + Int32(MB_WEMPTY + 8 * s), 1)
                for qq in cutlass.range_constexpr(4):
                    core.mbarrier_init(mb + Int32(MB_BFULL + 8 * qq), 1)
                core.mbarrier_init(mb + Int32(MB_ACCF), 1)
                core.mbarrier_init(mb + Int32(MB_ACCE), 4)
                for bb in cutlass.range_constexpr(2):
                    core.mbarrier_init(mb + Int32(MB_RFULL + 8 * bb), 1)
                    core.mbarrier_init(mb + Int32(MB_RFREE + 8 * bb), 1)
                    core.mbarrier_arrive_expect_tx(mb + Int32(MB_RFULL + 8 * bb), Int32(64 * C.tok * 4))
            else:
                for s in cutlass.range_constexpr(C.sv):
                    core.mbarrier_init(mb + Int32(MB_VFULL + 8 * s), 1)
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
        # V weight preload (constant weights: before the PDL wait)
        if blk >= Int32(NO):
            if cutlass.const_expr(MODE != ONLYO):
                if tid == Int32(0):
                    j = blk - Int32(NO)
                    nst = C.sv
                    if cutlass.const_expr(self.refill == REFILL_NONE):
                        nst = 1
                    for s in cutlass.range_constexpr(nst):
                        if Int32(s) < nl:
                            core.mbarrier_arrive_expect_tx(mb + Int32(MB_VFULL + 8 * s), Int32(C.vstage))
                            core.bulk_copy_g2s(base + Int32(C.off_vring + s * C.vstage),
                                               wv + (Int64(s * C.nv) + Int64(j)) * Int64(C.vstage),
                                               Int32(C.vstage), mb + Int32(MB_VFULL + 8 * s),
                                               core.l2_policy("evict_first"))
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        core.pdl_launch_dependents()
        core.pdl_wait()
        if is_o:
            if cutlass.const_expr(MODE != ONLYV):
                self.o_role(base, tm, wo, ybuf, xbuf, xsbuf, nl, stamps, blk, tid, warp, lane)
        else:
            if cutlass.const_expr(MODE != ONLYO):
                self.v_role(base, wv, ybuf, xbuf, xsbuf, nl, stamps, blk - Int32(NO), tid, warp, lane)
        core.sync_threads()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if is_o:
            if warp == Int32(4):
                T.tc_fence_after()
                T.tmem_free(tm, TMEM_COLS)


# ---------------------------------------------------------------- host helpers


def pack_o_tc(wo_u8, so_il, cfg: TcCfg):
    """wo_u8 [HID, K_O] e4m3 bits, so_il = FlashInfer block_scale_interleave(so) (the stock SFA bytes) ->
    [NO, KBL, BLKB] u8: CTA 2p + r, K-block kb = the SW128 image of rows 128p.. x K tile r * KBL + kb + its atom."""
    import torch

    n, k = wo_u8.shape
    t, nkt = n // 128, k // 128
    w = wo_u8.reshape(t, 128, nkt, 128).permute(0, 2, 1, 3).reshape(t, nkt, 16, 8, 8, 16)
    r8 = torch.arange(8, device=wo_u8.device)[:, None]
    up = torch.arange(8, device=wo_u8.device)[None, :]
    w = w[:, :, :, r8, up ^ r8, :].reshape(t, nkt, 16384)
    a = so_il.reshape(-1)[: t * nkt * 512].reshape(t, nkt, 512)
    blk = torch.cat([w, a], dim=2)  # [48, nkt, BLKB]
    return blk.reshape(t, 2, cfg.kbl, BLKB).reshape(NO, cfg.kbl, BLKB).contiguous()


def pack_v_tc(wv, cfg: TcCfg):
    """wv bf16 [HEADS, 256, 512] (= stock w_t [h, n, k]) -> [NV, VSTAGE] u8: CTA j, tile ti (group j * VG + ti / 2,
    16 columns), K warp kw, chunk c, lo/hi, lane (g, q4): 8 bf16 = wv[h, n0 + g + 8 hi, kw * 64 + c * 32 + q4 * 8 ..]."""
    import torch

    dev = wv.device
    j = torch.arange(cfg.nv, device=dev).view(-1, 1, 1, 1, 1, 1, 1)
    ti = torch.arange(cfg.vt, device=dev).view(1, -1, 1, 1, 1, 1, 1)
    kw = torch.arange(8, device=dev).view(1, 1, -1, 1, 1, 1, 1)
    c = torch.arange(2, device=dev).view(1, 1, 1, -1, 1, 1, 1)
    hl = torch.arange(2, device=dev).view(1, 1, 1, 1, -1, 1, 1)
    ln = torch.arange(32, device=dev).view(1, 1, 1, 1, 1, -1, 1)
    e = torch.arange(8, device=dev).view(1, 1, 1, 1, 1, 1, -1)
    G = j * cfg.vg + ti // 2
    h = G // 8
    n = (G % 8) * 32 + (ti % 2) * 16 + ln // 4 + 8 * hl
    kk = kw * 64 + c * 32 + (ln % 4) * 8 + e
    vals = wv[h, n, kk]  # [NV, VT, 8, 2, 2, 32, 8] bf16
    return vals.contiguous().view(torch.uint8).reshape(cfg.nv, cfg.vstage).contiguous()
