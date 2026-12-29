# SPDX-License-Identifier: Apache-2.0
"""plmk-2 S3: one decode layer's back pair -- W_UV + MXFP8 quantization + o_proj (+ the o_proj's one-shot push into
the TP all-reduce push plane) -- as ONE kernel, at attention TP8 (8 heads per rank, K_O 2048) and rows <= 16.

It replaces the served pair bf16_bmm_small_m_mxfp8 -> mxfp8_small_m_gemm_push_sm100 (tok 8 | 16, split-K 2) with
bit-identical outputs: the same W_UV arithmetic (8-way K split, mma.sync m16n8k16 in the stock order, warp-order fp32
sum, bf16 rounding, stock ue8m0 + satfinite e4m3), the same o_proj arithmetic (block-scaled MXF8 tcgen05 MMAs over the
stock (m-tile, split-K 2) partition, sk0 + sk1, bf16 RN) and the same pushed bytes (VecLamport +0 -> -0 words, vector
id m * 768 + feature / 8, the plane's current phase, rank slot), so the FFN-input boundary consumes it unchanged.

Roles (grid 96 + NV CTAs, clusters of 2, 256 threads, 1 CTA / SM):
  O (blk < 96): CTA 2p + r = m-tile p, K half r; its 8 weight K-blocks (SW128 image + SFA atom, pack_o_tc) are
    bulk-copied before the PDL wait; warps 0-3 poll the X quarter they own (Lamport) into the B image + SFB atoms;
    warp 4 issues SFA copies, then per quarter SFB copy + 4 MMAs per K-block; epilogue TMEM -> registers, the peer
    half's rows st.async to the peer, own rows sk0 + sk1 -> bf16 -> smem -> 16-B vectors -> push (or plain stores).
  V (blk >= 96): NV CTAs x VG groups of 32 columns; weights (pack_v_tc) bulk-copied before the PDL wait; after it,
    plain loads of the attention output rows (row r >= rows reads row rows - 1: never published), MMAs, quantize, and
    X / XS written as whole 32-B sectors with st.relaxed.gpu into the Lamport X buffer of the current phase.
X handoff: two Lamport halves (0xFFFFFFFF = empty) sized for 16 tokens; the phase is bit 0 of the high word of a
64-bit counter (sglang EpochCounter layout), read after the PDL wait; every CTA re-arms its share of the other half
(the previous call's, complete) and commits once (block 0 adds 2^32 - (grid - 1), the others 1). The buffers and the
counter belong to one device and must be filled with 0xFF / 0 before the first call; every call on them must be this
kernel (any TOK), in stream order.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32
from cutlass.memory import SmemAllocator

from sgl_nvidia_mega.glm5_3.sm103.primitives import ptx_tc as T
from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_core as core

from . import pmk_ptx as Q
from . import tc_ptx as P
from .pingpong_tc import BLKB, HID, KVL, NO, SLOT, THREADS, TcCfg, pack_o_tc, pack_v_tc  # noqa: F401

OUT_PLAIN, OUT_PUSH = 0, 1
ROW_VECS = HID // 8
TOK_MAX = 16

MB_WFULL, MB_BFULL, MB_ACCF, MB_RFULL, MB_TMEM = 0, 128, 160, 168, 176
MB_VFULL = 0
T_D, T_SFA, T_SFB = 0, 32, 64
TMEM_COLS = 128
SMEM_MAX = 232448


class BackCfg:
    def __init__(self, heads: int = 8, tok: int = 16, vg: int | None = None):
        if heads not in (4, 8) or tok not in (8, 16):
            raise ValueError("heads 4|8, tok 8|16")
        self.heads, self.tok, self.nb = heads, tok, tok // 8
        self.k_o = heads * 256
        self.ks_o = self.k_o // 32
        self.kh = self.k_o // 2
        self.kbl = self.kh // 128
        self.qkb = self.kbl // 4
        self.qb = self.kh // 4
        self.cpt = self.qb // 16
        self.nch = tok * self.cpt // 32
        self.qg = self.qb // 32
        self.ngr = heads * 8
        self.vg = vg or (2 if heads == 8 else 1)
        self.vt = 2 * self.vg
        self.nv = self.ngr // self.vg
        if self.nv % 2:
            raise ValueError("NV must be even (clusters of 2)")
        self.grid = NO + self.nv
        self.xb = TOK_MAX * self.k_o  # bytes of one X half (16 tokens whatever TOK)
        self.xsb = self.ks_o * 32  # bytes of one XS half
        # O shared memory: ring of KBL slots, B image, SFB atoms, peer partial receive, bf16 staging
        self.off_ring = 1024
        self.off_bimg = self.off_ring + self.kbl * SLOT
        self.off_sfb = self.off_bimg + tok * self.kh
        self.off_recv = self.off_sfb + self.kbl * 512
        self.off_sy = self.off_recv + 64 * tok * 4
        o_total = self.off_sy + tok * 64 * 2
        # V shared memory
        self.vstage = self.vt * 16384
        self.off_vring = 1024
        self.off_red = self.off_vring + self.vstage
        self.off_out = self.off_red + self.vt * 8 * 16 * tok * 4
        self.off_x = self.off_out + self.vg * tok * 32 * 4
        self.off_xs = self.off_x + self.vg * tok * 32
        self.v_xs = self.vg * 32
        v_total = self.off_xs + self.v_xs
        self.smem = max(o_total, v_total)
        if self.smem > SMEM_MAX - 1024:
            raise ValueError(f"shared memory {self.smem}")

    def pack_cfg(self) -> TcCfg:
        """The weight packers' view (independent of TOK)."""
        return TcCfg(self.heads, 16, self.vg)

    def desc(self):
        return dict(heads=self.heads, tok=self.tok, kbl=self.kbl, nv=self.nv, vg=self.vg, grid=self.grid,
                    threads=THREADS, smem=self.smem)


class BackTc:
    def __init__(self, cfg: BackCfg, out_mode: int = OUT_PUSH, world: int = 8, mcast: bool = False):
        self.c = cfg
        self.out_mode = out_mode
        self.world = world
        self.mcast = mcast

    @cute.jit
    def __call__(self, wo: Int64, wv: Int64, xin: Int64, rows: Int32, s_row: Int32, s_head: Int32, xb: Int64,
                 xsb: Int64, xctr: Int64, yout: Int64, peers: Int64, mc: Int64, actr: Int64, slot_bytes: Int32,
                 rank: Int32, stream: cuda.CUstream):
        self.kernel(wo, wv, xin, rows, s_row, s_head, xb, xsb, xctr, yout, peers, mc, actr, slot_bytes,
                    rank).launch(grid=[self.c.grid, 1, 1], block=[THREADS, 1, 1], cluster=[2, 1, 1], stream=stream,
                                 use_pdl=True, min_blocks_per_mp=1)

    # ------------------------------------------------------------------ role O

    @cute.jit
    def o_poll(self, base: Int32, xl: Int64, xsl: Int64, r: Int32, q: Int32, lane: Int32):
        """Warp q: X K quarter q of half r (all TOK tokens) -> B image; XS of the quarter's groups -> SFB atoms."""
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
        w = P.poll_v4(addrs, True)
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
    def o_role(self, base: Int32, tm: Int32, xl: Int64, xsl: Int64, rows: Int32, yout: Int64, peers: Int64,
               mc: Int64, aoff: Int64, blk: Int32, warp: Int32, lane: Int32):
        C = self.c
        TOK = C.tok
        KBL = C.kbl
        p = blk // Int32(2)
        r = blk % Int32(2)
        mb = base
        ring = base + Int32(C.off_ring)
        if warp == Int32(4):
            lead = T.elect_leader()
            idesc = Uint32(P.idesc_mxf8(128, TOK))
            bstep = (2 * TOK * 16) >> 4
            for kb in cutlass.range_constexpr(KBL):
                core.mbarrier_wait_parity(mb + Int32(MB_WFULL + 8 * kb), Int32(0))
                T.tc_fence_after()
                P.cp_sf(lead, tm + Int32(T_SFA + 4 * kb), T.smem_desc(ring + Int32(kb * SLOT + 16384), 0, 128, 0))
            for qq in cutlass.range_constexpr(4):
                core.mbarrier_wait_parity(mb + Int32(MB_BFULL + 8 * qq), Int32(0))
                T.tc_fence_after()
                for kq in cutlass.range_constexpr(C.qkb):
                    kb = qq * C.qkb + kq
                    P.okb_burst(lead, tm + Int32(T_D), T.smem_desc(ring + Int32(kb * SLOT), 16, 1024, 2),
                                T.smem_desc(base + Int32(C.off_bimg + kb * 8 * TOK * 16), TOK * 16, 128, 0),
                                tm + Int32(T_SFA + 4 * kb), tm + Int32(T_SFB + 4 * kb), Int32(1 if kb > 0 else 0),
                                idesc, T.smem_desc(base + Int32(C.off_sfb + kb * 512), 0, 128, 0),
                                mb + Int32(MB_ACCF), bstep=bstep, commit=False)
            P.tc_commit(lead, mb + Int32(MB_ACCF))
            cute.arch.sync_warp()
        elif warp < Int32(4):
            q = warp
            peer = r ^ Int32(1)
            row64 = Int32(32) * (warp % Int32(2)) + lane
            recv = base + Int32(C.off_recv)
            self.o_poll(base, xl, xsl, r, q, lane)
            if lane == Int32(0):
                core.mbarrier_arrive(mb + Int32(MB_BFULL) + q * Int32(8))
            core.mbarrier_wait_parity(mb + Int32(MB_ACCF), Int32(0))
            T.tc_fence_after()
            ta = tm + Int32(T_D) + ((warp * Int32(32)) << Int32(16))
            if cutlass.const_expr(TOK == 8):
                v = Q.tmem_rows1(ta)
            else:
                v = Q.tmem_rows2(ta)
            T.tc_fence_before()
            cute.arch.sync_warp()
            if (warp // Int32(2)) != r:
                rbar = core.mapa_shared_cluster(mb + Int32(MB_RFULL), peer)
                for c4 in cutlass.range_constexpr(TOK // 4):
                    dst = core.mapa_shared_cluster(recv + (Int32(c4 * 64) + row64) * Int32(16), peer)
                    core.st_async_v4_b32(dst, core.f32_bits(v[4 * c4]), core.f32_bits(v[4 * c4 + 1]),
                                         core.f32_bits(v[4 * c4 + 2]), core.f32_bits(v[4 * c4 + 3]), rbar)
            else:
                core.mbarrier_wait_parity(mb + Int32(MB_RFULL), Int32(0), ".acquire.cluster")
                sy = base + Int32(C.off_sy)
                for c4 in cutlass.range_constexpr(TOK // 4):
                    pv = P.ld_shared_v4_f32(recv + (Int32(c4 * 64) + row64) * Int32(16))
                    for e in cutlass.range_constexpr(4):
                        mine = v[4 * c4 + e]
                        s0 = mine
                        s1 = pv[e]
                        if r != Int32(0):
                            s0 = pv[e]
                            s1 = mine
                        P.st_shared_bf16(sy + (Int32((4 * c4 + e) * 64) + row64) * Int32(2), core.add_rn(s0, s1))
                P.bar_named(2, 64)
                pds = []
                if cutlass.const_expr(self.out_mode == OUT_PUSH and not self.mcast):
                    for d in cutlass.range_constexpr(self.world):
                        pds.append(P.ld_u64(peers + Int64(8 * d)))
                for k in cutlass.range_constexpr((TOK * 8) // 64):
                    idx = row64 + Int32(64 * k)
                    t = idx // Int32(8)
                    vv = idx % Int32(8)
                    if t < rows:
                        w4 = P.ld_shared_v4_u32(sy + (t * Int32(64) + vv * Int32(8)) * Int32(2))
                        if cutlass.const_expr(self.out_mode == OUT_PUSH):
                            a0 = P.lamport_word(w4[0])
                            a1 = P.lamport_word(w4[1])
                            a2 = P.lamport_word(w4[2])
                            a3 = P.lamport_word(w4[3])
                            vo = aoff + Int64((t * Int32(ROW_VECS) + p * Int32(16) + r * Int32(8) + vv) * Int32(16))
                            if cutlass.const_expr(self.mcast):
                                P.st_multimem_v4(mc + vo, a0, a1, a2, a3)
                            else:
                                for d in cutlass.range_constexpr(self.world):
                                    P.st_relaxed_sys_v4(pds[d] + vo, a0, a1, a2, a3)
                        else:
                            P.st_plain_v4(yout + Int64((t * Int32(HID) + p * Int32(128) + r * Int32(64)
                                                        + vv * Int32(8)) * Int32(2)), w4[0], w4[1], w4[2], w4[3])

    # ------------------------------------------------------------------ role V

    @cute.jit
    def v_role(self, base: Int32, xin: Int64, rows: Int32, s_row: Int32, s_head: Int32, xl: Int64, xsl: Int64,
               j: Int32, tid: Int32, warp: Int32, lane: Int32):
        C = self.c
        TOK = C.tok
        NB = C.nb
        VT = C.vt
        VG = C.vg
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
        core.mbarrier_wait_parity(mb + Int32(MB_VFULL), Int32(0))
        addrs = []
        for nb in cutlass.range_constexpr(NB):
            t = Int32(nb * 8) + g
            tc = t
            if t >= rows:
                tc = rows - Int32(1)
            for c in cutlass.range_constexpr(2):
                addrs.append(xin + (Int64(tc) * Int64(s_row) + Int64(head) * Int64(s_head)
                                    + Int64(kw * Int32(64) + Int32(c * 32) + q4 * Int32(8))) * Int64(2))
        xw = P.poll_v4(addrs, False)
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
    def kernel(self, wo: Int64, wv: Int64, xin: Int64, rows: Int32, s_row: Int32, s_head: Int32, xb: Int64,
               xsb: Int64, xctr: Int64, yout: Int64, peers: Int64, mc: Int64, actr: Int64, slot_bytes: Int32,
               rank: Int32):
        C = self.c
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
        # constant weights: issued before the PDL wait
        if is_o:
            if warp == Int32(5):
                if lane == Int32(0):
                    pol = core.l2_policy("evict_first")
                    wsrc = wo + Int64(blk) * Int64(C.kbl * BLKB)
                    for s in cutlass.range_constexpr(C.kbl):
                        core.mbarrier_arrive_expect_tx(mb + Int32(MB_WFULL + 8 * s), Int32(BLKB))
                        core.bulk_copy_g2s(base + Int32(C.off_ring + s * SLOT), wsrc + Int64(s * BLKB), Int32(BLKB),
                                           mb + Int32(MB_WFULL + 8 * s), pol)
        else:
            if tid == Int32(0):
                j0 = blk - Int32(NO)
                core.mbarrier_arrive_expect_tx(mb + Int32(MB_VFULL), Int32(C.vstage))
                core.bulk_copy_g2s(base + Int32(C.off_vring), wv + Int64(j0) * Int64(C.vstage), Int32(C.vstage),
                                   mb + Int32(MB_VFULL), core.l2_policy("evict_first"))
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        core.pdl_launch_dependents()
        core.pdl_wait()
        # X phase; re-arm this CTA's share of the other half; commit
        ph = Int32(P.ld_relaxed_u32(xctr + Int64(4)) & Uint32(1))
        oth = Int32(1) - ph
        NXV = C.xb // 16
        TOTV = NXV + C.xsb // 16
        PER = (TOTV + C.grid - 1) // C.grid
        if tid < Int32(PER):
            i = blk * Int32(PER) + tid
            if i < Int32(TOTV):
                ff = Uint32(0xFFFFFFFF)
                if i < Int32(NXV):
                    P.st_plain_v4(xb + Int64(oth) * Int64(C.xb) + Int64(i) * Int64(16), ff, ff, ff, ff)
                else:
                    P.st_plain_v4(xsb + Int64(oth) * Int64(C.xsb) + Int64(i - Int32(NXV)) * Int64(16), ff, ff, ff, ff)
        if tid == Int32(0):
            inc = Int64(1)
            if blk == Int32(0):
                inc = Int64((1 << 32) - (C.grid - 1))
            P.red_add_u64(xctr, inc)
        xl = xb + Int64(ph) * Int64(C.xb)
        xsl = xsb + Int64(ph) * Int64(C.xsb)
        if is_o:
            aoff = Int64(0)
            if cutlass.const_expr(self.out_mode == OUT_PUSH):
                aph = Int32(P.ld_relaxed_u32(actr + Int64(4)) & Uint32(1))
                aoff = Int64(rank) * Int64(slot_bytes) + Int64(aph) * Int64(slot_bytes) * Int64(self.world)
            self.o_role(base, tm, xl, xsl, rows, yout, peers, mc, aoff, blk, warp, lane)
        else:
            self.v_role(base, xin, rows, s_row, s_head, xl, xsl, blk - Int32(NO), tid, warp, lane)
        core.sync_threads()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if is_o:
            if warp == Int32(4):
                T.tc_fence_after()
                T.tmem_free(tm, TMEM_COLS)


# ---------------------------------------------------------------- host side


class BackRunner:
    """The fused back units of one device: compiled kernels per (tok, out mode, world, multicast), the X Lamport
    halves + phase counter, and weight packing. Not thread-safe; one per device."""

    def __init__(self, device, heads: int = 8):
        import torch

        self.device = device
        self.heads = heads
        self._k = {}
        c = BackCfg(heads, 16)
        self.xb = torch.full((2, c.xb), 255, dtype=torch.uint8, device=device)
        self.xsb = torch.full((2, c.xsb), 255, dtype=torch.uint8, device=device)
        self.xctr = torch.zeros(1, dtype=torch.int64, device=device)

    def kernel(self, tok: int, out_mode: int, world: int, mcast: bool):
        key = (tok, out_mode, world, mcast)
        k = self._k.get(key)
        if k is None:
            z = Int64(0)
            k = cute.compile(BackTc(BackCfg(self.heads, tok), out_mode, world, mcast), z, z, z, Int32(1), Int32(0),
                             Int32(0), z, z, z, z, z, z, z, Int32(0), Int32(0), cuda.CUstream(0))
            self._k[key] = k
        return k

    def pack(self, wo_u8, so_il, wv):
        """o_proj weight [6144, K_O] e4m3 (as u8), its swizzled scales (flashinfer block_scale_interleave, the stock
        SFA bytes), W_UV [heads, 256, 512] bf16 -> (O blob, V blob)."""
        pc = BackCfg(self.heads, 16).pack_cfg()
        return pack_o_tc(wo_u8, so_il, pc), pack_v_tc(wv, pc)

    def run(self, tok, out_mode, world, mcast, wo_blob, wv_blob, x, rows, yout=None, peers=None, mc=0, actr=None,
            slot_bytes=0, rank=0, stream=None):
        """x: [rows, heads, 512] bf16 view (stride(2) == 1); yout: [rows, 6144] bf16 (plain mode); push mode: peers =
        int64 tensor of the W workspace addresses (slice offset applied), mc = multicast VA or 0, actr = the plane's
        EpochCounter tensor."""
        import torch

        k = self.kernel(tok, out_mode, world, mcast)
        s = stream if stream is not None else torch.cuda.current_stream(self.device).cuda_stream
        k(Int64(wo_blob.data_ptr()), Int64(wv_blob.data_ptr()), Int64(x.data_ptr()), Int32(rows),
          Int32(x.stride(0)), Int32(x.stride(1)), Int64(self.xb.data_ptr()), Int64(self.xsb.data_ptr()),
          Int64(self.xctr.data_ptr()), Int64(yout.data_ptr() if yout is not None else 0),
          Int64(peers.data_ptr() if peers is not None else 0), Int64(mc),
          Int64(actr.data_ptr() if actr is not None else 0), Int32(slot_bytes), Int32(rank), cuda.CUstream(s))
