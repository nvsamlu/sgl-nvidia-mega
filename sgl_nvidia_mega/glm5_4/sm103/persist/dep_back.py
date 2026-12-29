# SPDX-License-Identifier: Apache-2.0
"""depmk-1 DEP-S2: the back pair of one GLM-5.4 decode layer at attention TP 1 (DEP: all 64 heads on the rank,
o_proj K 16384) -- W_UV + MXFP8 quantization + o_proj -- as ONE persistent launch, rows <= 16, reading the SERVED
weights in place (no packed copies).

It replaces the served pair (rows <= 8: bf16_bmm_small_m_mxfp8 -> FlashInfer cute-dsl split-K MXFP8 GEMM; rows 9-16:
nvjet bf16 bmm -> mxfp8_quantize -> the same GEMM). Units are plmk-2's (persist/back_tc.py), widened to H64, with
dedicated producer warps so no consumer ever waits on a copy issue:
  O (blk < 96, clusters of 2): CTA 2p + r = m-tile p (128 output features), K half r (64 K-blocks of 128 = heads
    32r .. 32r + 31). Producer warp 5 streams K-blocks through a ring of NS slots: a 2-D TMA box (128 rows x 128 B,
    128-B swizzle = the SW128 K-major image) of o_proj.weight [6144, 16384] e4m3 + the stock SFA atom (512 B) of
    o_proj.weight_scale_inv_swizzled; it never waits on the predecessor (weights are constant), so under an early
    PDL trigger it prefetches during the attention. Warps 0-3 Lamport-poll X one K-block each per chunk of 4 into a
    ring of NBS B-image chunks (no-swizzle K-major + SFB atoms); MMA warp 4: per K-block SFA copy + (SFB copy + 4
    block-scaled MXF8 MMAs M128 x N TOK x K32), a slot freed by tcgen05.commit; epilogue: TMEM -> registers, the
    peer half's rows st.async to the peer, own rows sk0 + sk1 (fp32, = stock split-K 2), bf16 RN, 16-B vectors to Y.
  V (blk >= 96): NV CTAs; units u = (head, group pair): 256 units of two 32-column groups (one MXFP8 block each) of
    one head, in an order that alternates the two K halves. Producer warp 8 fills a ring of SV unit stages: the
    pair's 64 KB of W_UV (w_vc storage [64, 256, 512] bf16, contiguous; the first SV before the PDL wait) + the
    head's attention rows (TOK x 1 KB bulk copies, after it; rows >= `rows` repeat row rows - 1). Warps 0-7: stock
    bf16_bmm_small_m_mxfp8 arithmetic (8-way K split, mma.sync m16n8k16 in the stock order, warp-order fp32 sum from
    0, bf16 RN, stock ue8m0 + satfinite e4m3), X / XS as whole 32-B sectors (st.relaxed.gpu) into the Lamport X
    buffer of the current phase.
X handoff (as back_tc): two Lamport halves (0xFFFFFFFF = empty) sized for 16 tokens, phase = bit 0 of the high word of a
64-bit counter read after the PDL wait (before any commit of this CTA: a consumer barrier separates them); every CTA
re-arms its share of the other half and commits once (block 0 adds 2^32 - (grid - 1), the others 1). Buffers and
counter belong to one device; every call on them must be this kernel.
Barriers: non-aligned barrier.sync only (warps may arrive diverged).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass.experimental.cuda import TensorMap, TensorMapL2Promotion, TensorMapSwizzle, create_tensor_map_tiled
from cutlass.memory import SmemAllocator

from sgl_nvidia_mega.glm5_3.sm103.primitives import ptx_tc as T
from sgl_nvidia_mega.glm5_3.sm103.primitives.ptx_core import ptx_op
from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_core as core
from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_sys as sysx

from . import pmk_ptx as Q
from . import tc_ptx as P

HID = 6144
KVL = 512
HEADS = 64
K_O = HEADS * 256  # 16384
KH = K_O // 2  # 8192 per O half
KBL = KH // 128  # 64 K-blocks per O CTA
NGR = HEADS * 8  # 512 groups of 32 W_UV columns
VG = 2  # groups per V unit (same head)
NU = NGR // VG  # 256 units
VT = 2 * VG  # 16-column tiles per unit
WU = VG * 32 * KVL * 2  # 65536 B of W_UV per unit
SLOT = 17408  # 16384 SW128 weight image + 512 SFA atom, padded to 1 KB
BLKB = 16896
NO = 96
THREADS = 288  # 9 warps: O 0-3 poll/epilogue, 4 MMA, 5 producer, 6-8 idle; V 0-7 compute, 8 producer
NCONS = 256  # every warp but the producer
SMEM_MAX = 232448
TOK_MAX = 16
CK = 4  # K-blocks per X chunk (one per poll warp)
NCH = KBL // CK

MB_WFULL, MB_WEMPTY, MB_BFULL, MB_BEMPTY, MB_ACCF, MB_RFULL, MB_TMEM = 0, 128, 256, 320, 384, 392, 400
MB_VFULL, MB_VEMPTY = 0, 128
T_D, T_SFA, T_SFB = 0, 32, 96
NSF = 16  # TMEM scale slots per operand (reuse distance > NS: a slot's MMAs completed before its weights were refilled)
TMEM_COLS = 256
NSTAMP = 8
BAR_V, BAR_EPI, BAR_CONS = 1, 2, 3


@ptx_op()
def barrier_cta_all():
    """Non-aligned ``barrier.sync 0``: all CTA threads; legal when warps arrive diverged (bar.sync is .aligned: UB
    there, plmk-3's TpBack bug)."""
    return "barrier.sync 0;", "", ()


@ptx_op()
def barrier_named_na(bid: int, n: int):
    return f"barrier.sync {bid}, {n};", "", ()


@ptx_op(Uint32)
def mbar_test_wait(bar, parity):
    """1 if the phase with ``parity`` (a register) has completed, else 0; never blocks (test_wait)."""
    code = ("{ .reg .pred P; mbarrier.test_wait.parity.shared::cta.b64 P, [$1], $2; selp.u32 $0, 1, 0, P; }")
    return code, "=r,r,r", (bar, Int32(parity))


@ptx_op()
def tma_load_2d(dst, tmap, x, y, bar, policy):
    """2-D tile copy global -> shared (``tmap``: generic address of the tensor map), completing on ``bar``."""
    code = ("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[$0], [$1, {$2, $3}], [$4], $5;")
    return code, "r,l,r,r,r,l", (dst, tmap, Int32(x), Int32(y), bar, Uint64(policy))


class DepCfg:
    def __init__(self, tok: int = 8, nv: int = 56, ns: int | None = None, nbs: int = 4, sv: int | None = None,
                 ko: int = 0, vfirst: bool = False):
        # ko > 0: the O producer issues ko ring slots, then holds the rest until its X chunk 0 is in (BFULL[0]), so
        # the start-up HBM queue is V's weights + x (the critical path), not 18 MB of O prefill; 0 = no gate.
        # vfirst: V CTAs take blocks 0 .. NV-1 (launched first when another kernel still holds SMs).
        self.ko, self.vfirst = ko, vfirst
        if tok not in (8, 16):
            raise ValueError("tok 8|16")
        if nv % 2 or nv < 2:
            raise ValueError("NV must be even (clusters of 2)")
        self.tok, self.nb, self.nv, self.nbs = tok, tok // 8, nv, nbs
        self.grid = NO + nv
        # O shared memory: [barriers 1 KB][weight ring NS x SLOT][B chunk ring NBS x CB][recv][sy]
        self.cb = CK * 512 + CK * tok * 128  # SFB atoms first (512-B aligned), then the CK B images
        self.o_recv = 64 * tok * 4
        self.o_sy = tok * 64 * 2
        rest = nbs * self.cb + self.o_recv + self.o_sy
        self.ns = ns or min(NSF, (SMEM_MAX - 2048 - rest) // SLOT)
        if self.ns < 2 or self.ns > NSF:
            raise ValueError(f"ring slots {self.ns}")
        self.off_ring = 1024
        self.off_bring = self.off_ring + self.ns * SLOT
        self.off_recv = self.off_bring + nbs * self.cb
        self.off_sy = self.off_recv + self.o_recv
        o_total = self.off_sy + self.o_sy
        # V shared memory: [barriers 1 KB][unit ring SV x (WU + TOK x 1 KB)][red][out][x][xs]
        self.vstage = WU + tok * 1024
        self.v_red = VT * 8 * 16 * tok * 4
        self.v_out = VG * tok * 32 * 4
        self.v_x = VG * tok * 32
        self.v_xs = VG * 32
        v_other = self.v_red + self.v_out + self.v_x + self.v_xs
        self.sv = sv or min(8, (max(o_total, SMEM_MAX - 2048) - 1024 - v_other) // self.vstage)
        if self.sv < 1 or self.sv > 16:
            raise ValueError("V ring")
        self.off_vring = 1024
        self.off_red = self.off_vring + self.sv * self.vstage
        self.off_out = self.off_red + self.v_red
        self.off_x = self.off_out + self.v_out
        self.off_xs = self.off_x + self.v_x
        v_total = self.off_xs + self.v_xs
        self.smem = max(o_total, v_total)
        if self.smem > SMEM_MAX - 1024:
            raise ValueError(f"shared memory {self.smem}")
        self.xb = TOK_MAX * K_O  # bytes of one X half
        self.xsb = NGR * 32  # bytes of one XS half

    def desc(self):
        return dict(tok=self.tok, nv=self.nv, grid=self.grid, ns=self.ns, nbs=self.nbs, sv=self.sv, cb=self.cb,
                    smem=self.smem, threads=THREADS, ko=self.ko, vfirst=self.vfirst)


class DepBack:
    def __init__(self, cfg: DepCfg, stamp: bool = False):
        self.c = cfg
        self.stamp = stamp

    @cute.jit
    def __call__(self, wo: Int64, so: Int64, wv: Int64, xin: Int64, rows: Int32, s_row: Int32, s_head: Int32,
                 xb: Int64, xsb: Int64, xctr: Int64, yout: Int64, stamps: Int64, stream: cuda.CUstream):
        # o_proj.weight [6144, 16384] e4m3 viewed as {16384 B, 6144 rows}: one box = one K-block image (SW128)
        tmap = create_tensor_map_tiled(wo, Uint8, [K_O, HID], [K_O // 16], [128, 128],
                                       swizzle=TensorMapSwizzle.s128b, l2_promotion=TensorMapL2Promotion.l2_256b)
        self.kernel(tmap, so, wv, xin, rows, s_row, s_head, xb, xsb, xctr, yout, stamps).launch(
            grid=[self.c.grid, 1, 1], block=[THREADS, 1, 1], cluster=[2, 1, 1], stream=stream, use_pdl=True,
            min_blocks_per_mp=1)

    @cute.jit
    def mark(self, stp: Int64, k: int, on):
        if cutlass.const_expr(self.stamp):
            if on:
                core.st_global_u64(stp + Int64(8 * k), sysx.globaltimer())

    # ------------------------------------------------------------------ role O

    @cute.jit
    def o_producer(self, base: Int32, tmp: Int64, so: Int64, p: Int32, r: Int32):
        """Warp 5 lane 0: all KBL K-blocks of (p, r) through the ring; never waits on the predecessor."""
        C = self.c
        NS = C.ns
        mb = base
        ring = base + Int32(C.off_ring)
        pol = core.l2_policy("evict_first")
        gate = Int32(1)  # ko: at most ko slots in flight until X chunk 0 is in (BFULL[0] phase 0), then the ring
        for i in cutlass.range(KBL, unroll=1):
            s = i % Int32(NS)
            if cutlass.const_expr(0 < C.ko < C.ns):
                if gate == Int32(1):
                    if i >= Int32(C.ko):
                        if mbar_test_wait(mb + Int32(MB_BFULL), Int32(0)) == Uint32(1):
                            gate = Int32(0)
                        else:
                            pi = i - Int32(C.ko)
                            core.mbarrier_wait_parity(mb + Int32(MB_WFULL) + (pi % Int32(NS)) * Int32(8),
                                                      (pi // Int32(NS)) & Int32(1))
            if i >= Int32(NS):
                core.mbarrier_wait_parity(mb + Int32(MB_WEMPTY) + s * Int32(8), ((i // Int32(NS)) - Int32(1))
                                          & Int32(1))
            kt = r * Int32(KBL) + i
            core.mbarrier_arrive_expect_tx(mb + Int32(MB_WFULL) + s * Int32(8), Int32(BLKB))
            tma_load_2d(ring + s * Int32(SLOT), tmp, kt * Int32(128), p * Int32(128),
                        mb + Int32(MB_WFULL) + s * Int32(8), pol)
            core.bulk_copy_g2s(ring + s * Int32(SLOT) + Int32(16384),
                               so + Int64(p * Int32(K_O // 128) + kt) * Int64(512), Int32(512),
                               mb + Int32(MB_WFULL) + s * Int32(8), pol)

    @cute.jit
    def o_poll(self, bimg: Int32, sfb: Int32, xl: Int64, xsl: Int64, r: Int32, kb: Int32, lane: Int32):
        """This warp's K-block kb of half r: X (all TOK tokens) -> the B image (no-swizzle K-major, 8 K-cores of
        TOK x 16 B); XS of its 4 groups -> the SFB atom (byte t * 16 + group)."""
        C = self.c
        TOK = C.tok
        nvec = TOK * 8 // 32
        addrs = []
        for j in cutlass.range_constexpr(nvec):
            cidx = Int32(j * 32) + lane
            t = cidx // Int32(8)
            kc = cidx % Int32(8)
            addrs.append(xl + Int64(t * Int32(K_O) + r * Int32(KH) + kb * Int32(128) + kc * Int32(16)))
        gl = lane % Int32(4)
        addrs.append(xsl + Int64((r * Int32(KH // 32) + kb * Int32(4) + gl) * Int32(32)))
        w = P.poll_v4(addrs, True)
        for j in cutlass.range_constexpr(nvec):
            cidx = Int32(j * 32) + lane
            t = cidx // Int32(8)
            kc = cidx % Int32(8)
            P.st_shared_v4_u32(bimg + kc * Int32(TOK * 16) + (t // Int32(8)) * Int32(128) + (t % Int32(8)) * Int32(16),
                               w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3])
        if lane < Int32(4):
            for t in cutlass.range_constexpr(TOK):
                wd = w[4 * nvec + t // 4]
                P.st_shared_u8(sfb + lane + Int32(t * 16), (wd >> Uint32(8 * (t % 4))) & Uint32(0xFF))
        core.fence_proxy_async_shared_cta()
        cute.arch.sync_warp()

    @cute.jit
    def o_role(self, base: Int32, tm: Int32, xl: Int64, xsl: Int64, rows: Int32, yout: Int64, stp: Int64, blk: Int32,
               tid: Int32, warp: Int32, lane: Int32):
        C = self.c
        TOK = C.tok
        NS = C.ns
        NBS = C.nbs
        p = blk // Int32(2)
        r = blk % Int32(2)
        mb = base
        ring = base + Int32(C.off_ring)
        bring = base + Int32(C.off_bring)
        if warp == Int32(4):
            lead = T.elect_leader()
            idesc = Uint32(P.idesc_mxf8(128, TOK))
            bstep = (2 * TOK * 16) >> 4
            for kb in cutlass.range(KBL, unroll=1):
                s = kb % Int32(NS)
                c = kb // Int32(CK)
                q = kb % Int32(CK)
                bs = c % Int32(NBS)
                if q == Int32(0):
                    core.mbarrier_wait_parity(mb + Int32(MB_BFULL) + bs * Int32(8), (c // Int32(NBS)) & Int32(1))
                core.mbarrier_wait_parity(mb + Int32(MB_WFULL) + s * Int32(8), (kb // Int32(NS)) & Int32(1))
                T.tc_fence_after()
                sl = kb % Int32(NSF)
                slot = ring + s * Int32(SLOT)
                cbase = bring + bs * Int32(C.cb)
                P.cp_sf(lead, tm + Int32(T_SFA) + sl * Int32(4), T.smem_desc(slot + Int32(16384), 0, 128, 0))
                acc = (kb + Int32(KBL - 1)) // Int32(KBL)
                P.okb_burst(lead, tm + Int32(T_D), T.smem_desc(slot, 16, 1024, 2),
                            T.smem_desc(cbase + Int32(CK * 512) + q * Int32(TOK * 128), TOK * 16, 128, 0),
                            tm + Int32(T_SFA) + sl * Int32(4), tm + Int32(T_SFB) + sl * Int32(4), acc, idesc,
                            T.smem_desc(cbase + q * Int32(512), 0, 128, 0), mb + Int32(MB_WEMPTY) + s * Int32(8),
                            bstep=bstep, commit=True)
                if q == Int32(CK - 1):
                    P.tc_commit(lead, mb + Int32(MB_BEMPTY) + bs * Int32(8))
            P.tc_commit(lead, mb + Int32(MB_ACCF))
            cute.arch.sync_warp()
        elif warp < Int32(4):
            q = warp
            for c in cutlass.range(NCH, unroll=1):
                bs = c % Int32(NBS)
                if c >= Int32(NBS):
                    core.mbarrier_wait_parity(mb + Int32(MB_BEMPTY) + bs * Int32(8), ((c // Int32(NBS)) - Int32(1))
                                              & Int32(1))
                cbase = bring + bs * Int32(C.cb)
                self.o_poll(cbase + Int32(CK * 512) + q * Int32(TOK * 128), cbase + q * Int32(512), xl, xsl, r,
                            c * Int32(CK) + q, lane)
                if lane == Int32(0):
                    core.mbarrier_arrive(mb + Int32(MB_BFULL) + bs * Int32(8))
                if c == Int32(0):
                    self.mark(stp, 3, tid == Int32(0))
            self.mark(stp, 4, tid == Int32(0))
            # epilogue: split-K pair reduce (sk0 + sk1, stock order), bf16, Y
            peer = r ^ Int32(1)
            row64 = Int32(32) * (warp % Int32(2)) + lane
            recv = base + Int32(C.off_recv)
            core.mbarrier_wait_parity(mb + Int32(MB_ACCF), Int32(0))
            T.tc_fence_after()
            self.mark(stp, 5, tid == Int32(0))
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
                barrier_named_na(BAR_EPI, 64)
                for k in cutlass.range_constexpr((TOK * 8) // 64):
                    idx = row64 + Int32(64 * k)
                    t = idx // Int32(8)
                    vv = idx % Int32(8)
                    if t < rows:
                        w4 = P.ld_shared_v4_u32(sy + (t * Int32(64) + vv * Int32(8)) * Int32(2))
                        P.st_plain_v4(yout + Int64((t * Int32(HID) + p * Int32(128) + r * Int32(64) + vv * Int32(8))
                                                   * Int32(2)), w4[0], w4[1], w4[2], w4[3])
                self.mark(stp, 6, (lane == Int32(0)) & (warp == Int32(2) * r))

    # ------------------------------------------------------------------ role V

    @cute.jit
    def unit_head(self, u: Int32):
        hidx = u // Int32(4)
        return hidx // Int32(2) + Int32(32) * (hidx % Int32(2))

    @cute.jit
    def v_producer(self, base: Int32, wv: Int64, xin: Int64, rows: Int32, s_row: Int32, s_head: Int32, j: Int32,
                   nmine: Int32):
        """Warp 8 lane 0: unit stages = 64 KB of W_UV (the first SV before the PDL wait) + the head's TOK attention
        rows (after it)."""
        C = self.c
        TOK = C.tok
        NV = C.nv
        SV = C.sv
        mb = base
        vring = base + Int32(C.off_vring)
        pol = core.l2_policy("evict_first")
        # unit 0's weights before the PDL wait; after it, unit 0's rows FIRST (one TMA queue per SM: rows issued
        # behind another unit's 64 KB land ~1.5 us later and hold back X chunk 0), then unit by unit
        if nmine > Int32(0):
            head0 = self.unit_head(j)
            g00 = head0 * Int32(8) + (j % Int32(4)) * Int32(VG)
            core.mbarrier_expect_tx(mb + Int32(MB_VFULL), Int32(WU))
            for h in cutlass.range_constexpr(2):
                core.bulk_copy_g2s(vring + Int32(h * (WU // 2)),
                                   wv + Int64(g00) * Int64(32 * KVL * 2) + Int64(h * (WU // 2)), Int32(WU // 2),
                                   mb + Int32(MB_VFULL), pol)
        core.pdl_wait()
        for i in cutlass.range(nmine, unroll=1):
            st = i % Int32(SV)
            u = j + i * Int32(NV)
            head = self.unit_head(u)
            stb = vring + st * Int32(C.vstage)
            fb = mb + Int32(MB_VFULL) + st * Int32(8)
            if i >= Int32(1):
                if i >= Int32(SV):
                    core.mbarrier_wait_parity(mb + Int32(MB_VEMPTY) + st * Int32(8), ((i // Int32(SV)) - Int32(1))
                                              & Int32(1))
                g0 = head * Int32(8) + (u % Int32(4)) * Int32(VG)
                core.mbarrier_expect_tx(fb, Int32(WU))
                for h in cutlass.range_constexpr(2):
                    core.bulk_copy_g2s(stb + Int32(h * (WU // 2)),
                                       wv + Int64(g0) * Int64(32 * KVL * 2) + Int64(h * (WU // 2)), Int32(WU // 2),
                                       fb, pol)
            core.mbarrier_arrive_expect_tx(fb, Int32(TOK * 1024))
            for t in cutlass.range_constexpr(TOK):
                tc = Int32(t)
                if tc >= rows:
                    tc = rows - Int32(1)
                core.bulk_copy_g2s(stb + Int32(WU + t * 1024),
                                   xin + (Int64(tc) * Int64(s_row) + Int64(head) * Int64(s_head)) * Int64(2),
                                   Int32(1024), fb)

    @cute.jit
    def v_role(self, base: Int32, xl: Int64, xsl: Int64, j: Int32, nmine: Int32, stp: Int64, tid: Int32,
               warp: Int32, lane: Int32):
        C = self.c
        TOK = C.tok
        NB = C.nb
        NV = C.nv
        SV = C.sv
        mb = base
        vring = base + Int32(C.off_vring)
        red = base + Int32(C.off_red)
        sout = base + Int32(C.off_out)
        sx = base + Int32(C.off_x)
        sxs = base + Int32(C.off_xs)
        kw = warp
        g = lane // Int32(4)
        q4 = lane % Int32(4)
        for i in cutlass.range(nmine, unroll=1):
            st = i % Int32(SV)
            u = j + i * Int32(NV)
            head = self.unit_head(u)
            g0 = head * Int32(8) + (u % Int32(4)) * Int32(VG)
            stb = vring + st * Int32(C.vstage)
            core.mbarrier_wait_parity(mb + Int32(MB_VFULL) + st * Int32(8), (i // Int32(SV)) & Int32(1))
            # B fragments (attention rows): token nb * 8 + g, k = kw * 64 + c * 32 + q4 * 8 .. + 8
            xw = []
            for nb in cutlass.range_constexpr(NB):
                for c in cutlass.range_constexpr(2):
                    xv = P.ld_shared_v4_u32(stb + Int32(WU) + ((Int32(nb * 8) + g) * Int32(KVL) + kw * Int32(64)
                                                               + Int32(c * 32) + q4 * Int32(8)) * Int32(2))
                    xw.append(xv)
            for ti in cutlass.range_constexpr(VT):
                acc = [[Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)] for _ in range(NB)]
                for c in cutlass.range_constexpr(2):
                    # A fragments (W_UV rows n = 16 ti + g (+ 8), k as above) from the w_vc storage [n][512]
                    wb = stb + ((Int32(ti * 16) + g) * Int32(KVL) + kw * Int32(64) + Int32(c * 32) + q4 * Int32(8)) \
                        * Int32(2)
                    lo = P.ld_shared_v4_u32(wb)
                    hi = P.ld_shared_v4_u32(wb + Int32(8 * KVL * 2))
                    for nb in cutlass.range_constexpr(NB):
                        xv = xw[nb * 2 + c]
                        a1 = core.mma_m16n8k16_bf16((lo[0], hi[0], lo[1], hi[1]), (xv[0], xv[1]), tuple(acc[nb]))
                        a2 = core.mma_m16n8k16_bf16((lo[2], hi[2], lo[3], hi[3]), (xv[2], xv[3]), a1)
                        acc[nb] = [a2[0], a2[1], a2[2], a2[3]]
                rb = red + ((Int32(ti * 8) + kw) * Int32(16)) * Int32(TOK * 4)
                for nb in cutlass.range_constexpr(NB):
                    tk = Int32(nb * 8) + Int32(2) * q4
                    P.st_shared_v2_f32(rb + (g * Int32(TOK) + tk) * Int32(4), acc[nb][0], acc[nb][1])
                    P.st_shared_v2_f32(rb + ((g + Int32(8)) * Int32(TOK) + tk) * Int32(4), acc[nb][2], acc[nb][3])
            barrier_named_na(BAR_V, NCONS)
            if tid == Int32(0):
                core.fence_proxy_async_shared_cta()
                core.mbarrier_arrive(mb + Int32(MB_VEMPTY) + st * Int32(8))
            # warp-order sum over the 8 K-split warps from 0.0, bf16 rounding -> sout [gi][tok][32]
            NQ = VT * 16 * (TOK // 4)
            if tid < Int32(NQ):
                ti = tid // Int32(16 * (TOK // 4))
                rem = tid % Int32(16 * (TOK // 4))
                col = rem // Int32(TOK // 4)
                t4 = rem % Int32(TOK // 4)
                sacc = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                for k in cutlass.range_constexpr(8):
                    pv = P.ld_shared_v4_f32(red + (((ti * Int32(8) + Int32(k)) * Int32(16) + col) * Int32(TOK)
                                                   + t4 * Int32(4)) * Int32(4))
                    for e in cutlass.range_constexpr(4):
                        sacc[e] = core.add_rn(sacc[e], pv[e])
                gi = ti // Int32(2)
                cg = (ti % Int32(2)) * Int32(16) + col
                for e in cutlass.range_constexpr(4):
                    core.st_shared_f32(sout + ((gi * Int32(TOK) + t4 * Int32(4) + Int32(e)) * Int32(32) + cg)
                                       * Int32(4), P.bf16_round(sacc[e]))
            barrier_named_na(BAR_V, NCONS)
            # quantization: warp kw takes (group, token) rows kw, kw + 8, ...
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
            barrier_named_na(BAR_V, NCONS)
            if tid < Int32(VG * TOK * 2):
                gi = tid // Int32(2 * TOK)
                t = (tid // Int32(2)) % Int32(TOK)
                hf = tid % Int32(2)
                wv4 = P.ld_shared_v4_u32(sx + (gi * Int32(TOK) + t) * Int32(32) + hf * Int32(16))
                P.st_relaxed_v4(xl + Int64(t * Int32(K_O) + (g0 + gi) * Int32(32) + hf * Int32(16)),
                                wv4[0], wv4[1], wv4[2], wv4[3])
            elif tid >= Int32(NCONS - 2 * VG):
                uu = tid - Int32(NCONS - 2 * VG)
                gi = uu // Int32(2)
                hf = uu % Int32(2)
                wv4 = P.ld_shared_v4_u32(sxs + gi * Int32(32) + hf * Int32(16))
                P.st_relaxed_v4(xsl + Int64((g0 + gi) * Int32(32) + hf * Int32(16)), wv4[0], wv4[1], wv4[2], wv4[3])
            if i == Int32(0):
                self.mark(stp, 3, tid == Int32(0))
        self.mark(stp, 4, tid == Int32(0))

    # ------------------------------------------------------------------ kernel

    @cute.kernel
    def kernel(self, tmap: cutlass.GridConstant[TensorMap], so: Int64, wv: Int64, xin: Int64, rows: Int32,
               s_row: Int32, s_head: Int32, xb: Int64, xsb: Int64, xctr: Int64, yout: Int64, stamps: Int64):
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
        stp = stamps + Int64(blk) * Int64(8 * NSTAMP)
        self.mark(stp, 0, tid == Int32(0))
        is_o = blk < Int32(NO)
        j = blk - Int32(NO)
        ob = blk
        if cutlass.const_expr(C.vfirst):
            is_o = blk >= Int32(C.nv)
            j = blk
            ob = blk - Int32(C.nv)
        nmine = (Int32(NU - 1) - j) // Int32(C.nv) + Int32(1)  # V CTAs only
        if tid == Int32(0):
            if is_o:
                for s in cutlass.range_constexpr(C.ns):
                    core.mbarrier_init(mb + Int32(MB_WFULL + 8 * s), 1)
                    core.mbarrier_init(mb + Int32(MB_WEMPTY + 8 * s), 1)
                for bb in cutlass.range_constexpr(C.nbs):
                    core.mbarrier_init(mb + Int32(MB_BFULL + 8 * bb), 4)
                    core.mbarrier_init(mb + Int32(MB_BEMPTY + 8 * bb), 1)
                core.mbarrier_init(mb + Int32(MB_ACCF), 1)
                core.mbarrier_init(mb + Int32(MB_RFULL), 1)
                core.mbarrier_arrive_expect_tx(mb + Int32(MB_RFULL), Int32(64 * C.tok * 4))
            else:
                for s in cutlass.range_constexpr(C.sv):
                    core.mbarrier_init(mb + Int32(MB_VFULL + 8 * s), 1)
                    core.mbarrier_init(mb + Int32(MB_VEMPTY + 8 * s), 1)
                for uu in cutlass.range_constexpr(C.v_xs // 4):
                    core.st_shared_u32(base + Int32(C.off_xs + 4 * uu), Uint32(0))
            core.fence_mbarrier_init_release_cluster()
        if is_o:
            if warp == Int32(4):
                T.tmem_alloc(mb + Int32(MB_TMEM), TMEM_COLS)
        T.tc_fence_before()
        barrier_cta_all()
        T.tc_fence_after()
        tm = Int32(core.ld_shared_u32(mb + Int32(MB_TMEM)))
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        core.pdl_launch_dependents()
        self.mark(stp, 1, tid == Int32(0))
        is_prod = Int32(0)
        if is_o:
            if warp == Int32(5):
                is_prod = Int32(1)
        else:
            if warp == Int32(8):
                is_prod = Int32(1)
        if is_prod == Int32(1):
            if lane == Int32(0):
                if is_o:
                    self.o_producer(base, tmap.get_ptr().toint(), so, ob // Int32(2), ob % Int32(2))
                else:
                    self.v_producer(base, wv, xin, rows, s_row, s_head, j, nmine)
        else:
            core.pdl_wait()
            self.mark(stp, 2, tid == Int32(0))
            # X phase (read by every consumer thread before this CTA's commit); re-arm this CTA's share of the
            # other half; commit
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
                        P.st_plain_v4(xsb + Int64(oth) * Int64(C.xsb) + Int64(i - Int32(NXV)) * Int64(16), ff, ff,
                                      ff, ff)
            barrier_named_na(BAR_CONS, NCONS)
            if tid == Int32(0):
                inc = Int64(1)
                if blk == Int32(0):
                    inc = Int64((1 << 32) - (C.grid - 1))
                P.red_add_u64(xctr, inc)
            xl = xb + Int64(ph) * Int64(C.xb)
            xsl = xsb + Int64(ph) * Int64(C.xsb)
            if is_o:
                self.o_role(base, tm, xl, xsl, rows, yout, stp, ob, tid, warp, lane)
            else:
                self.v_role(base, xl, xsl, j, nmine, stp, tid, warp, lane)
        barrier_cta_all()
        self.mark(stp, 7, tid == Int32(0))
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if is_o:
            if warp == Int32(4):
                T.tc_fence_after()
                T.tmem_free(tm, TMEM_COLS)


# ---------------------------------------------------------------- host side


class DepRunner:
    """The DEP back pair of one device: compiled kernels per (tok, stamp), the X Lamport halves + phase counter.
    Weights are the served tensors: o_proj.weight [6144, 16384] e4m3, o_proj.weight_scale_inv_swizzled (FlashInfer
    128x4 interleave of the [6144, 512] ue8m0 scales), W_UV storage wv [64, 256, 512] bf16 contiguous (= the server's
    w_vc.transpose(1, 2))."""

    def __init__(self, device, nv: int | None = None, ns: int | None = None, nbs: int = 4, sv: int | None = None,
                 ko: int = 4, vfirst: bool = True):
        import torch

        self.device = device
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.nv = nv or min(64, ((sms - NO) // 2) * 2)
        self.ns, self.nbs, self.sv, self.ko, self.vfirst = ns, nbs, sv, ko, vfirst
        self._k = {}
        c = DepCfg(16, self.nv, ns, nbs, sv, ko, vfirst)
        self.xb = torch.full((2, c.xb), 255, dtype=torch.uint8, device=device)
        self.xsb = torch.full((2, c.xsb), 255, dtype=torch.uint8, device=device)
        self.xctr = torch.zeros(1, dtype=torch.int64, device=device)
        self.stamps = torch.zeros((NO + self.nv) * NSTAMP, dtype=torch.int64, device=device)

    def cfg(self, tok: int) -> DepCfg:
        return DepCfg(tok, self.nv, self.ns, self.nbs, self.sv, self.ko, self.vfirst)

    def kernel(self, tok: int, stamp: bool = False):
        key = (tok, stamp)
        k = self._k.get(key)
        if k is None:
            z = Int64(0)
            k = cute.compile(DepBack(self.cfg(tok), stamp), z, z, z, z, Int32(1), Int32(0), Int32(0), z, z, z, z, z,
                             cuda.CUstream(0))
            self._k[key] = k
        return k

    @staticmethod
    def check_weights(wo, so, wv):
        import torch

        assert wo.dtype in (torch.float8_e4m3fn, torch.uint8) and tuple(wo.shape) == (HID, K_O) and wo.is_contiguous()
        assert so.numel() >= HID * (K_O // 32) and so.is_contiguous()
        assert wv.dtype == torch.bfloat16 and tuple(wv.shape) == (HEADS, 256, KVL) and wv.is_contiguous()
        assert wo.data_ptr() % 16 == 0 and so.data_ptr() % 16 == 0 and wv.data_ptr() % 16 == 0

    def run(self, tok, wo, so, wv, x, rows, yout, stamp=False, stream=None):
        """x: [rows, 64, 512] bf16 view (stride(2) == 1, 16-B aligned rows); yout: [rows, 6144] bf16."""
        import torch

        k = self.kernel(tok, stamp)
        s = stream if stream is not None else torch.cuda.current_stream(self.device).cuda_stream
        k(Int64(wo.data_ptr()), Int64(so.data_ptr()), Int64(wv.data_ptr()), Int64(x.data_ptr()), Int32(rows),
          Int32(x.stride(0)), Int32(x.stride(1)), Int64(self.xb.data_ptr()), Int64(self.xsb.data_ptr()),
          Int64(self.xctr.data_ptr()), Int64(yout.data_ptr()), Int64(self.stamps.data_ptr()), cuda.CUstream(s))
