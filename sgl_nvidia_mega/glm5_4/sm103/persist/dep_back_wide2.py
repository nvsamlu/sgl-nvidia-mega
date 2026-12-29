# SPDX-License-Identifier: Apache-2.0
"""depmk-2 DBW-O2: GLM-5.4's attention-TP1 (DEP) o_proj ([rows <= 128, 16384] MXFP8 x [6144, 16384] MXFP8 -> bf16)
as one persistent split-K launch in which each CTA computes MT m-tiles (128 output features each) from ONE operand
stream, and the S split-K CTAs of a cluster reduce-scatter their fp32 partials over DSMEM.

Why (t2 / p2): DBW-O (MT 1, split-K 2, 96 CTAs) and FlashInfer both take ~22-24 us cold and DBW-O ~17-21 us even warm
at R128: every CTA receives its 1.08 MB of weights AND its K half of the operand (R128: 1 MB), so the operand ingress
over 48 m-tiles (96 MB) equals the weight bytes. MT 2 halves it (48 MB at R128); S 4 keeps 96 CTAs (24 m-pairs x 4).

CTA blk: m-group q = blk // S (m-tiles MT q .. MT q + MT - 1), cluster rank s = blk % S (K-blocks s KB/S ..). Warps:
5 weight producer (MT SW128 boxes [128 B x 128 rows] + MT 512-B scale atoms per K-block, issued before the PDL wait),
6 operand producer (after it: box [128 B x TOK rows], rows >= `rows` zero, + the 512-B stock 128x4 atom), 4 MMA (per
K-block: SFA_m + SFB copies, then per K step one block-scaled MXF8 MMA M128 x N TOK x K32 per m-tile, accumulators at
TMEM columns m TOK), 0-3 epilogue (warp w = TMEM lanes 32 w .. = features 32 w + lane of each m-tile).
Reduce-scatter: after every CTA of the cluster has its accumulators (cluster barrier: the rings are free), rank j owns
token columns j SL .. j SL + SL - 1 (SL = TOK / S); each rank writes its partial of rank j's slice into rank j's
receive slot `s` (st.async; its own slice by st.shared), rank j sums slots 0 .. S - 1 in order (= K order: the split-K
S reduction), rounds to bf16, stages and stores its rows of Y [rows, 6144] as 16-B vectors.
Numerics: same MXFP8 operands, fp32 MMA accumulation in K order per split, fp32 sum of the S partials in rank order.
S 2 is DBW-O's (and FlashInfer's split-K-2 tactic's) order (bitwise); other S: accumulation reorder (Q2).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint8, Uint32, Uint64
from cutlass.experimental.cuda import TensorMap, TensorMapL2Promotion, TensorMapSwizzle, create_tensor_map_tiled
from cutlass.memory import SmemAllocator

from sgl_nvidia_mega.glm5_3.sm103.primitives import ptx_tc as T
from sgl_nvidia_mega.glm5_3.sm103.primitives.ptx_core import ptx_op
from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_core as core
from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_sys as sysx

from . import pmk_ptx as Q
from . import tc_ptx as P
from .dep_back import barrier_cta_all, barrier_named_na, tma_load_2d

HID = 6144
K_O = 16384
NMT = HID // 128  # 48 m-tiles
KBT = K_O // 128  # 128 K-blocks
THREADS = 224
SMEM_MAX = 232448
TOK_MAX = 128
NSF = 16  # default rotating scale slots (4 TMEM columns each); cfg.nsf
# TMEM: D_m at columns m TOK; scales from cfg.t_sf = MT TOK: SFA_m at t_sf + m nsf 4, SFB after them
TMEM_COLS = 512
NSTAMP = 8
MB_WFULL, MB_WEMPTY, MB_XFULL, MB_XEMPTY, MB_ACCF, MB_RFULL, MB_TMEM = 0, 128, 256, 384, 512, 520, 528
BAR_EPI = 2


def _kblock2(mt: int, dcols: int, sfreg: int) -> str:
    """$0 lead, $1 d (TMEM D of m-tile 0; m-tile m at + m dcols columns), $2 a desc (SW128 weight image of m-tile 0;
    m-tile m 16 KB further = + 1024 units), $3 b desc (SW128 operand image), $4 SFA TMEM of m-tile 0 (m-tile m at
    + sfreg m), $5 SFB TMEM, $6 accumulate flag of the first K step, $7 idesc, $8 weight-empty bar, $9 operand-empty bar,
    $10 SFA atom desc of m-tile 0 (m-tile m 512 B further = + 32 units), $11 SFB atom desc."""
    lines = ["{", ".reg .pred e, pa, pt;", f".reg .b64 a<{4 * mt}>, b<4>, ca<{mt}>;",
             f".reg .b32 id<4>, sa<{mt}>, dd<{mt}>;",
             "setp.ne.b32 e, $0, 0;", "setp.ne.b32 pa, $6, 0;", "setp.eq.b32 pt, 0, 0;"]
    for m in range(mt):
        lines.append(f"add.s64 ca{m}, $10, {32 * m}; add.u32 sa{m}, $4, {sfreg * m}; add.u32 dd{m}, $1, {dcols * m};")
    for m in range(mt):
        lines.append(f"@e {Q._CP_SF} [sa{m}], ca{m};")
    lines.append(f"@e {Q._CP_SF} [$5], $11;")
    for kk in range(4):
        lines.append(f"add.s64 b{kk}, $3, {2 * kk}; add.u32 id{kk}, $7, {Q._sf_ids(kk)};")
        for m in range(mt):
            lines.append(f"add.s64 a{4 * m + kk}, $2, {1024 * m + 2 * kk};")
    for kk in range(4):
        p = "pa" if kk == 0 else "pt"
        for m in range(mt):
            lines.append(f"@e {Q._MMA_MX} [dd{m}], a{4 * m + kk}, b{kk}, id{kk}, [sa{m}], [$5], {p};")
    lines.append(f"@e {Q._COMMIT} [$8];")
    lines.append(f"@e {Q._COMMIT} [$9];")
    lines.append("}")
    return "\n".join(lines)


def _mk_kblock2(mt: int, dcols: int, sfreg: int):
    code = _kblock2(mt, dcols, sfreg)

    @ptx_op()
    def f(lead, d, a, b, sfa, sfb, acc, idesc, bar_w, bar_x, cpa, cpb):
        return code, "r,r,l,l,r,r,r,r,r,r,l,l", (Int32(lead), Uint32(d), Uint64(a), Uint64(b), Uint32(sfa),
                                                  Uint32(sfb), Int32(acc), Uint32(idesc), Uint32(bar_w),
                                                  Uint32(bar_x), Uint64(cpa), Uint64(cpb))

    return f


_TMEM_LD = {1: Q.tmem_rows1, 2: Q.tmem_rows2, 3: Q.tmem_rows3, 4: Q._mk_tmem_rows(4)}


@ptx_op()
def st_shared_v4_b32(addr, a, b, c, d):
    return "st.shared.v4.b32 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", (Int32(addr), Uint32(a), Uint32(b), Uint32(c),
                                                                       Uint32(d))


def tok_for(rows: int, s: int = 4) -> int:
    """MMA N: a multiple of 16 and of 8 S (slices of whole 8-column TMEM loads), >= rows."""
    q = 16 if 8 * s <= 16 else 8 * s
    return max(q, (rows + q - 1) // q * q)


class WideCfg2:
    def __init__(self, tok: int, mt: int = 2, s: int = 4, ns: int | None = None, nx: int | None = None,
                 nsf: int | None = None):
        if mt not in (1, 2, 3) or s not in (1, 2, 4, 8) or NMT % mt:
            raise ValueError("mt 1|2|3, s 1|2|4|8")
        if tok % 16 or tok % (8 * s) or not 16 <= tok <= TOK_MAX:
            raise ValueError("tok")
        self.tok, self.mt, self.s = tok, mt, s
        self.kbl = KBT // s
        self.sl = tok // s
        # TMEM loads of CH columns (<= 32 registers per load) per slice chunk
        self.ch = next(c for c in (32, 24, 16, 8) if self.sl % c == 0)
        self.ngrp = NMT // mt
        self.grid = self.ngrp * s
        self.wslot = (mt * (16384 + 512) + 1023) // 1024 * 1024
        self.xslot = tok * 128 + 1024
        # post-mainloop reuse of the rings: receive slots [mt][s][4 warps][sl / 4][32][16 B], then bf16 staging
        self.recv_slot = self.sl * 128  # one (m, src, warp) slot
        self.recv_bytes = mt * s * 4 * self.recv_slot
        self.sy_bytes = self.sl * mt * 128 * 2
        self.rx_bytes = (s - 1) * mt * 4 * self.recv_slot  # remote bytes each rank receives
        self.off_ring = 1024
        nx0 = nx or (3 if tok >= 96 else 4)
        for nx_ in (nx0, nx0 + 1, nx0 + 2) if nx is None else (nx,):
            ns_ = ns or min(16, (SMEM_MAX - 2048 - nx_ * self.xslot) // self.wslot)
            if ns_ * self.wslot + nx_ * self.xslot >= self.recv_bytes + self.sy_bytes:
                break
        self.nx, self.ns = nx_, ns_
        if not 2 <= self.ns <= 16 or not 2 <= self.nx <= 16:
            raise ValueError(f"rings ns {self.ns} nx {self.nx}")
        self.off_xring = self.off_ring + self.ns * self.wslot
        self.smem = self.off_xring + self.nx * self.xslot
        self.off_recv = self.off_ring
        self.off_sy = self.off_recv + self.recv_bytes
        if self.off_sy + self.sy_bytes > self.smem:
            raise ValueError("reduce buffers")
        if self.smem > SMEM_MAX - 1024:
            raise ValueError(f"shared memory {self.smem}")
        self.t_sf = mt * tok
        self.nsf = nsf or (NSF if self.t_sf + (mt + 1) * NSF * 4 <= TMEM_COLS else 8)
        self.sfreg = self.nsf * 4
        if self.t_sf + (mt + 1) * self.sfreg > TMEM_COLS or self.nsf < 4:
            raise ValueError("tmem")
        if (self.sl * mt * 16) % 128:
            raise ValueError("Y store split")

    def desc(self):
        return dict(tok=self.tok, mt=self.mt, s=self.s, ch=self.ch, nsf=self.nsf, ns=self.ns, nx=self.nx,
                    wslot=self.wslot, xslot=self.xslot, smem=self.smem, grid=self.grid, recv=self.recv_bytes,
                    threads=THREADS)


class DepWideO2:
    def __init__(self, cfg: WideCfg2, stamp: bool = False):
        self.c = cfg
        self.stamp = stamp
        self.kb2 = _mk_kblock2(cfg.mt, cfg.tok, cfg.sfreg)

    @cute.jit
    def __call__(self, wo: Int64, so: Int64, xq: Int64, xs: Int64, rows: Int32, yout: Int64, stamps: Int64,
                 stream: cuda.CUstream):
        tmw = create_tensor_map_tiled(wo, Uint8, [K_O, HID], [K_O // 16], [128, 128],
                                      swizzle=TensorMapSwizzle.s128b, l2_promotion=TensorMapL2Promotion.l2_256b)
        tmx = create_tensor_map_tiled(xq, Uint8, [K_O, rows], [K_O // 16], [128, self.c.tok],
                                      swizzle=TensorMapSwizzle.s128b, l2_promotion=TensorMapL2Promotion.l2_256b)
        self.kernel(tmw, tmx, so, xs, rows, yout, stamps).launch(
            grid=[self.c.grid, 1, 1], block=[THREADS, 1, 1], cluster=[self.c.s, 1, 1], stream=stream, use_pdl=True,
            min_blocks_per_mp=1)

    @cute.jit
    def mark(self, stp: Int64, k: int, on):
        if cutlass.const_expr(self.stamp):
            if on:
                core.st_global_u64(stp + Int64(8 * k), sysx.globaltimer())

    @cute.jit
    def w_producer(self, base: Int32, tmw: Int64, so: Int64, q: Int32, s: Int32):
        C = self.c
        NS = C.ns
        MT = C.mt
        mb = base
        ring = base + Int32(C.off_ring)
        pol = core.l2_policy("evict_first")
        for i in cutlass.range(C.kbl, unroll=1):
            sl = i % Int32(NS)
            if i >= Int32(NS):
                core.mbarrier_wait_parity(mb + Int32(MB_WEMPTY) + sl * Int32(8), ((i // Int32(NS)) - Int32(1))
                                          & Int32(1))
            kt = s * Int32(C.kbl) + i
            fb = mb + Int32(MB_WFULL) + sl * Int32(8)
            dst = ring + sl * Int32(C.wslot)
            core.mbarrier_arrive_expect_tx(fb, Int32(MT * (16384 + 512)))
            for m in cutlass.range_constexpr(MT):
                p = q * Int32(MT) + Int32(m)
                tma_load_2d(dst + Int32(m * 16384), tmw, kt * Int32(128), p * Int32(128), fb, pol)
                core.bulk_copy_g2s(dst + Int32(MT * 16384 + m * 512), so + Int64(p * Int32(KBT) + kt) * Int64(512),
                                   Int32(512), fb, pol)

    @cute.jit
    def x_producer(self, base: Int32, tmx: Int64, xs: Int64, s: Int32, stp: Int64):
        C = self.c
        NX = C.nx
        TOK = C.tok
        mb = base
        xring = base + Int32(C.off_xring)
        pol = core.l2_policy("evict_normal")
        core.pdl_wait()
        self.mark(stp, 2, True)
        for i in cutlass.range(C.kbl, unroll=1):
            x = i % Int32(NX)
            kt = s * Int32(C.kbl) + i
            xb = mb + Int32(MB_XFULL) + x * Int32(8)
            if i >= Int32(NX):
                core.mbarrier_wait_parity(mb + Int32(MB_XEMPTY) + x * Int32(8), ((i // Int32(NX)) - Int32(1))
                                          & Int32(1))
            core.mbarrier_arrive_expect_tx(xb, Int32(TOK * 128 + 512))
            tma_load_2d(xring + x * Int32(C.xslot), tmx, kt * Int32(128), Int32(0), xb, pol)
            core.bulk_copy_g2s(xring + x * Int32(C.xslot) + Int32(TOK * 128), xs + Int64(kt) * Int64(512),
                               Int32(512), xb, pol)

    @cute.jit
    def mma(self, base: Int32, tm: Int32):
        C = self.c
        TOK = C.tok
        NS = C.ns
        NX = C.nx
        MT = C.mt
        mb = base
        ring = base + Int32(C.off_ring)
        xring = base + Int32(C.off_xring)
        lead = T.elect_leader()
        idesc = Uint32(Q.idesc_mxf8(128, TOK))
        for kb in cutlass.range(C.kbl, unroll=1):
            sl = kb % Int32(NS)
            x = kb % Int32(NX)
            core.mbarrier_wait_parity(mb + Int32(MB_WFULL) + sl * Int32(8), (kb // Int32(NS)) & Int32(1))
            core.mbarrier_wait_parity(mb + Int32(MB_XFULL) + x * Int32(8), (kb // Int32(NX)) & Int32(1))
            T.tc_fence_after()
            f = kb % Int32(C.nsf)
            slot = ring + sl * Int32(C.wslot)
            xsl = xring + x * Int32(C.xslot)
            acc = (kb + Int32(C.kbl - 1)) // Int32(C.kbl)
            self.kb2(lead, tm, T.smem_desc(slot, 16, 1024, 2), T.smem_desc(xsl, 16, 1024, 2),
                     tm + Int32(C.t_sf) + f * Int32(4), tm + Int32(C.t_sf + C.sfreg * MT) + f * Int32(4), acc, idesc,
                     mb + Int32(MB_WEMPTY) + sl * Int32(8), mb + Int32(MB_XEMPTY) + x * Int32(8),
                     T.smem_desc(slot + Int32(MT * 16384), 0, 128, 0), T.smem_desc(xsl + Int32(TOK * 128), 0, 128, 0))
        P.tc_commit(lead, mb + Int32(MB_ACCF))
        cute.arch.sync_warp()

    @cute.jit
    def send(self, base: Int32, tm: Int32, s: Int32, warp: Int32, lane: Int32):
        """Warp w: its partial of every rank's token slice -> that rank's receive slot `s` (own slice: st.shared)."""
        C = self.c
        S = C.s
        SL = C.sl
        MT = C.mt
        CH = C.ch
        ld = _TMEM_LD[CH // 8]
        recv = base + Int32(C.off_recv)
        ta = tm + ((warp * Int32(32)) << Int32(16))
        for m in cutlass.range_constexpr(MT):
            for j in cutlass.range_constexpr(S):
                slot = recv + ((Int32(m * S) + s) * Int32(4) + warp) * Int32(C.recv_slot) + lane * Int32(16)
                for cc in cutlass.range_constexpr(SL // CH):
                    v = ld(ta + Int32(m * C.tok + j * SL + cc * CH))
                    if s == Int32(j):
                        for c4 in cutlass.range_constexpr(CH // 4):
                            st_shared_v4_b32(slot + Int32((cc * (CH // 4) + c4) * 512), core.f32_bits(v[4 * c4]),
                                             core.f32_bits(v[4 * c4 + 1]), core.f32_bits(v[4 * c4 + 2]),
                                             core.f32_bits(v[4 * c4 + 3]))
                    else:
                        rb = core.mapa_shared_cluster(base + Int32(MB_RFULL), Int32(j))
                        for c4 in cutlass.range_constexpr(CH // 4):
                            dst = core.mapa_shared_cluster(slot + Int32((cc * (CH // 4) + c4) * 512), Int32(j))
                            core.st_async_v4_b32(dst, core.f32_bits(v[4 * c4]), core.f32_bits(v[4 * c4 + 1]),
                                                 core.f32_bits(v[4 * c4 + 2]), core.f32_bits(v[4 * c4 + 3]), rb)

    @cute.jit
    def reduce(self, base: Int32, q: Int32, s: Int32, rows: Int32, yout: Int64, tid: Int32, warp: Int32,
               lane: Int32):
        """Rank s: slots 0 .. S - 1 summed in order (fp32 RN), bf16 RN, staged [SL][MT 128], stored as 16-B rows."""
        C = self.c
        S = C.s
        SL = C.sl
        MT = C.mt
        recv = base + Int32(C.off_recv)
        sy = base + Int32(C.off_sy)
        if cutlass.const_expr(S > 1):
            core.mbarrier_wait_parity(base + Int32(MB_RFULL), Int32(0), ".acquire.cluster")
        for m in cutlass.range_constexpr(MT):
            for c4 in cutlass.range_constexpr(SL // 4):
                a = P.ld_shared_v4_f32(recv + (Int32(m * S * 4) + warp) * Int32(C.recv_slot) + lane * Int32(16)
                                       + Int32(c4 * 512))
                acc = [a[0], a[1], a[2], a[3]]
                for j in cutlass.range_constexpr(1, S):
                    b = P.ld_shared_v4_f32(recv + (Int32((m * S + j) * 4) + warp) * Int32(C.recv_slot)
                                           + lane * Int32(16) + Int32(c4 * 512))
                    acc = [core.add_rn(acc[e], b[e]) for e in range(4)]
                for e in cutlass.range_constexpr(4):
                    P.st_shared_bf16(sy + (Int32((4 * c4 + e) * MT * 128 + m * 128) + warp * Int32(32) + lane)
                                     * Int32(2), acc[e])
        barrier_named_na(BAR_EPI, 128)
        NV = MT * 16  # 16-B vectors per Y row segment
        for k in cutlass.range_constexpr((SL * NV) // 128):
            idx = tid + Int32(128 * k)
            tl = idx // Int32(NV)
            vv = idx % Int32(NV)
            t = s * Int32(SL) + tl
            if t < rows:
                w4 = P.ld_shared_v4_u32(sy + (tl * Int32(MT * 128) + vv * Int32(8)) * Int32(2))
                P.st_plain_v4(yout + Int64((t * Int32(HID) + q * Int32(MT * 128) + vv * Int32(8)) * Int32(2)),
                              w4[0], w4[1], w4[2], w4[3])

    @cute.kernel
    def kernel(self, tmw: cutlass.GridConstant[TensorMap], tmx: cutlass.GridConstant[TensorMap], so: Int64,
               xs: Int64, rows: Int32, yout: Int64, stamps: Int64):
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
        s = blk % Int32(C.s)
        q = blk // Int32(C.s)
        if tid == Int32(0):
            for i in cutlass.range_constexpr(C.ns):
                core.mbarrier_init(mb + Int32(MB_WFULL + 8 * i), 1)
                core.mbarrier_init(mb + Int32(MB_WEMPTY + 8 * i), 1)
            for i in cutlass.range_constexpr(C.nx):
                core.mbarrier_init(mb + Int32(MB_XFULL + 8 * i), 1)
                core.mbarrier_init(mb + Int32(MB_XEMPTY + 8 * i), 1)
            core.mbarrier_init(mb + Int32(MB_ACCF), 1)
            core.mbarrier_init(mb + Int32(MB_RFULL), 1)
            if cutlass.const_expr(C.s > 1):
                core.mbarrier_arrive_expect_tx(mb + Int32(MB_RFULL), Int32(C.rx_bytes))
            core.fence_mbarrier_init_release_cluster()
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
        if warp == Int32(5):
            if lane == Int32(0):
                self.w_producer(base, tmw.get_ptr().toint(), so, q, s)
        elif warp == Int32(6):
            if lane == Int32(0):
                self.x_producer(base, tmx.get_ptr().toint(), xs, s, stp)
        elif warp == Int32(4):
            self.mma(base, tm)
        # every thread: the accumulators are complete, then every CTA of the cluster is past its mainloop (the rings
        # may be reused as receive buffers)
        core.mbarrier_wait_parity(mb + Int32(MB_ACCF), Int32(0))
        T.tc_fence_after()
        self.mark(stp, 5, tid == Int32(0))
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp < Int32(4):
            self.send(base, tm, s, warp, lane)
            T.tc_fence_before()
            self.reduce(base, q, s, rows, yout, tid, warp, lane)
            self.mark(stp, 6, tid == Int32(0))
        barrier_cta_all()
        self.mark(stp, 7, tid == Int32(0))
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == Int32(4):
            T.tc_fence_after()
            T.tmem_free(tm, TMEM_COLS)


# ---------------------------------------------------------------- host side


class WideRunner2:
    """DBW-O2 of one device (same tensors as dep_back_wide.WideRunner): compiled kernels per (tok, stamp)."""

    def __init__(self, device, mt: int = 2, s: int = 4, ns: int | None = None, nx: int | None = None,
                 nsf: int | None = None):
        import torch

        self.device = device
        self.mt, self.s, self.ns, self.nx, self.nsf = mt, s, ns, nx, nsf
        self._k = {}
        self.stamps = torch.zeros((NMT // mt) * s * NSTAMP, dtype=torch.int64, device=device)

    def tok_for(self, rows: int) -> int:
        return tok_for(rows, self.s)

    def cfg(self, tok: int) -> WideCfg2:
        return WideCfg2(tok, self.mt, self.s, self.ns, self.nx, self.nsf)

    def kernel(self, tok: int, stamp: bool = False):
        key = (tok, stamp)
        k = self._k.get(key)
        if k is None:
            z = Int64(0)
            k = cute.compile(DepWideO2(self.cfg(tok), stamp), z, z, z, z, Int32(tok), z, z, cuda.CUstream(0))
            self._k[key] = k
        return k

    def run(self, tok, wo, so, xq, xs, rows, yout, stamp=False, stream=None):
        import torch

        k = self.kernel(tok, stamp)
        s = stream if stream is not None else torch.cuda.current_stream(self.device).cuda_stream
        k(Int64(wo.data_ptr()), Int64(so.data_ptr()), Int64(xq.data_ptr()), Int64(xs.data_ptr()), Int32(rows),
          Int64(yout.data_ptr()), Int64(self.stamps.data_ptr()), cuda.CUstream(s))
