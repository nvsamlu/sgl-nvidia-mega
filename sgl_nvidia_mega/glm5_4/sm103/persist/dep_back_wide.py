# SPDX-License-Identifier: Apache-2.0
"""depmk-2 DepBack-wide (DBW): the o_proj of GLM-5.4's attention-TP1 (DEP, 64 local heads, K 16384) decode layer at
17-128 rows as one persistent split-K launch, reading the SERVED weights in place.

Stage W1 (this file): DBW-O, o_proj only, on an MXFP8 operand produced by the kernel before it (W_UV + quantization:
pfk-5's wuv_bmm_mxfp8_tma, bitwise to stock nvjet bmm + mxfp8_quantize_swizzled). It replaces FlashInfer's autotuned
cute-dsl MXFP8 GEMM there. Differences from depmk-1's dep_back O role (rows <= 16):
  * the operand is read by TMA after the PDL wait (2-D box [TOK rows x 128 B], SW128, OOB rows zero) + the stock
    128x4 scale atom of the K-block (bulk 512 B), not Lamport-polled from a V role;
  * TOK (= MMA N) is any multiple of 16 up to 128 (rows <= TOK); TMEM D TOK columns, SFA / SFB above it;
  * separate weight (NS slots, issued from landing, never waits on the predecessor) and operand (NX slots) rings, a
    producer warp each, so the weight ring fills while the previous kernel runs.
CTA 2p + r (cluster 2): m-tile p (128 output features), K half r (64 K-blocks). MMA warp 4: per K-block SFA + SFB
copies + 4 block-scaled MXF8 MMAs M128 x N TOK x K32 (K order = the stock split-K 2 tactic's), slots freed by
tcgen05.commit; epilogue warps 0-3: TMEM -> registers, the peer half's 64 features st.async to the peer, own 64:
sk0 + sk1 (fp32), bf16 RN, 16-B vectors to Y [rows, 6144].
Numerics: same MXFP8 operands and fp32 accumulation; the reduction order is that of a split-K 2 GEMM (FlashInfer's
tactic at <= 72 rows); against another autotuned tactic it is an accumulation reorder (Q2).
Barriers: non-aligned barrier.sync only.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint8, Uint32, Uint64
from cutlass.experimental.cuda import TensorMap, TensorMapL2Promotion, TensorMapSwizzle, create_tensor_map_tiled
from cutlass.memory import SmemAllocator

from sgl_nvidia_mega.glm5_3.sm103.primitives import ptx_tc as T
from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_core as core
from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_sys as sysx

from . import pmk_ptx as Q
from . import tc_ptx as P
from sgl_nvidia_mega.glm5_3.sm103.primitives.ptx_core import ptx_op

from .dep_back import barrier_cta_all, barrier_named_na, tma_load_2d

HID = 6144
K_O = 16384
NMT = HID // 128  # 48 m-tiles
SPLIT = 2
KBL = K_O // 128 // SPLIT  # 64 K-blocks per CTA
NO = NMT * SPLIT  # 96 CTAs
SLOT = 17408  # 16384 SW128 weight image + 512 SFA atom, padded to 1 KB
WB = 16896
THREADS = 224  # warps 0-3 epilogue, 4 MMA, 5 weight producer, 6 operand producer
SMEM_MAX = 232448
TOK_MAX = 128
NSF = 16
T_D, T_SFA, T_SFB = 0, 128, 192
TMEM_COLS = 256
NSTAMP = 8
MB_WFULL, MB_WEMPTY, MB_XFULL, MB_XEMPTY, MB_ACCF, MB_RFULL, MB_TMEM = 0, 128, 256, 384, 512, 520, 528
BAR_EPI = 2


@ptx_op()
def tma_load_2d_mc(dst, tmap, x, y, bar, mask, policy):
    """2-D tile copy global -> the shared memory of every CTA in ``mask`` (same offset), completing on the barrier at
    ``bar``'s offset in each."""
    code = ("{ .reg .b16 m; cvt.u16.u32 m, $5; "
            "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster"
            ".L2::cache_hint [$0], [$1, {$2, $3}], [$4], m, $6; }")
    return code, "r,l,r,r,r,r,l", (dst, tmap, Int32(x), Int32(y), bar, Int32(mask), Uint64(policy))


@ptx_op()
def bulk_g2s_mc(dst, src, size, bar, mask, policy):
    code = ("{ .reg .b16 m; cvt.u16.u32 m, $4; "
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
            "[$0], [$1], $2, [$3], m, $5; }")
    return code, "r,l,r,r,r,l", (dst, src, Int32(size), bar, Int32(mask), Uint64(policy))


@ptx_op()
def commit_mc(lead, bar, mask):
    """tcgen05.commit arriving once on the barrier at ``bar``'s offset in every CTA of ``mask``."""
    code = ("{ .reg .pred e; .reg .b16 m; setp.ne.b32 e, $0, 0; cvt.u16.u32 m, $2; "
            "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [$1], m; }")
    return code, "r,r,r", (Int32(lead), Uint32(bar), Int32(mask))


class WideCfg:
    def __init__(self, tok: int, ns: int | None = None, nx: int | None = None, g: int | None = None):
        if tok % 16 or not 16 <= tok <= TOK_MAX:
            raise ValueError("tok: a multiple of 16 in 16..128")
        self.tok = tok
        # g: m-tiles per cluster sharing each operand K-block by TMA multicast (cluster 2 g = K pair x g m-tiles);
        # K-block i's operand is issued by m-tile (i % nx) % g of the group
        self.g = g or (4 if tok >= 64 else (2 if tok >= 32 else 1))
        if self.g not in (1, 2, 4):
            raise ValueError("g 1|2|4")
        self.xslot = tok * 128 + 1024  # SW128 operand image (TOK rows x 128 B) + SFB atom, padded to 1 KB
        self.o_recv = 64 * tok * 4
        self.nx = nx or 4
        if not 2 <= self.nx <= 16 or self.nx % self.g:
            raise ValueError("operand ring (a multiple of g)")
        rest = self.nx * self.xslot + self.o_recv
        self.ns = ns or min(16, (SMEM_MAX - 2048 - rest) // SLOT)
        if not 2 <= self.ns <= 16:
            raise ValueError(f"weight ring {self.ns}")
        self.off_ring = 1024
        self.off_xring = self.off_ring + self.ns * SLOT
        self.off_recv = self.off_xring + self.nx * self.xslot
        self.off_sy = self.off_xring  # bf16 staging reuses the operand ring after the last MMA
        self.smem = self.off_recv + self.o_recv
        if tok * 64 * 2 > self.nx * self.xslot:
            raise ValueError("staging")
        if self.smem > SMEM_MAX - 1024:
            raise ValueError(f"shared memory {self.smem}")

    def desc(self):
        return dict(tok=self.tok, ns=self.ns, nx=self.nx, g=self.g, xslot=self.xslot, smem=self.smem, grid=NO,
                    threads=THREADS)


class DepWideO:
    def __init__(self, cfg: WideCfg, stamp: bool = False):
        self.c = cfg
        self.stamp = stamp

    @cute.jit
    def __call__(self, wo: Int64, so: Int64, xq: Int64, xs: Int64, rows: Int32, yout: Int64, stamps: Int64,
                 stream: cuda.CUstream):
        # o_proj.weight [6144, 16384] e4m3 as {16384 B, 6144 rows}: one box = one K-block image of one m-tile
        tmw = create_tensor_map_tiled(wo, Uint8, [K_O, HID], [K_O // 16], [128, 128],
                                      swizzle=TensorMapSwizzle.s128b, l2_promotion=TensorMapL2Promotion.l2_256b)
        # the MXFP8 operand [rows, 16384] e4m3: one box = TOK rows x one K-block (rows >= `rows` read as zero)
        tmx = create_tensor_map_tiled(xq, Uint8, [K_O, rows], [K_O // 16], [128, self.c.tok],
                                      swizzle=TensorMapSwizzle.s128b, l2_promotion=TensorMapL2Promotion.l2_256b)
        self.kernel(tmw, tmx, so, xs, rows, yout, stamps).launch(
            grid=[NO, 1, 1], block=[THREADS, 1, 1], cluster=[2 * self.c.g, 1, 1], stream=stream, use_pdl=True,
            min_blocks_per_mp=1)

    @cute.jit
    def mark(self, stp: Int64, k: int, on):
        if cutlass.const_expr(self.stamp):
            if on:
                core.st_global_u64(stp + Int64(8 * k), sysx.globaltimer())

    @cute.jit
    def w_producer(self, base: Int32, tmw: Int64, so: Int64, p: Int32, r: Int32):
        """Warp 5 lane 0: the CTA's 64 weight K-blocks through the ring; never waits on the predecessor."""
        C = self.c
        NS = C.ns
        mb = base
        ring = base + Int32(C.off_ring)
        pol = core.l2_policy("evict_first")
        for i in cutlass.range(KBL, unroll=1):
            s = i % Int32(NS)
            if i >= Int32(NS):
                core.mbarrier_wait_parity(mb + Int32(MB_WEMPTY) + s * Int32(8), ((i // Int32(NS)) - Int32(1))
                                          & Int32(1))
            kt = r * Int32(KBL) + i
            core.mbarrier_arrive_expect_tx(mb + Int32(MB_WFULL) + s * Int32(8), Int32(WB))
            tma_load_2d(ring + s * Int32(SLOT), tmw, kt * Int32(128), p * Int32(128),
                        mb + Int32(MB_WFULL) + s * Int32(8), pol)
            core.bulk_copy_g2s(ring + s * Int32(SLOT) + Int32(16384),
                               so + Int64(p * Int32(K_O // 128) + kt) * Int64(512), Int32(512),
                               mb + Int32(MB_WFULL) + s * Int32(8), pol)

    @cute.jit
    def x_producer(self, base: Int32, tmx: Int64, xs: Int64, r: Int32, g: Int32, stp: Int64):
        """Warp 6 lane 0: after the PDL wait, the operand K-blocks (TOK rows x 128 B by TMA + the 512-B scale atom of
        rows 0-127 = the stock 128x4 layout's tile (0, kt)). g > 1: slot x's K-blocks are issued by m-tile x % g of
        the group, multicast to the g CTAs of this K half; it waits for all g consumers (XEMPTY, count g); the others
        only post their expected bytes once their previous phase of the slot has completed."""
        C = self.c
        NX = C.nx
        TOK = C.tok
        G = C.g
        mb = base
        xring = base + Int32(C.off_xring)
        pol = core.l2_policy("evict_normal")
        mask = Int32(0)
        for gg in cutlass.range_constexpr(G):
            mask = mask | (Int32(1) << (Int32(2 * gg) + r))
        core.pdl_wait()
        self.mark(stp, 2, True)
        for i in cutlass.range(KBL, unroll=1):
            x = i % Int32(NX)
            kt = r * Int32(KBL) + i
            xb = mb + Int32(MB_XFULL) + x * Int32(8)
            if cutlass.const_expr(G == 1):
                if i >= Int32(NX):
                    core.mbarrier_wait_parity(mb + Int32(MB_XEMPTY) + x * Int32(8), ((i // Int32(NX)) - Int32(1))
                                              & Int32(1))
                core.mbarrier_arrive_expect_tx(xb, Int32(TOK * 128 + 512))
                tma_load_2d(xring + x * Int32(C.xslot), tmx, kt * Int32(128), Int32(0), xb, pol)
                core.bulk_copy_g2s(xring + x * Int32(C.xslot) + Int32(TOK * 128), xs + Int64(kt) * Int64(512),
                                   Int32(512), xb, pol)
            else:
                own = (x % Int32(G)) == g
                if i >= Int32(NX):
                    par = ((i // Int32(NX)) - Int32(1)) & Int32(1)
                    if own:
                        core.mbarrier_wait_parity(mb + Int32(MB_XEMPTY) + x * Int32(8), par)
                    else:
                        core.mbarrier_wait_parity(xb, par)
                core.mbarrier_arrive_expect_tx(xb, Int32(TOK * 128 + 512))
                if own:
                    tma_load_2d_mc(xring + x * Int32(C.xslot), tmx, kt * Int32(128), Int32(0), xb, mask, pol)
                    bulk_g2s_mc(xring + x * Int32(C.xslot) + Int32(TOK * 128), xs + Int64(kt) * Int64(512),
                                Int32(512), xb, mask, pol)
        if cutlass.const_expr(G > 1):
            # drain: every consumer's release of this CTA's slots has landed before the CTA may exit
            for xx in cutlass.range_constexpr(NX):
                if (Int32(xx % G)) == g:
                    nr = (KBL - xx + NX - 1) // NX
                    core.mbarrier_wait_parity(mb + Int32(MB_XEMPTY + 8 * xx), Int32((nr - 1) & 1))

    @cute.jit
    def mma(self, base: Int32, tm: Int32, r: Int32):
        C = self.c
        G = C.g
        TOK = C.tok
        NS = C.ns
        NX = C.nx
        mb = base
        ring = base + Int32(C.off_ring)
        xring = base + Int32(C.off_xring)
        lead = T.elect_leader()
        idesc = Uint32(Q.idesc_mxf8(128, TOK))
        for kb in cutlass.range(KBL, unroll=1):
            s = kb % Int32(NS)
            x = kb % Int32(NX)
            core.mbarrier_wait_parity(mb + Int32(MB_WFULL) + s * Int32(8), (kb // Int32(NS)) & Int32(1))
            core.mbarrier_wait_parity(mb + Int32(MB_XFULL) + x * Int32(8), (kb // Int32(NX)) & Int32(1))
            T.tc_fence_after()
            sl = kb % Int32(NSF)
            slot = ring + s * Int32(SLOT)
            xsl = xring + x * Int32(C.xslot)
            acc = (kb + Int32(KBL - 1)) // Int32(KBL)
            Q.kblock_burst(lead, tm + Int32(T_D), T.smem_desc(slot, 16, 1024, 2), T.smem_desc(xsl, 16, 1024, 2),
                           tm + Int32(T_SFA) + sl * Int32(4), tm + Int32(T_SFB) + sl * Int32(4), acc, idesc,
                           mb + Int32(MB_WEMPTY) + s * Int32(8), mb + Int32(MB_XEMPTY) + x * Int32(8),
                           T.smem_desc(slot + Int32(16384), 0, 128, 0), T.smem_desc(xsl + Int32(TOK * 128), 0, 128, 0),
                           mx=True, rp=1, commit_b=(G == 1))
            if cutlass.const_expr(G > 1):
                commit_mc(lead, mb + Int32(MB_XEMPTY) + x * Int32(8),
                          Int32(1) << (Int32(2) * (x % Int32(G)) + r))
        P.tc_commit(lead, mb + Int32(MB_ACCF))
        cute.arch.sync_warp()

    @cute.jit
    def epilogue(self, base: Int32, tm: Int32, rows: Int32, yout: Int64, stp: Int64, p: Int32, r: Int32,
                 rank: Int32, tid: Int32, warp: Int32, lane: Int32):
        """Split-K pair reduce (sk0 + sk1, stock order), bf16, Y. CTA r finalizes features 64 r .. 64 r + 63 of the
        tile (warps 2 r, 2 r + 1); the other two warps send theirs to the peer."""
        C = self.c
        TOK = C.tok
        mb = base
        peer = rank ^ Int32(1)
        row64 = Int32(32) * (warp % Int32(2)) + lane
        recv = base + Int32(C.off_recv)
        sy = base + Int32(C.off_sy)
        core.mbarrier_wait_parity(mb + Int32(MB_ACCF), Int32(0))
        T.tc_fence_after()
        self.mark(stp, 5, tid == Int32(0))
        ta = tm + Int32(T_D) + ((warp * Int32(32)) << Int32(16))
        if (warp // Int32(2)) != r:
            rbar = core.mapa_shared_cluster(mb + Int32(MB_RFULL), peer)
            for c8 in cutlass.range_constexpr(TOK // 8):
                v = Q.tmem_rows1(ta + Int32(c8 * 8))
                for c4 in cutlass.range_constexpr(2):
                    c = c8 * 2 + c4
                    dst = core.mapa_shared_cluster(recv + (Int32(c * 64) + row64) * Int32(16), peer)
                    core.st_async_v4_b32(dst, core.f32_bits(v[4 * c4]), core.f32_bits(v[4 * c4 + 1]),
                                         core.f32_bits(v[4 * c4 + 2]), core.f32_bits(v[4 * c4 + 3]), rbar)
            T.tc_fence_before()
        else:
            core.mbarrier_wait_parity(mb + Int32(MB_RFULL), Int32(0), ".acquire.cluster")
            for c8 in cutlass.range_constexpr(TOK // 8):
                v = Q.tmem_rows1(ta + Int32(c8 * 8))
                for c4 in cutlass.range_constexpr(2):
                    c = c8 * 2 + c4
                    pv = P.ld_shared_v4_f32(recv + (Int32(c * 64) + row64) * Int32(16))
                    for e in cutlass.range_constexpr(4):
                        mine = v[4 * c4 + e]
                        s0 = mine
                        s1 = pv[e]
                        if r != Int32(0):
                            s0 = pv[e]
                            s1 = mine
                        P.st_shared_bf16(sy + (Int32((4 * c + e) * 64) + row64) * Int32(2), core.add_rn(s0, s1))
            T.tc_fence_before()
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
        G = C.g
        rank = blk % Int32(2 * G)
        r = rank % Int32(2)
        g = rank // Int32(2)
        p = (blk // Int32(2 * G)) * Int32(G) + g
        if tid == Int32(0):
            for s in cutlass.range_constexpr(C.ns):
                core.mbarrier_init(mb + Int32(MB_WFULL + 8 * s), 1)
                core.mbarrier_init(mb + Int32(MB_WEMPTY + 8 * s), 1)
            for x in cutlass.range_constexpr(C.nx):
                core.mbarrier_init(mb + Int32(MB_XFULL + 8 * x), 1)
                core.mbarrier_init(mb + Int32(MB_XEMPTY + 8 * x), G)
            core.mbarrier_init(mb + Int32(MB_ACCF), 1)
            core.mbarrier_init(mb + Int32(MB_RFULL), 1)
            core.mbarrier_arrive_expect_tx(mb + Int32(MB_RFULL), Int32(64 * C.tok * 4))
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
                self.w_producer(base, tmw.get_ptr().toint(), so, p, r)
        elif warp == Int32(6):
            if lane == Int32(0):
                self.x_producer(base, tmx.get_ptr().toint(), xs, r, g, stp)
        elif warp == Int32(4):
            self.mma(base, tm, r)
        else:
            self.epilogue(base, tm, rows, yout, stp, p, r, rank, tid, warp, lane)
        barrier_cta_all()
        self.mark(stp, 7, tid == Int32(0))
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == Int32(4):
            T.tc_fence_after()
            T.tmem_free(tm, TMEM_COLS)


# ---------------------------------------------------------------- host side


def tok_for(rows: int) -> int:
    return max(16, (rows + 15) // 16 * 16)


class WideRunner:
    """DBW-O of one device: compiled kernels per (tok, stamp). Weights are the served tensors: o_proj.weight
    [6144, 16384] e4m3, o_proj.weight_scale_inv_swizzled (FlashInfer 128x4 interleave of the [6144, 512] ue8m0
    scales). The operand: xq [rows, 16384] e4m3 (row stride 16384 B), xs the stock 128x4-swizzled scales of it
    (rows padded to 128; tile (0, kt) at byte kt * 512)."""

    def __init__(self, device, ns: int | None = None, nx: int | None = None, g: int | None = None):
        import torch

        self.device = device
        self.ns, self.nx, self.g = ns, nx, g
        self._k = {}
        self.stamps = torch.zeros(NO * NSTAMP, dtype=torch.int64, device=device)

    def cfg(self, tok: int) -> WideCfg:
        return WideCfg(tok, self.ns, self.nx, self.g)

    def kernel(self, tok: int, stamp: bool = False):
        key = (tok, stamp)
        k = self._k.get(key)
        if k is None:
            z = Int64(0)
            k = cute.compile(DepWideO(self.cfg(tok), stamp), z, z, z, z, Int32(tok), z, z, cuda.CUstream(0))
            self._k[key] = k
        return k

    @staticmethod
    def check(wo, so, xq, xs, rows):
        import torch

        assert wo.dtype in (torch.float8_e4m3fn, torch.uint8) and tuple(wo.shape) == (HID, K_O) and wo.is_contiguous()
        assert so.numel() >= HID * (K_O // 32) and so.is_contiguous()
        assert xq.dtype in (torch.float8_e4m3fn, torch.uint8) and xq.shape[-1] == K_O and xq.stride(-1) == 1
        assert xq.stride(0) == K_O and xq.data_ptr() % 16 == 0
        assert xs.numel() >= 128 * (K_O // 32) and xs.data_ptr() % 16 == 0
        assert 1 <= rows <= TOK_MAX

    def run(self, tok, wo, so, xq, xs, rows, yout, stamp=False, stream=None):
        """yout: [rows, 6144] bf16 (row stride 6144)."""
        import torch

        k = self.kernel(tok, stamp)
        s = stream if stream is not None else torch.cuda.current_stream(self.device).cuda_stream
        k(Int64(wo.data_ptr()), Int64(so.data_ptr()), Int64(xq.data_ptr()), Int64(xs.data_ptr()), Int32(rows),
          Int64(yout.data_ptr()), Int64(self.stamps.data_ptr()), cuda.CUstream(s))
