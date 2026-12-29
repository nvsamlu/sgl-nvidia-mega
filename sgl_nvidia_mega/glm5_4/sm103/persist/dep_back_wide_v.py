# SPDX-License-Identifier: Apache-2.0
"""depmk-2 DepBack-wide V (DBW-V): GLM-5.4's attention-TP1 (DEP, 64 local heads) W_UV + MXFP8 quantization at 17-128
rows as one tcgen05 launch, writing the stock MXFP8 operand of o_proj (what nvjet bf16 bmm -> mxfp8_quantize_swizzled
writes): xq [rows, 16384] e4m3 and xs, its 128x4-swizzled ue8m0 scales (rows padded to 128).

v2 (token-M): CTA 2 h + half (128 CTAs): head h, V features 128 half .. 128 half + 127. A = the head's attention rows
(M 128 = tokens; rows >= `rows` read as zero by TMA), B = w_vc rows of the half (N 128, the served [64, 256, 512] K-major
storage), K 512 in 8 chunks of 64 bf16. Warp 5 (producer): the 8 weight chunks (SW128 box 128 x 128 B) before the PDL
wait (NSTG of them), the operand chunks after it. Warp 4: 4 tcgen05 kind::f16 MMAs M128 x N128 x K16 per chunk, K in
order (one fp32 accumulation over K 0..511 = nvjet's), commits free the stages. Warps 0-3 (epilogue): TMEM lane =
token, so thread t holds token t's four 32-feature MXFP8 blocks: bf16 RN (= nvjet's output), amax in registers, stock
ue8m0 + e4m3 satfinite (sglang mxfp8.cuh, as tc_ptx), two 16-B stores per block (t < rows) + one 32-bit word of the
CTA's 512-B scale atom (all 128 token rows: padding rows get scale 0).
Numerics: bitwise to stock (same bf16 products, fp32 accumulation in K order, bf16 RN, stock quantization).
Barriers: non-aligned barrier.sync only. PDL: triggers its dependent at entry (the o_proj kernel's weight ring fills
on the SMs this grid leaves free and as its CTAs exit).
Option pf (mode 14): CTAs < pf (those an early-triggering attention leaves room for) prefetch o_proj's leading K-blocks
into L2 before anything else.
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

HEADS = 64
KVL = 512
VD = 256
NCOL = HEADS * VD  # 16384
NCH = KVL // 64  # 8 K-chunks of 64 bf16 (128 B)
NV = HEADS * 2  # 128 CTAs
AB = 128 * 128  # one weight chunk image (128 rows x 128 B, SW128)
THREADS = 192  # warps 0-3 epilogue, 4 MMA, 5 producer
SMEM_MAX = 232448
TOK_MAX = 128
TMEM_COLS = 128
NSTAMP = 8
MB_FULL, MB_EMPTY, MB_ACCF, MB_TMEM = 0, 64, 128, 136
BAR_EPI = 2


@ptx_op(Uint32)
def redux_max_u32(v):
    return "redux.sync.max.u32 $0, $1, 0xffffffff;", "=r,r", (Uint32(v),)


tmem_rows4 = Q._mk_tmem_rows(4)  # 32 consecutive columns of the thread's TMEM lane


@ptx_op()
def st_global_v4(addr, a, b, c, d):
    return ("st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r",
            (Int64(addr), Uint32(a), Uint32(b), Uint32(c), Uint32(d)))


@ptx_op()
def st_global_u32(addr, v):
    return "st.global.b32 [$0], $1;", "l,r", (Int64(addr), Uint32(v))


PF_SEG = 6144 * 2  # o_proj prefetch segments: (row, K half)


class VCfg:
    def __init__(self, tok: int, nstg: int | None = None, pf: int = 0, pf_kb: int = 32):
        """pf > 0: CTAs 0 .. pf - 1 (the ones an early-triggering attention leaves room for) prefetch into L2, before
        their PDL wait, the first pf_kb K-blocks of both K halves of every o_proj row (what each DBW-O CTA reads
        first): pf_kb x 128 B x 12288 segments (pf_kb 32 = 50 MB)."""
        if tok % 16 or not 16 <= tok <= TOK_MAX:
            raise ValueError("tok: a multiple of 16 in 16..128")
        if not 0 <= pf <= NV or not 1 <= pf_kb <= 64:
            raise ValueError("pf")
        self.pf, self.pf_kb = pf, pf_kb
        self.tok = tok
        self.bb = 128 * 128  # operand chunk image (M 128 token rows; past `rows` zero-filled)
        self.stage = AB + self.bb
        self.off_ring = 1024
        avail = SMEM_MAX - 1024 - self.off_ring
        self.nstg = nstg or min(NCH, avail // self.stage)
        if not 2 <= self.nstg <= NCH:
            raise ValueError(f"stages {self.nstg}")
        self.smem = self.off_ring + self.nstg * self.stage
        if self.smem > SMEM_MAX - 1024:
            raise ValueError(f"shared memory {self.smem}")

    def desc(self):
        return dict(tok=self.tok, nstg=self.nstg, stage=self.stage, smem=self.smem, grid=NV, threads=THREADS,
                    pf=self.pf, pf_kb=self.pf_kb)


class DepWideV:
    def __init__(self, cfg: VCfg, stamp: bool = False):
        self.c = cfg
        self.stamp = stamp

    @cute.jit
    def __call__(self, wv: Int64, x: Int64, rows: Int32, s16: Int32, xq: Int64, xs: Int64, wo: Int64, stamps: Int64,
                 stream: cuda.CUstream):
        # (bf16 tensors as bytes) w_vc storage [64 x 256 rows, 1024 B]: one box = one K-chunk of 128 rows (SW128)
        tmw = create_tensor_map_tiled(wv, Uint8, [KVL * 2, HEADS * VD], [KVL * 2 // 16], [128, 128],
                                      swizzle=TensorMapSwizzle.s128b, l2_promotion=TensorMapL2Promotion.l2_256b)
        # x [rows, 64 x 1024 B], row stride s16 x 16 B: one box = 128 rows x one K-chunk (128 B) of one head
        tmx = create_tensor_map_tiled(x, Uint8, [HEADS * KVL * 2, rows], [s16], [128, 128],
                                      swizzle=TensorMapSwizzle.s128b, l2_promotion=TensorMapL2Promotion.l2_256b)
        self.kernel(tmw, tmx, xq, rows, xs, wo, stamps).launch(
            grid=[NV, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1)

    @cute.jit
    def mark(self, stp: Int64, k: int, on):
        if cutlass.const_expr(self.stamp):
            if on:
                core.st_global_u64(stp + Int64(8 * k), sysx.globaltimer())

    @cute.jit
    def producer(self, base: Int32, tmw: Int64, tmx: Int64, h: Int32, half: Int32, stp: Int64):
        C = self.c
        NS = C.nstg
        TOK = C.tok
        mb = base
        ring = base + Int32(C.off_ring)
        pw = core.l2_policy("evict_first")
        px = core.l2_policy("evict_normal")
        wrow = h * Int32(VD) + half * Int32(128)
        for c in cutlass.range_constexpr(NS):
            core.mbarrier_arrive_expect_tx(mb + Int32(MB_FULL + 8 * c), Int32(C.stage))
            tma_load_2d(ring + Int32(c * C.stage), tmw, Int32(c * 128), wrow, mb + Int32(MB_FULL + 8 * c), pw)
        core.pdl_wait()
        self.mark(stp, 2, True)
        for c in cutlass.range_constexpr(NCH):
            s = c % NS
            fb = mb + Int32(MB_FULL + 8 * s)
            if cutlass.const_expr(c >= NS):
                core.mbarrier_wait_parity(mb + Int32(MB_EMPTY + 8 * s), Int32(((c // NS) - 1) & 1))
                core.mbarrier_arrive_expect_tx(fb, Int32(C.stage))
                tma_load_2d(ring + Int32(s * C.stage), tmw, Int32(c * 128), wrow, fb, pw)
            tma_load_2d(ring + Int32(s * C.stage + AB), tmx, h * Int32(KVL * 2) + Int32(c * 128), Int32(0), fb, px)

    @cute.jit
    def mma(self, base: Int32, tm: Int32):
        C = self.c
        NS = C.nstg
        TOK = C.tok
        mb = base
        ring = base + Int32(C.off_ring)
        lead = T.elect_leader()
        idesc = Uint32(Q.idesc_bf16(128, 128))
        for c in cutlass.range_constexpr(NCH):
            s = c % NS
            core.mbarrier_wait_parity(mb + Int32(MB_FULL + 8 * s), Int32((c // NS) & 1))
            T.tc_fence_after()
            st = ring + Int32(s * C.stage)
            Q.kblock_burst(lead, tm, T.smem_desc(st + Int32(AB), 16, 1024, 2), T.smem_desc(st, 16, 1024, 2),
                           Int32(0), Int32(0), Int32(1 if c > 0 else 0), idesc,
                           mb + Int32(MB_EMPTY + 8 * s), mb + Int32(MB_EMPTY + 8 * s), Int64(0), Int64(0),
                           mx=False, rp=1, commit_b=False)
        P.tc_commit(lead, mb + Int32(MB_ACCF))
        cute.arch.sync_warp()

    @cute.jit
    def prefetch(self, wo: Int64, blk: Int32, tid: Int32):
        """Warps 0-3 of CTAs < pf: L2 prefetch of the leading pf_kb K-blocks of o_proj's (row, K half) segments
        blk, blk + pf, ...; a hint, no output depends on it."""
        C = self.c
        PF = C.pf
        per = (PF_SEG + PF * 128 - 1) // (PF * 128)
        for i in cutlass.range(per, unroll=1):
            sidx = blk + Int32(PF) * (tid + Int32(128) * i)
            if sidx < Int32(PF_SEG):
                row = sidx // Int32(2)
                hf = sidx % Int32(2)
                core.bulk_prefetch_l2(wo + Int64(row) * Int64(16384) + Int64(hf) * Int64(8192), Int32(C.pf_kb * 128))

    @cute.jit
    def epilogue(self, base: Int32, tm: Int32, xq: Int64, rows: Int32, xs: Int64, h: Int32, half: Int32, stp: Int64,
                 tid: Int32, warp: Int32, lane: Int32):
        """Thread t = token t (TMEM lane t): its four MXFP8 blocks of 32 features."""
        mb = base
        core.mbarrier_wait_parity(mb + Int32(MB_ACCF), Int32(0))
        T.tc_fence_after()
        self.mark(stp, 5, tid == Int32(0))
        t = tid
        ta = tm + ((warp * Int32(32)) << Int32(16))
        row = xq + Int64(t) * Int64(NCOL) + Int64(h * Int32(VD) + half * Int32(128))
        sfw = Uint32(0)
        for j in cutlass.range_constexpr(4):
            v = tmem_rows4(ta + Int32(32 * j))
            vb = [P.bf16_round(v[i]) for i in range(32)]
            am = core.abs_f32(vb[0])
            for i in cutlass.range_constexpr(1, 32):
                am = core.max_f32(am, core.abs_f32(vb[i]))
            sf, inv = P.ue8m0_stock(am)
            sfw = sfw | (sf << Uint32(8 * j))
            w = []
            for k in cutlass.range_constexpr(8):
                b0 = P.e4m3_byte(vb[4 * k], inv)
                b1 = P.e4m3_byte(vb[4 * k + 1], inv)
                b2 = P.e4m3_byte(vb[4 * k + 2], inv)
                b3 = P.e4m3_byte(vb[4 * k + 3], inv)
                w.append(b0 | (b1 << Uint32(8)) | (b2 << Uint32(16)) | (b3 << Uint32(24)))
            if t < rows:
                st_global_v4(row + Int64(32 * j), w[0], w[1], w[2], w[3])
                st_global_v4(row + Int64(32 * j + 16), w[4], w[5], w[6], w[7])
        st_global_u32(xs + Int64(h * Int32(2) + half) * Int64(512) + Int64((t % Int32(32)) * Int32(16)
                                                                          + (t // Int32(32)) * Int32(4)), sfw)
        T.tc_fence_before()
        self.mark(stp, 6, tid == Int32(0))

    @cute.kernel
    def kernel(self, tmw: cutlass.GridConstant[TensorMap], tmx: cutlass.GridConstant[TensorMap],
               xq: Int64, rows: Int32, xs: Int64, wo: Int64, stamps: Int64):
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
        h = blk // Int32(2)
        half = blk % Int32(2)
        if tid == Int32(0):
            for s in cutlass.range_constexpr(C.nstg):
                core.mbarrier_init(mb + Int32(MB_FULL + 8 * s), 1)
                core.mbarrier_init(mb + Int32(MB_EMPTY + 8 * s), 1)
            core.mbarrier_init(mb + Int32(MB_ACCF), 1)
            core.fence_mbarrier_init_release_cluster()
        if warp == Int32(4):
            T.tmem_alloc(mb + Int32(MB_TMEM), TMEM_COLS)
        T.tc_fence_before()
        barrier_cta_all()
        T.tc_fence_after()
        tm = Int32(core.ld_shared_u32(mb + Int32(MB_TMEM)))
        core.pdl_launch_dependents()
        self.mark(stp, 1, tid == Int32(0))
        if warp == Int32(5):
            if lane == Int32(0):
                self.producer(base, tmw.get_ptr().toint(), tmx.get_ptr().toint(), h, half, stp)
        elif warp == Int32(4):
            self.mma(base, tm)
        else:
            if cutlass.const_expr(C.pf > 0):
                if blk < Int32(C.pf):
                    self.prefetch(wo, blk, tid)
            self.epilogue(base, tm, xq, rows, xs, h, half, stp, tid, warp, lane)
        barrier_cta_all()
        self.mark(stp, 7, tid == Int32(0))
        if warp == Int32(4):
            T.tc_fence_after()
            T.tmem_free(tm, TMEM_COLS)


# ---------------------------------------------------------------- host side


class VRunner:
    """DBW-V of one device: compiled kernels per (tok, stamp). wv = w_vc.transpose(1, 2) ([64, 256, 512] bf16,
    contiguous: the served storage); x the attention output [rows, 64, 512] bf16 (unit inner stride, head stride 512,
    row stride a multiple of 8 elements, 16-B aligned)."""

    def __init__(self, device, nstg: int | None = None, pf_kb: int = 32):
        import torch

        self.device = device
        self.nstg = nstg
        self.pf_kb = pf_kb
        self._k = {}
        self.stamps = torch.zeros(NV * NSTAMP, dtype=torch.int64, device=device)

    def cfg(self, tok: int, pf: int = 0, pf_kb: int | None = None) -> VCfg:
        return VCfg(tok, self.nstg, pf, pf_kb or self.pf_kb)

    def key(self, tok: int, stamp: bool = False, pf: int = 0, pf_kb: int | None = None):
        """The compiled-kernel key (pf_kb: prefetch depth in K-blocks; None = the runner's)."""
        return (tok, stamp) if pf == 0 else (tok, stamp, pf, pf_kb or self.pf_kb)

    def kernel(self, tok: int, stamp: bool = False, pf: int = 0, pf_kb: int | None = None):
        key = self.key(tok, stamp, pf, pf_kb)
        k = self._k.get(key)
        if k is None:
            z = Int64(0)
            k = cute.compile(DepWideV(self.cfg(tok, pf, pf_kb), stamp), z, z, Int32(tok), Int32(HEADS * KVL * 2 // 16),
                             z, z, z, z, cuda.CUstream(0))
            self._k[key] = k
        return k

    @staticmethod
    def ok(wv, x) -> bool:
        import torch

        return (wv.dtype == torch.bfloat16 and tuple(wv.shape) == (HEADS, VD, KVL) and wv.is_contiguous()
                and x.dtype == torch.bfloat16 and x.dim() == 3 and tuple(x.shape[1:]) == (HEADS, KVL)
                and x.stride(2) == 1 and x.stride(1) == KVL and x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0
                and 1 <= x.shape[0] <= TOK_MAX)

    def run(self, tok, wv, x, xq, xs, stamp=False, stream=None, pf=0, wo=None, pf_kb=None):
        """xq: [rows, 16384] e4m3 (row stride 16384 B); xs: >= 128 x 512 B (the 128x4-swizzled scales, rows padded
        to 128). pf > 0 (with wo = o_proj.weight): CTAs < pf prefetch o_proj's leading pf_kb K-blocks (None: the
        runner's) per K half into L2."""
        import torch

        rows = int(x.shape[0])
        k = self.kernel(tok, stamp, pf, pf_kb)
        s = stream if stream is not None else torch.cuda.current_stream(self.device).cuda_stream
        k(Int64(wv.data_ptr()), Int64(x.data_ptr()), Int32(rows), Int32(x.stride(0) * 2 // 16), Int64(xq.data_ptr()),
          Int64(xs.data_ptr()), Int64(wo.data_ptr() if wo is not None else 0), Int64(self.stamps.data_ptr()),
          cuda.CUstream(s))
