# SPDX-License-Identifier: Apache-2.0
"""tpmk-2 M1: one decode layer's TP attention front -- qkv_a -> q_a RMSNorm + MXFP8 -> q_b -> W_UK absorb + decode
prep (q_pe MRoPE, the FP8 KV row) -- as ONE persistent PDL-early kernel, at attention TP8 (8 heads / rank) and TP16
(4 heads), rows <= 16 (TOK 8 | 16).

It replaces the served chain mxfp8_small_m_gemm (qkv_a, (tok, 8, 4)) -> fused_dual_rmsnorm_mxfp8_g32 -> FlashInfer
cute-dsl warp-split-K MXFP8 q_b (k_tile 512) -> bf16_bmm_small_m_with_decode_prep, with bit-identical outputs:
  qkv_a: tcgen05 block-scaled MXF8 M128 x N TOK x K32 MMAs over the stock (m-tile, K quarter) partition (12 K-blocks
         per CTA in order), split-K sum ((p0 + p1) + p2) + p3, bf16 RN (each CTA of the m-tile's cluster reduces 32 of
         its 128 features: fp add is commutative, so this equals the stock leader's order);
  q norm: stock dual_rmsnorm_mxfp8_g32 q path (64 threads x 2 vectors of 16 per row, even/odd fma.rn.f32.bf16, xor
         butterfly, (0 + w0) + w1, rsqrt.approx, bf16((e * g) * r), g32 amax, stock UE8M0, satfinite e4m3);
  q_b:   FlashInfer dense_mxfp8_gemm_warp_splitk (4 K warps, warp w owns K32 blocks 16 kt + 4 w + p, two FP16
         m16n8k16 per block from zero, acc = fma(block, ws * xs, acc), total (((0 + p0) + p1) + p2) + p3, bf16 RN);
  W_UK:  bf16_bmm_small_m (6 K chunks of 32, stock register K permutation, (0 + a0) + .. + a5, bf16 RN);
  prep:  glm_loop_decode_prep (MRoPE in native bf16 ops, kv_a norm = the stock k path, satfinite e4m3 KV row).

Roles (grid 144 = 36 clusters of 4, 256 threads, 1 CTA / SM, ~187 KB smem):
  QA   (blk < 84): m-tile p = blk / 4, K quarter r = blk % 4 (= cluster rank). 6 of its 12 weight K-blocks (SW128 image
       + SFA atom) are bulk-copied before the PDL wait, the other 6 L2-prefetched and copied into freed slots. After the
       wait warps 0-3 stage x (its K quarter, all rows) and the SFB atoms; warp 4 issues; warps 0-3 read TMEM, push the
       3 peer quarters of their 128 features over DSMEM (st.async), reduce their own 32 and publish bf16 q_a | kv_a |
       k_pe as whole 32-B sectors into the Lamport QA buffer.
  q_b  (one 16-feature tile per CTA, CTAs 84.. first, then 0..): weights (lane-packed A fragments + scales) bulk-copied
       before the wait; polls the q_a rows, normalizes + quantizes them redundantly, warp-split-K HMMA, sum, bf16; nope
       tiles publish q_nope (Lamport QN buffer, one sector per row), rope tiles rotate and write q_pe.
  KV   (2 CTAs without a q_b tile): one warp per row: kv_a norm, e4m3, k_pe rotate, the 576-B row.
  UK   (tile u on CTA u % 144): polls the head's q_nope, 6 chunks x 2 mma.sync bf16, writes q_nope_out.
Lamport buffers: two halves each (0xFFFFFFFF = empty); the phase is bit 0 of the high word of a 64-bit counter, read
after the PDL wait; every CTA re-arms its share of the other half and commits once (block 0 adds 2^32 - (grid - 1),
the others 1). Buffers 0xFF and counter 0 before the first call; every call on them is this kernel, in stream order.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32
from cutlass.cute.nvgpu import cpasync
from cutlass.memory import SmemAllocator

from sgl_nvidia_mega.glm5_3.sm103.primitives import ptx_tc as T
from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_core as core

from . import front_ptx as F
from . import pmk_ptx as Q
from . import tc_ptx as P

H = 6144
NA = 2624  # q_a 2048 | kv_a 512 | k_pe 64
QA, KVA, ROPE, NOPE, QKH, KVL = 2048, 512, 64, 192, 256, 512
NAP = 2688
NMT = 21
NQA = 84
GRID = 144
NXC = GRID - NQA  # 60 CTAs without a QA role
THREADS = 256
KBC = 12  # K-blocks per QA CTA
NSLOT = 6
SLOT = 17408
BLKB = 16896
TOKMAX = 16
QXS = 2064  # q_x row stride (bytes)
QBW_BYTES = 32768 + 1024  # q_b tile: e4m3 A fragments + ue8m0 scales
QBW_BYTES_F16 = 65536 + 1024  # qb_f16w: the A fragments pre-converted to f16 (exact), scales unchanged
QB_F16W = False  # default q_b weight format (pack and kernel must agree)
CANARY_QA = False  # e6: coop + direct q_a poll = chain 11.15 vs 11.51 us (canary) at H8 R12, bitwise both
QA_RES = True  # e9: tok 8 -0.41..-0.44 us chain (12/12 resident), tok 16 with x_tma -0.23 (R12) / ~0 (R16), bitwise
BULK_X = False  # default coop exchange (see FrontCfg.bulk_x)
X_TMA = None  # None = per tok (e8: TMA wins at tok 16 only); True / False force it
# x load (QA): False = 128 threads ld.global + st.shared (no-swizzle B); True = 12 TMA boxes
UKT_BYTES = 6144
NMARK = 15  # 0 entry, 1 wait, 2 QA done, 3 poll, 4 published, 5 UK, 6 end, 7 sumsq, 8 quant, 9 HMMA, 10 sum, 11 x;
# coop quant split: 12 values stored + sent, 13 sf words sent, 14 QXF landed
CANARY_NS = 64  # canary spin back-off
POLL_NS = 32  # full-poll back-off (normally one round)

# mbarriers / small words
MB_WFULL, MB_WEMPTY, MB_XFULL, MB_ACCF, MB_RFULL, MB_QBW, MB_UKW, MB_TMEM = 0, 96, 192, 200, 208, 216, 224, 232
MB_RED = 256  # [TOKMAX][2] f32
MB_LEAFF, MB_QXF = 384, 392  # coop q_b prologue: sibling leaves / sibling e4m3 quarters landed
# shared memory regions
OFF_RING = 1024
OFF_QX = 1024  # aliases the ring after the QA phase
OFF_QSF = OFF_QX + TOKMAX * QXS
OFF_PART = OFF_QSF + TOKMAX * 64
OFF_QOUT = OFF_PART + 4 * 2 * 16 * 8 * 4
OFF_LEAF = OFF_QOUT + 512  # coop: [TOKMAX][64] f32 stock norm-thread leaves (acc0 + acc1)
OFF_XIMG = OFF_RING + NSLOT * SLOT
OFF_SFB = OFF_XIMG + TOKMAX * 1536
OFF_RECV = OFF_SFB + KBC * 512
OFF_STG = OFF_RECV + 3 * TOKMAX * 32 * 4
OFF_UKW = OFF_STG + TOKMAX * 64
OFF_ROPE = OFF_UKW + 2 * UKT_BYTES
OFF_QBW = OFF_ROPE + 2048  # last: its size depends on the q_b weight format
SMEM = OFF_QBW + QBW_BYTES
OFF_QBW_RES = 45056  # qa_res: q_b / W_UK weights alias the ring after the QA phase (past OFF_LEAF's end)
RSLOT = 16384  # qa_res: weight image only; the 512-B SFA atoms sit in their own array
T_D, T_SFA, T_SFB = 0, 16, 64
TMEM_COLS = 128

assert OFF_LEAF + TOKMAX * 64 * 4 <= OFF_XIMG
assert OFF_LEAF + TOKMAX * 64 * 4 <= OFF_QBW_RES
QQ_ROW = 528  # bulk_x: q_x row stride inside a quarter (512 + 16: conflict-free HMMA B loads)
assert OFF_QX + 4 * TOKMAX * QQ_ROW + 4 * TOKMAX * 16 + 4096 + 512 + 4 * TOKMAX * 64 <= OFF_QBW_RES


class FrontCfg:
    def __init__(self, heads: int = 8, tok: int = 16, coop: bool = True, canary_qa: bool = CANARY_QA,
                 canary_uk: bool = True, qb_f16w: bool = QB_F16W, x_tma=X_TMA,
                 qa_res: bool = QA_RES, bulk_x: bool = BULK_X, poll_ns: int = POLL_NS):
        if heads not in (4, 8) or tok not in (8, 16):
            raise ValueError("heads 4|8, tok 8|16")
        self.heads, self.tok, self.coop = heads, tok, coop
        # canary_*: a few lanes spin on one vector per producer before the full Lamport poll (two L2 round trips
        # after the data lands, few polls while waiting); off: every thread polls its own vectors directly (one
        # round trip, more L2 polling while waiting). canary_qa=False needs coop (solo's full poll floods L2).
        self.canary_qa = canary_qa or not coop
        self.canary_uk = canary_uk
        # qb_f16w: q_b A fragments stored as f16 (packed so; exact for e4m3), no cvt in the HMMA loop (the e4m3 ->
        # f16 unpack of the weights is 2/3 of the loop's cvt work; the HMMA phase looked cvt-throughput bound)
        self.qb_f16w = qb_f16w
        # x_tma: the QA CTA's x slice [rows, 1536] arrives as 12 TMA boxes (128 B x tok rows, 128-B swizzle = the
        # canonical SW128 K-major B, rows >= rows zero-filled) + 12 bulk copies of its SFB atoms, one mbarrier;
        # warps 0-3 no longer stage x through registers (e5: 1.3-1.9 us from the PDL wait to x in smem)
        self.x_tma = (tok == 16) if x_tma is None else bool(x_tma)
        # bulk_x (coop only): the q_b cluster's exchanges (norm leaves, e4m3 quarters + scales) as 3 DSMEM bulk copies
        # of this CTA's contiguous quarter (quarter-major layouts) instead of per-thread st.async (e9: the quarter
        # exchange is ~1.2 of the 1.5 us quant phase at tok 16; issue-bound)
        self.bulk_x = bool(bulk_x) and coop
        self.poll_ns = poll_ns
        self.qq = tok * QQ_ROW
        if self.bulk_x:
            self.off_qx = OFF_QX
            self.off_qsf = OFF_QX + 4 * self.qq
            self.off_part = self.off_qsf + 4 * tok * 16
            self.off_qout = self.off_part + 4 * 2 * 16 * 8 * 4
            self.off_leaf = self.off_qout + 512
        else:
            self.off_qx, self.off_qsf, self.off_part, self.off_qout, self.off_leaf = (OFF_QX, OFF_QSF, OFF_PART,
                                                                                    OFF_QOUT, OFF_LEAF)
        self.qbw_wbytes = 65536 if qb_f16w else 32768
        self.qbw_bytes = self.qbw_wbytes + 1024
        # qa_res: the QA ring holds 11 (tok 16) | 12 (tok 8) of the 12 K-blocks from before the PDL wait (weight images
        # in 16-KB slots, SFA atoms in their own array), so at most one block streams after it; the q_b / W_UK weights
        # alias the ring: QA CTAs copy them once their MMAs are done (L2-prefetched before the wait), the others before
        # the wait as before. Off: 6 slots of image + atom, 6 blocks stream after the first MMAs free their slots.
        self.res = qa_res
        al = lambda v: (v + 1023) // 1024 * 1024
        if qa_res:
            self.nslot = 12 if tok == 8 else 11
            self.slot = RSLOT
            self.off_sfa = OFF_RING + self.nslot * RSLOT
            self.off_ximg = al(self.off_sfa + self.nslot * 512)
            self.off_sfb = self.off_ximg + tok * 1536
            self.off_recv = self.off_sfb + KBC * 512
            self.off_stg = self.off_recv + 3 * tok * 32 * 4
            self.off_rope = self.off_stg + tok * 64
            self.smem = self.off_rope + 2048
            self.off_qbw = OFF_QBW_RES
            self.off_ukw = self.off_qbw + self.qbw_bytes
            assert self.off_ukw + 2 * UKT_BYTES <= OFF_RING + self.nslot * RSLOT
        else:
            self.nslot = NSLOT
            self.slot = SLOT
            self.off_sfa = -1  # in the slot, after the image
            self.off_ximg, self.off_sfb, self.off_recv, self.off_stg = OFF_XIMG, OFF_SFB, OFF_RECV, OFF_STG
            self.off_ukw, self.off_rope, self.off_qbw = OFF_UKW, OFF_ROPE, OFF_QBW
            self.smem = OFF_QBW + self.qbw_bytes
        # coop: the 4 CTAs of a q_b cluster split the q_a norm + MXFP8 quantization by stock norm-thread lanes
        # (CTA c: lanes 8c..8c+7 of both warps = K32 blocks 16kt + 4c + p, the FlashInfer warp-c blocks), exchange
        # the 64 per-row leaves and the e4m3 quarters over DSMEM; bit-identical (stock butterfly order kept)
        self.leaf_tx = 3 * 16 * tok * 4
        self.qx_tx = 3 * (tok * 16 * 2 * 16 + tok * 4 * 4)
        if self.bulk_x:
            self.qx_tx = 3 * (self.qq + tok * 16)
        self.nqt = heads * 16
        self.nuk = heads * 32
        self.ukmax = (self.nuk + GRID - 1) // GRID
        if self.nqt < NXC or self.nqt > GRID - 2 or self.ukmax > 2:
            raise ValueError("tile map")
        self.kv0 = self.nqt - NXC  # first CTA without a q_b tile (a QA CTA)
        self.qab_half = TOKMAX * NA * 2
        self.qnb_half = TOKMAX * heads * NOPE * 2
        assert self.smem <= 232448

    def desc(self):
        return dict(heads=self.heads, tok=self.tok, grid=GRID, nqt=self.nqt, nuk=self.nuk, kv0=self.kv0,
                    smem=self.smem, nslot=self.nslot, x_tma=self.x_tma, bulk_x=self.bulk_x, poll_ns=self.poll_ns)


class FrontTc:
    def __init__(self, cfg: FrontCfg, marks: bool = False):
        self.c = cfg
        self.marks = marks

    @cute.jit
    def __call__(self, wq: Int64, wqb: Int64, wuk: Int64, x: Int64, xs: Int64, rows: Int32, gq: Int64, gk: Int64,
                 qab: Int64, qnb: Int64, ctr: Int64, zbuf: Int64, kv: Int64, kv_stride: Int64, loc: Int64,
                 skip_loc: Int64, pos: Int64, pstride: Int64, cos_sin: Int64, axis_bits: Int64, qno: Int64,
                 qn_s0: Int64, qn_s1: Int64, qpe: Int64, qp_s0: Int64, qp_s1: Int64, marks: Int64, eps_q: Float32,
                 eps_k: Float32, stream: cuda.CUstream):
        TOK = self.c.tok
        xp = cute.make_ptr(Uint8, x, cute.AddressSpace.gmem, assumed_align=16)
        xt = cute.make_tensor(xp, cute.make_layout((H, rows), stride=(1, H)))
        xl = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, TOK), stride=(1, 128)))
        x_atom, _ = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), xt, xl, (128, TOK))
        self.kernel(wq, wqb, wuk, x, xs, rows, gq, gk, qab, qnb, ctr, zbuf, kv, kv_stride, loc, skip_loc, pos,
                    pstride, cos_sin, axis_bits, qno, qn_s0, qn_s1, qpe, qp_s0, qp_s1, marks, eps_q,
                    eps_k, x_atom).launch(grid=[GRID, 1, 1], block=[THREADS, 1, 1], cluster=[4, 1, 1], stream=stream,
                                  use_pdl=True, min_blocks_per_mp=1)

    @cute.jit
    def mark(self, marks: Int64, blk: Int32, tid: Int32, k: int):
        if cutlass.const_expr(self.marks):
            if tid == Int32(0):
                F.st_global_u64(marks + Int64((blk * Int32(NMARK) + Int32(k)) * Int32(8)), F.globaltimer())

    # ------------------------------------------------------------------ QA

    @cute.jit
    def qa_wcopy(self, base: Int32, wsrc: Int64, kb: int, s: int, pol):
        """K-block kb of this CTA's packed QA weights -> ring slot s (image, then its SFA atom), on WFULL[s]."""
        C = self.c
        mb = base
        core.mbarrier_arrive_expect_tx(mb + Int32(MB_WFULL + 8 * s), Int32(BLKB))
        if cutlass.const_expr(C.res):
            core.bulk_copy_g2s(base + Int32(OFF_RING + s * C.slot), wsrc + Int64(kb * BLKB), Int32(16384),
                               mb + Int32(MB_WFULL + 8 * s), pol)
            core.bulk_copy_g2s(base + Int32(C.off_sfa + s * 512), wsrc + Int64(kb * BLKB + 16384), Int32(512),
                               mb + Int32(MB_WFULL + 8 * s), pol)
        else:
            core.bulk_copy_g2s(base + Int32(OFF_RING + s * C.slot), wsrc + Int64(kb * BLKB), Int32(BLKB),
                               mb + Int32(MB_WFULL + 8 * s), pol)

    @cute.jit
    def qbuk_copy(self, base: Int32, wqb: Int64, wuk: Int64, qt: Int32, nuk_here: Int32, blk: Int32, pol):
        """This CTA's q_b tile weights (MB_QBW) and W_UK tiles (MB_UKW) -> smem."""
        C = self.c
        mb = base
        if qt >= Int32(0):
            core.mbarrier_arrive_expect_tx(mb + Int32(MB_QBW), Int32(C.qbw_bytes))
            core.bulk_copy_g2s(base + Int32(C.off_qbw), wqb + Int64(qt) * Int64(C.qbw_bytes), Int32(C.qbw_bytes),
                               mb + Int32(MB_QBW), pol)
        if nuk_here > Int32(0):
            core.mbarrier_arrive_expect_tx(mb + Int32(MB_UKW), nuk_here * Int32(UKT_BYTES))
            for ui in cutlass.range_constexpr(C.ukmax):
                if Int32(ui) < nuk_here:
                    core.bulk_copy_g2s(base + Int32(C.off_ukw + ui * UKT_BYTES),
                                       wuk + Int64(blk + Int32(GRID * ui)) * Int64(UKT_BYTES),
                                       Int32(UKT_BYTES), mb + Int32(MB_UKW), pol)

    @cute.jit
    def qa_load_x(self, base: Int32, x: Int64, xs: Int64, rows: Int32, r: Int32, tid: Int32):
        """Warps 0-3: x rows (this K quarter) -> the no-swizzle K-major B image; the first 16 rows of the 12 SFB atoms."""
        TOK = self.c.tok
        NCH = TOK * 96
        NJ = NCH // 128
        ximg = base + Int32(self.c.off_ximg)
        # all loads first (predicated; one L2 round trip), then the smem stores: a load -> store loop of volatile asm
        # serializes NJ round trips
        vals = []
        for j in cutlass.range_constexpr(NJ):
            idx = tid + Int32(128 * j)
            t = idx // Int32(96)
            kc = idx % Int32(96)
            vals.append(F.ld_v4_pred(x + Int64(t) * Int64(H) + Int64(r * Int32(1536) + kc * Int32(16)),
                                     rows - t))
        svals = []
        for j in cutlass.range_constexpr(2):
            idx = tid + Int32(128 * j)
            ia = idx // Int32(16)
            o = idx % Int32(16)
            svals.append(F.ld_v4_pred(xs + Int64((r * Int32(KBC) + ia) * Int32(512) + o * Int32(16)),
                                      Int32(KBC * 16) - idx))
        for j in cutlass.range_constexpr(NJ):
            idx = tid + Int32(128 * j)
            t = idx // Int32(96)
            kc = idx % Int32(96)
            v4 = vals[j]
            F.st_shared_v4(ximg + kc * Int32(TOK * 16) + (t // Int32(8)) * Int32(128) + (t % Int32(8)) * Int32(16),
                           v4[0], v4[1], v4[2], v4[3])
        for j in cutlass.range_constexpr(2):
            idx = tid + Int32(128 * j)
            if idx < Int32(KBC * 16):
                ia = idx // Int32(16)
                o = idx % Int32(16)
                sv4 = svals[j]
                F.st_shared_v4(base + Int32(self.c.off_sfb) + ia * Int32(512) + o * Int32(16), sv4[0], sv4[1], sv4[2], sv4[3])
        core.fence_proxy_async_shared_cta()

    @cute.jit
    def qa_mma(self, base: Int32, tm: Int32):
        TOK = self.c.tok
        mb = base
        lead = T.elect_leader()
        idesc = Uint32(P.idesc_mxf8(128, TOK))
        bstep = (2 * TOK * 16) >> 4
        core.mbarrier_wait_parity(mb + Int32(MB_XFULL), Int32(0))
        T.tc_fence_after()
        C = self.c
        NS = C.nslot
        for kb in cutlass.range_constexpr(KBC):
            s = kb % NS
            core.mbarrier_wait_parity(mb + Int32(MB_WFULL + 8 * s), Int32(kb // NS))
            T.tc_fence_after()
            slot = base + Int32(OFF_RING + s * C.slot)
            sfa = slot + Int32(16384)
            if cutlass.const_expr(C.res):
                sfa = base + Int32(C.off_sfa + s * 512)
            P.cp_sf(lead, tm + Int32(T_SFA + 4 * kb), T.smem_desc(sfa, 0, 128, 0))
            if cutlass.const_expr(self.c.x_tma):  # SW128 K-major B (TMA image), 32 B per MMA as A
                bdesc = T.smem_desc(base + Int32(C.off_ximg + kb * TOK * 128), 16, 1024, 2)
            else:
                bdesc = T.smem_desc(base + Int32(C.off_ximg + kb * 8 * TOK * 16), TOK * 16, 128, 0)
            P.okb_burst(lead, tm + Int32(T_D), T.smem_desc(slot, 16, 1024, 2), bdesc,
                        tm + Int32(T_SFA + 4 * kb), tm + Int32(T_SFB + 4 * kb), Int32(1 if kb > 0 else 0), idesc,
                        T.smem_desc(base + Int32(C.off_sfb + kb * 512), 0, 128, 0), mb + Int32(MB_WEMPTY + 8 * s),
                        bstep=(2 if self.c.x_tma else bstep), commit=(kb < KBC - NS))
        P.tc_commit(lead, mb + Int32(MB_ACCF))
        cute.arch.sync_warp()

    @cute.jit
    def qa_epilogue(self, base: Int32, tm: Int32, qabl: Int64, rows: Int32, p: Int32, r: Int32, warp: Int32,
                    lane: Int32):
        TOK = self.c.tok
        mb = base
        core.mbarrier_wait_parity(mb + Int32(MB_ACCF), Int32(0))
        T.tc_fence_after()
        ta = tm + Int32(T_D) + ((warp * Int32(32)) << Int32(16))
        if cutlass.const_expr(TOK == 8):
            v = Q.tmem_rows1(ta)
        else:
            v = Q.tmem_rows2(ta)
        T.tc_fence_before()
        cute.arch.sync_warp()
        recv = base + Int32(self.c.off_recv)
        if warp != r:
            slot = r
            if r > warp:
                slot = r - Int32(1)
            rbar = core.mapa_shared_cluster(mb + Int32(MB_RFULL), warp)
            for c4 in cutlass.range_constexpr(TOK // 4):
                dst = core.mapa_shared_cluster(recv + ((slot * Int32(TOK // 4) + Int32(c4)) * Int32(32) + lane)
                                               * Int32(16), warp)
                core.st_async_v4_b32(dst, core.f32_bits(v[4 * c4]), core.f32_bits(v[4 * c4 + 1]),
                                     core.f32_bits(v[4 * c4 + 2]), core.f32_bits(v[4 * c4 + 3]), rbar)
        else:
            core.mbarrier_wait_parity(mb + Int32(MB_RFULL), Int32(0), ".acquire.cluster")
            pvs = []
            for k in cutlass.range_constexpr(4):
                slot = F.recv_slot(Int32(k), r)
                for c4 in cutlass.range_constexpr(TOK // 4):
                    pvs.append(P.ld_shared_v4_f32(recv + ((slot * Int32(TOK // 4) + Int32(c4)) * Int32(32) + lane)
                                                  * Int32(16)))
            parts = []
            for k in cutlass.range_constexpr(4):
                pk = []
                for c4 in cutlass.range_constexpr(TOK // 4):
                    pv = pvs[k * (TOK // 4) + c4]
                    for e in cutlass.range_constexpr(4):
                        pk.append(F.sel_eq_f32(Int32(k), r, v[4 * c4 + e], pv[e]))
                parts.append(pk)
            stg = base + Int32(self.c.off_stg)
            for t in cutlass.range_constexpr(TOK):
                s = F.add_f32(F.add_f32(F.add_f32(parts[0][t], parts[1][t]), parts[2][t]), parts[3][t])
                P.st_shared_bf16(stg + Int32(t * 64) + lane * Int32(2), s)
            cute.arch.sync_warp()
            col = p * Int32(128) + r * Int32(32)
            if col < Int32(NA):
                for i in cutlass.range_constexpr((TOK * 4 + 31) // 32):
                    c = lane + Int32(32 * i)
                    t = c // Int32(4)
                    q = c % Int32(4)
                    if t < rows:
                        w4 = F.ld_shared_v4(stg + t * Int32(64) + q * Int32(16))
                        F.st_relaxed_v4(qabl + Int64((t * Int32(NA) + col + q * Int32(8)) * Int32(2)), w4[0], w4[1],
                                        w4[2], w4[3])

    # ------------------------------------------------------------------ q_b

    @cute.jit
    def qb_tile(self, base: Int32, qabl: Int64, qnbl: Int64, zbuf: Int64, rows: Int32, gw, eps_q: Float32, qt: Int32,
                qpe: Int64, qp_s0: Int64, qp_s1: Int64, tid: Int32, warp: Int32, lane: Int32, marks: Int64,
                blk: Int32):
        C = self.c
        TOK = C.tok
        if cutlass.const_expr(C.coop):
            self.qb_prologue_coop(base, qabl, rows, gw, eps_q, tid, warp, lane, marks, blk)
        else:
            self.qb_prologue_solo(base, qabl, rows, gw, eps_q, tid, warp, lane, marks, blk)
        self.qb_mma_out(base, qnbl, rows, qt, qpe, qp_s0, qp_s1, tid, warp, lane, marks, blk)

    @cute.jit
    def qb_prologue_coop(self, base: Int32, qabl: Int64, rows: Int32, gw, eps_q: Float32, tid: Int32, warp: Int32,
                         lane: Int32, marks: Int64, blk: Int32):
        C = self.c
        TOK = C.tok
        mb = base
        c = blk % Int32(4)
        # ---- canary: warp 0 lanes 0..15 = the 16 q_a producer CTAs of this quarter (block b = 16 kt + 4 c + p is
        # produced by QA CTA b), one vector each at the last row
        if cutlass.const_expr(C.canary_qa):
            if warp == Int32(0):
                if lane < Int32(16):
                    pb = Int32(16) * (lane // Int32(4)) + Int32(4) * c + lane % Int32(4)
                    F.spin_v4(qabl + Int64(((rows - Int32(1)) * Int32(NA) + pb * Int32(32)) * Int32(2)), CANARY_NS)
            F.bar_named(1, THREADS)
        # ---- thread = (row t, stock norm thread jj = 32 w + 8 c + s % 8); its two 16-element vectors
        t = tid // Int32(16)
        sq = tid % Int32(16)
        jj = Int32(32) * (sq // Int32(8)) + Int32(8) * c + sq % Int32(8)
        act = warp < Int32(TOK // 2)
        addrs = []
        for vv in cutlass.range_constexpr(2):
            for hf in cutlass.range_constexpr(2):
                addrs.append(qabl + Int64((t * Int32(NA) + Int32(1024 * vv) + jj * Int32(16)) * Int32(2) + Int32(16 * hf)))
        nv = Int32(0)
        if t < rows:
            nv = Int32(4)
        w = F.poll_v4n(addrs, nv, C.poll_ns)
        self.mark(marks, blk, tid, 3)
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        for i in cutlass.range_constexpr(16):
            acc0, acc1 = F.sq_acc_bf16x2(w[i], acc0, acc1)
        leaf = F.add_f32(acc0, acc1)
        w_ = sq // Int32(8)
        s_ = sq % Int32(8)
        if cutlass.const_expr(C.bulk_x):  # [quarter c][row][16 leaves 8 w + s], one bulk copy per sibling
            lq = base + Int32(C.off_leaf) + c * Int32(TOK * 64)
            if act:
                F.st_shared_f32(lq + t * Int32(64) + (Int32(8) * w_ + s_) * Int32(4), leaf)
            core.fence_proxy_async_shared_cta()
            F.bar_named(1, THREADS)
            if tid == Int32(0):
                for k in cutlass.range_constexpr(1, 4):
                    dst = (c + Int32(k)) % Int32(4)
                    F.bulk_s2s_cluster(core.mapa_shared_cluster(lq, dst), lq, Int32(TOK * 64),
                                       core.mapa_shared_cluster(mb + Int32(MB_LEAFF), dst))
        else:
            lf = base + Int32(OFF_LEAF) + (t * Int32(64) + jj) * Int32(4)
            if act:
                F.st_shared_f32(lf, leaf)
                for k in cutlass.range_constexpr(1, 4):
                    dst = (c + Int32(k)) % Int32(4)
                    core.st_async_f32(core.mapa_shared_cluster(lf, dst), leaf,
                                      core.mapa_shared_cluster(mb + Int32(MB_LEAFF), dst))
            F.bar_named(1, THREADS)
        core.mbarrier_wait_parity(mb + Int32(MB_LEAFF), Int32(0), ".acquire.cluster")
        # ---- stock butterfly per (row, warp-of-64): lane i holds leaf 32 w + i
        red = base + Int32(MB_RED)
        for q in cutlass.range_constexpr((2 * TOK) // 8):
            pr = warp + Int32(8 * q)
            tr = pr // Int32(2)
            wr = pr % Int32(2)
            if cutlass.const_expr(C.bulk_x):
                sv = F.ld_shared_f32(base + Int32(C.off_leaf) + (lane // Int32(8)) * Int32(TOK * 64) + tr * Int32(64)
                                     + (wr * Int32(8) + lane % Int32(8)) * Int32(4))
            else:
                sv = F.ld_shared_f32(base + Int32(OFF_LEAF) + (tr * Int32(64) + wr * Int32(32) + lane) * Int32(4))
            for m in (16, 8, 4, 2, 1):
                sv = F.add_f32(sv, F.shfl_bfly_f32(sv, m))
            if lane == Int32(0):
                F.st_shared_f32(red + (tr * Int32(2) + wr) * Int32(4), sv)
        F.bar_named(1, THREADS)
        self.mark(marks, blk, tid, 7)
        qx = base + Int32(C.off_qx)
        qsf = base + Int32(C.off_qsf)
        qxf = mb + Int32(MB_QXF)
        if act:
            s0 = F.ld_shared_f32(red + t * Int32(8))
            s1 = F.ld_shared_f32(red + t * Int32(8) + Int32(4))
            rs = F.rsqrt_eps(F.add_f32(F.add_f32(Float32(0.0), s0), s1), 1.0 / 2048.0, eps_q)
            for vv in cutlass.range_constexpr(2):
                o = [F.norm_bf16x2(w[8 * vv + i], gw[8 * vv + i], rs) for i in range(8)]
                m = Float32(0.0)
                for i in cutlass.range_constexpr(8):
                    m = F.absmax_bf16x2(o[i], m)
                m = core.max_f32(m, F.shfl_bfly_f32(m, 1))
                sf, qs = F.ue8m0_stock(m)
                e = [F.e4m3x4_scaled(o[2 * i], o[2 * i + 1], qs) for i in range(4)]
                if cutlass.const_expr(C.bulk_x):  # quarter c: [row][(4 kt + p) K32 blocks of 32 B], kt = 2 vv + w
                    kq = Int32(4 * 2 * vv) + Int32(4) * w_ + s_ // Int32(2)
                    F.st_shared_v4(qx + c * Int32(C.qq) + t * Int32(QQ_ROW) + kq * Int32(32) + Int32(16) * (s_ % Int32(2)),
                                   e[0], e[1], e[2], e[3])
                    if (s_ % Int32(2)) == Int32(0):
                        F.st_shared_u8(qsf + c * Int32(TOK * 16) + t * Int32(16) + kq, sf)
                else:
                    qa_ = qx + t * Int32(QXS) + Int32(1024 * vv) + jj * Int32(16)
                    F.st_shared_v4(qa_, e[0], e[1], e[2], e[3])
                    for k in cutlass.range_constexpr(1, 4):
                        dst = (c + Int32(k)) % Int32(4)
                        core.st_async_v4_b32(core.mapa_shared_cluster(qa_, dst), e[0], e[1], e[2], e[3],
                                             core.mapa_shared_cluster(qxf, dst))
                    if (jj % Int32(2)) == Int32(0):
                        F.st_shared_u8(qsf + t * Int32(64) + Int32(32 * vv) + jj // Int32(2), sf)
        self.mark(marks, blk, tid, 12)
        if cutlass.const_expr(C.bulk_x):
            core.fence_proxy_async_shared_cta()
        F.bar_named(1, THREADS)
        if cutlass.const_expr(C.bulk_x):  # this CTA's quarter (values, then scales) to each sibling
            if tid == Int32(0):
                for k in cutlass.range_constexpr(1, 4):
                    dst = (c + Int32(k)) % Int32(4)
                    rb = core.mapa_shared_cluster(qxf, dst)
                    qv = qx + c * Int32(C.qq)
                    F.bulk_s2s_cluster(core.mapa_shared_cluster(qv, dst), qv, Int32(C.qq), rb)
                    qs_ = qsf + c * Int32(TOK * 16)
                    F.bulk_s2s_cluster(core.mapa_shared_cluster(qs_, dst), qs_, Int32(TOK * 16), rb)
        else:
            # this CTA's 4 sf bytes per (row, w, vector) form one aligned word: send it to the siblings
            if tid < Int32(4 * TOK):
                off = qsf + (tid // Int32(4)) * Int32(64) + Int32(32) * (tid % Int32(2)) + Int32(16) * (
                    (tid // Int32(2)) % Int32(2)) + Int32(4) * c
                wd = F.ld_shared_u32(off)
                for k in cutlass.range_constexpr(1, 4):
                    dst = (c + Int32(k)) % Int32(4)
                    F.st_async_b32(core.mapa_shared_cluster(off, dst), wd, core.mapa_shared_cluster(qxf, dst))
        self.mark(marks, blk, tid, 13)
        core.mbarrier_wait_parity(qxf, Int32(0), ".acquire.cluster")
        self.mark(marks, blk, tid, 14)
        F.bar_named(1, THREADS)
        self.mark(marks, blk, tid, 8)

    @cute.jit
    def qb_prologue_solo(self, base: Int32, qabl: Int64, rows: Int32, gw, eps_q: Float32, tid: Int32, warp: Int32,
                         lane: Int32, marks: Int64, blk: Int32):
        C = self.c
        TOK = C.tok
        NP = TOK // 4
        rr = tid // Int32(64)
        j = tid % Int32(64)
        # ---- canary: warps 0-1, lane c = one vector of q_a CTA c (cluster c / 4, rank c % 4) at the last row; the
        # full poll below then normally succeeds in one round (a 256-thread poll of 16 vectors on 128 CTAs floods L2)
        if warp < Int32(2):
            ca = qabl + Int64(((rows - Int32(1)) * Int32(NA) + (tid // Int32(4)) * Int32(128)
                               + (tid % Int32(4)) * Int32(32)) * Int32(2))
            F.spin_v4(ca, CANARY_NS)
        F.bar_named(1, THREADS)
        # ---- poll the q_a rows (valid rows only: a prefix of the vector list), norm, quantize
        addrs = []
        for ps in cutlass.range_constexpr(NP):
            for vv in cutlass.range_constexpr(2):
                for hf in cutlass.range_constexpr(2):
                    addrs.append(qabl + Int64(((Int32(4 * ps) + rr) * Int32(NA) + Int32(1024 * vv) + j * Int32(16))
                                              * Int32(2) + Int32(16 * hf)))
        nvq = ((rows - rr + Int32(3)) // Int32(4)) * Int32(4)
        w = F.poll_v4n(addrs, nvq, POLL_NS)
        self.mark(marks, blk, tid, 3)
        red = base + Int32(MB_RED)
        for ps in cutlass.range_constexpr(NP):
            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            for i in cutlass.range_constexpr(16):
                acc0, acc1 = F.sq_acc_bf16x2(w[16 * ps + i], acc0, acc1)
            s = F.add_f32(acc0, acc1)
            for m in (16, 8, 4, 2, 1):
                s = F.add_f32(s, F.shfl_bfly_f32(s, m))
            if lane == Int32(0):
                t = Int32(4 * ps) + rr
                F.st_shared_f32(red + (t * Int32(2) + (warp % Int32(2))) * Int32(4), s)
        F.bar_named(1, THREADS)
        self.mark(marks, blk, tid, 7)
        qx = base + Int32(OFF_QX)
        qsf = base + Int32(OFF_QSF)
        for ps in cutlass.range_constexpr(NP):
            t = Int32(4 * ps) + rr
            s0 = F.ld_shared_f32(red + t * Int32(8))
            s1 = F.ld_shared_f32(red + t * Int32(8) + Int32(4))
            rs = F.rsqrt_eps(F.add_f32(F.add_f32(Float32(0.0), s0), s1), 1.0 / 2048.0, eps_q)
            for vv in cutlass.range_constexpr(2):
                o = [F.norm_bf16x2(w[16 * ps + 8 * vv + i], gw[8 * vv + i], rs) for i in range(8)]
                m = Float32(0.0)
                for i in cutlass.range_constexpr(8):
                    m = F.absmax_bf16x2(o[i], m)
                m = core.max_f32(m, F.shfl_bfly_f32(m, 1))
                sf, qs = F.ue8m0_stock(m)
                e = [F.e4m3x4_scaled(o[2 * i], o[2 * i + 1], qs) for i in range(4)]
                F.st_shared_v4(qx + t * Int32(QXS) + Int32(1024 * vv) + j * Int32(16), e[0], e[1], e[2], e[3])
                if (j % Int32(2)) == Int32(0):
                    F.st_shared_u8(qsf + t * Int32(64) + Int32(32 * vv) + j // Int32(2), sf)
        F.bar_named(1, THREADS)
        self.mark(marks, blk, tid, 8)

    @cute.jit
    def qb_mma_out(self, base: Int32, qnbl: Int64, rows: Int32, qt: Int32, qpe: Int64, qp_s0: Int64, qp_s1: Int64,
                   tid: Int32, warp: Int32, lane: Int32, marks: Int64, blk: Int32):
        C = self.c
        TOK = C.tok
        qx = base + Int32(C.off_qx)
        qsf = base + Int32(C.off_qsf)
        # ---- warp-split-K HMMA (warp w: K warp w % 4, token octet w / 4)
        kw = warp % Int32(4)
        ni = warp // Int32(4)
        g = lane // Int32(4)
        tq = lane % Int32(4)
        qbw = base + Int32(C.off_qbw)
        qbs = qbw + Int32(C.qbw_wbytes)
        part = base + Int32(C.off_part)
        if (ni * Int32(8) < rows) & (ni < Int32(TOK // 8)):
            acc = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
            t0 = ni * Int32(8) + Int32(2) * tq
            xrow = qx + (ni * Int32(8) + g) * Int32(QXS)
            if cutlass.const_expr(C.bulk_x):
                xrow = qx + kw * Int32(C.qq) + (ni * Int32(8) + g) * Int32(QQ_ROW)
            for kt in cutlass.range_constexpr(4):
                wd = Int32(4 * kt) + kw
                wsw0 = F.ld_shared_u32(qbs + g * Int32(64) + wd * Int32(4))
                wsw1 = F.ld_shared_u32(qbs + (g + Int32(8)) * Int32(64) + wd * Int32(4))
                if cutlass.const_expr(C.bulk_x):
                    xsw0 = F.ld_shared_u32(qsf + kw * Int32(TOK * 16) + t0 * Int32(16) + Int32(4 * kt))
                    xsw1 = F.ld_shared_u32(qsf + kw * Int32(TOK * 16) + (t0 + Int32(1)) * Int32(16) + Int32(4 * kt))
                else:
                    xsw0 = F.ld_shared_u32(qsf + t0 * Int32(64) + wd * Int32(4))
                    xsw1 = F.ld_shared_u32(qsf + (t0 + Int32(1)) * Int32(64) + wd * Int32(4))
                afs = []
                b0s = []
                b1s = []
                for pp in cutlass.range_constexpr(4):
                    kb = Int32(16 * kt + pp) + Int32(4) * kw
                    if cutlass.const_expr(C.qb_f16w):
                        afs.append(F.ld_shared_v4(qbw + (kb * Int32(32) + lane) * Int32(32)))
                        afs.append(F.ld_shared_v4(qbw + (kb * Int32(32) + lane) * Int32(32) + Int32(16)))
                    else:
                        afs.append(F.ld_shared_v4(qbw + (kb * Int32(32) + lane) * Int32(16)))
                    xb_ = xrow + kb * Int32(32)
                    if cutlass.const_expr(C.bulk_x):
                        xb_ = xrow + Int32((4 * kt + pp) * 32)
                    b0s.append(F.ld_shared_u32(xb_ + Int32(4) * tq))
                    b1s.append(F.ld_shared_u32(xb_ + Int32(16) + Int32(4) * tq))
                for pp in cutlass.range_constexpr(4):
                    b0 = b0s[pp]
                    b1 = b1s[pp]
                    if cutlass.const_expr(C.qb_f16w):
                        fa = afs[2 * pp]
                        fb = afs[2 * pp + 1]
                        al0, ah0, al1, ah1 = fa[0], fa[1], fa[2], fa[3]
                        al2, ah2, al3, ah3 = fb[0], fb[1], fb[2], fb[3]
                    else:
                        af = afs[pp]
                        al0, ah0 = F.unpack_e4m3x4(af[0])
                        al1, ah1 = F.unpack_e4m3x4(af[1])
                        al2, ah2 = F.unpack_e4m3x4(af[2])
                        al3, ah3 = F.unpack_e4m3x4(af[3])
                    bl0, bh0 = F.unpack_e4m3x4(b0)
                    bl1, bh1 = F.unpack_e4m3x4(b1)
                    c = F.mma_k32_from_f16(al0, al1, ah0, ah1, al2, al3, ah2, ah3, bl0, bh0, bl1, bh1)
                    ws0 = F.e8m0_byte_f32(wsw0, pp)
                    ws1 = F.e8m0_byte_f32(wsw1, pp)
                    xs0 = F.e8m0_byte_f32(xsw0, pp)
                    xs1 = F.e8m0_byte_f32(xsw1, pp)
                    acc[0] = F.fma_scaled(c[0], ws0, xs0, acc[0])
                    acc[1] = F.fma_scaled(c[1], ws0, xs1, acc[1])
                    acc[2] = F.fma_scaled(c[2], ws1, xs0, acc[2])
                    acc[3] = F.fma_scaled(c[3], ws1, xs1, acc[3])
            pb = part + ((kw * Int32(2) + ni) * Int32(128)) * Int32(4)
            F.st_shared_f32(pb + (g * Int32(8) + Int32(2) * tq) * Int32(4), acc[0])
            F.st_shared_f32(pb + (g * Int32(8) + Int32(2) * tq + Int32(1)) * Int32(4), acc[1])
            F.st_shared_f32(pb + ((g + Int32(8)) * Int32(8) + Int32(2) * tq) * Int32(4), acc[2])
            F.st_shared_f32(pb + ((g + Int32(8)) * Int32(8) + Int32(2) * tq + Int32(1)) * Int32(4), acc[3])
        F.bar_named(1, THREADS)
        self.mark(marks, blk, tid, 9)
        qout = base + Int32(C.off_qout)
        if tid < Int32(16 * TOK):
            f = tid % Int32(16)
            tt = tid // Int32(16)
            n2 = tt // Int32(8)
            t8 = tt % Int32(8)
            tot = Float32(0.0)
            for k in cutlass.range_constexpr(4):
                tot = F.add_f32(tot, F.ld_shared_f32(part + (((Int32(2 * k) + n2) * Int32(16) + f) * Int32(8) + t8)
                                                     * Int32(4)))
            P.st_shared_bf16(qout + (tt * Int32(16) + f) * Int32(2), tot)
        F.bar_named(1, THREADS)
        self.mark(marks, blk, tid, 10)
        h = qt // Int32(16)
        jt = qt % Int32(16)
        if jt < Int32(12):
            if tid < Int32(2) * rows:
                tn = tid // Int32(2)
                hh = tid % Int32(2)
                w4 = F.ld_shared_v4(qout + tn * Int32(32) + hh * Int32(16))
                F.st_relaxed_v4(qnbl + Int64(((tn * Int32(C.heads) + h) * Int32(NOPE) + jt * Int32(16)) * Int32(2)
                                             + hh * Int32(16)), w4[0], w4[1], w4[2], w4[3])
        else:
            if tid < Int32(8) * rows:
                tr = tid // Int32(8)
                ir = tid % Int32(8)
                xw = F.ld_shared_u32(qout + tr * Int32(32) + ir * Int32(4))
                cssn = F.ld_shared_u32(base + Int32(C.off_rope) + (tr * Int32(8) + ir) * Int32(4))
                y = F.rope_rotate(xw, cssn)
                pj = (jt - Int32(12)) * Int32(8) + ir
                F.st_global_u32(qpe + (Int64(tr) * qp_s0 + Int64(h) * qp_s1 + Int64(pj * Int32(2))) * Int64(2), y)

    # ------------------------------------------------------------------ KV row

    @cute.jit
    def kv_row(self, base: Int32, qabl: Int64, rows: Int32, gkw, eps_k: Float32, kv: Int64, kv_stride: Int64,
               locv: Int64, skip_loc: Int64, tl: Int32, lane: Int32):
        t = tl
        a0 = qabl + Int64((t * Int32(NA) + Int32(QA) + lane * Int32(16)) * Int32(2))
        a2 = qabl + Int64((t * Int32(NA) + Int32(QA + KVA) + (lane % Int32(8)) * Int32(8)) * Int32(2))
        w = F.poll_v4([a0, a0 + Int64(16), a2], self.c.poll_ns)
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        for i in cutlass.range_constexpr(8):
            acc0, acc1 = F.sq_acc_bf16x2(w[i], acc0, acc1)
        s = F.add_f32(acc0, acc1)
        for m in (16, 8, 4, 2, 1):
            s = F.add_f32(s, F.shfl_bfly_f32(s, m))
        rs = F.rsqrt_eps(s, 1.0 / 512.0, eps_k)
        o = [F.norm_bf16x2(w[i], gkw[i], rs) for i in range(8)]
        e = [F.e4m3x4_plain(o[2 * i], o[2 * i + 1]) for i in range(4)]
        # k_pe pair ``lane``: word lane % 4 of the vector lane / 4 polled
        src = lane // Int32(4)
        c0 = F.shfl_idx_u32(w[8], src)
        c1 = F.shfl_idx_u32(w[9], src)
        c2 = F.shfl_idx_u32(w[10], src)
        c3 = F.shfl_idx_u32(w[11], src)
        sel = lane % Int32(4)
        kp = c0
        if sel == Int32(1):
            kp = c1
        if sel == Int32(2):
            kp = c2
        if sel == Int32(3):
            kp = c3
        cssn = F.ld_shared_u32(base + Int32(self.c.off_rope) + Int32(1024) + ((t % Int32(8)) * Int32(32) + lane) * Int32(4))
        rope = F.e4m3x2_plain(F.rope_rotate(kp, cssn))
        if locv != skip_loc:
            row = kv + locv * kv_stride
            F.st_plain_v4(row + Int64(lane * Int32(16)), e[0], e[1], e[2], e[3])
            F.st_global_u16(row + Int64(Int32(KVL) + lane * Int32(2)), rope)

    # ------------------------------------------------------------------ W_UK absorb

    @cute.jit
    def uk_tile(self, base: Int32, qnbl: Int64, zbuf: Int64, rows: Int32, u: Int32, ui: Int32, nt: Int32, qno: Int64,
                qn_s0: Int64, qn_s1: Int64, lane: Int32):
        C = self.c
        h = u // Int32(32)
        n0 = (u % Int32(32)) * Int32(16)
        g = lane // Int32(4)
        q = lane % Int32(4)
        t = nt * Int32(8) + g
        # canary: lane jt < 12 waits for one vector of nope tile jt (head h) at this octet's last valid token
        if cutlass.const_expr(C.canary_uk):
            if lane < Int32(12):
                tl = rows - Int32(1)
                if tl > nt * Int32(8) + Int32(7):
                    tl = nt * Int32(8) + Int32(7)
                F.spin_v4(qnbl + Int64(((tl * Int32(C.heads) + h) * Int32(NOPE) + lane * Int32(16)) * Int32(2)),
                          CANARY_NS)
            cute.arch.sync_warp()
        addrs = []
        for c in cutlass.range_constexpr(6):
            addrs.append(qnbl + Int64(((t * Int32(C.heads) + h) * Int32(NOPE) + Int32(32 * c) + q * Int32(8))
                                      * Int32(2)))
        nvu = Int32(0)
        if t < rows:
            nvu = Int32(6)
        xv = F.poll_v4n(addrs, nvu, C.poll_ns)
        ukw = base + Int32(C.off_ukw) + ui * Int32(UKT_BYTES)
        tot = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
        for c in cutlass.range_constexpr(6):
            lo = F.ld_shared_v4(ukw + (Int32(c * 32) + lane) * Int32(32))
            hi = F.ld_shared_v4(ukw + (Int32(c * 32) + lane) * Int32(32) + Int32(16))
            z = Float32(0.0)
            a1 = core.mma_m16n8k16_bf16((lo[0], hi[0], lo[1], hi[1]), (xv[4 * c], xv[4 * c + 1]), (z, z, z, z))
            a2 = core.mma_m16n8k16_bf16((lo[2], hi[2], lo[3], hi[3]), (xv[4 * c + 2], xv[4 * c + 3]), a1)
            for i in cutlass.range_constexpr(4):
                tot[i] = F.add_f32(tot[i], a2[i])
        for i in cutlass.range_constexpr(4):
            f = g + Int32(8 * (i // 2))
            tt = nt * Int32(8) + Int32(2) * q + Int32(i % 2)
            if tt < rows:
                F.st_global_u16(qno + (Int64(tt) * qn_s0 + Int64(h) * qn_s1 + Int64(n0 + f)) * Int64(2),
                                F.bf16_bits(tot[i]))

    # ------------------------------------------------------------------ kernel

    @cute.kernel
    def kernel(self, wq: Int64, wqb: Int64, wuk: Int64, x: Int64, xs: Int64, rows: Int32, gq: Int64, gk: Int64,
               qab: Int64, qnb: Int64, ctr: Int64, zbuf: Int64, kv: Int64, kv_stride: Int64, loc: Int64,
               skip_loc: Int64, pos: Int64, pstride: Int64, cos_sin: Int64, axis_bits: Int64, qno: Int64,
               qn_s0: Int64, qn_s1: Int64, qpe: Int64, qp_s0: Int64, qp_s1: Int64, marks: Int64, eps_q: Float32,
               eps_k: Float32, x_atom: cute.CopyAtom):
        C = self.c
        TOK = C.tok
        t_, _, _ = cute.arch.thread_idx()
        b_, _, _ = cute.arch.block_idx()
        tid = Int32(t_)
        blk = Int32(b_)
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        sm = SmemAllocator().allocate_tensor(Uint8, cute.make_layout(C.smem), 1024)
        base = Int32(sm.iterator.toint())
        mb = base
        self.mark(marks, blk, tid, 0)
        is_qa = blk < Int32(NQA)
        # tile map
        qt = Int32(-1)
        if blk >= Int32(NQA):
            qt = blk - Int32(NQA)
        else:
            if blk + Int32(NXC) < Int32(C.nqt):
                qt = blk + Int32(NXC)
        is_kv = (blk >= Int32(C.kv0)) & (blk < Int32(C.kv0 + 2))
        nuk_here = Int32(0)
        for ui in cutlass.range_constexpr(C.ukmax):
            if blk + Int32(GRID * ui) < Int32(C.nuk):
                nuk_here = nuk_here + Int32(1)
        if tid == Int32(0):
            if is_qa:
                for s in cutlass.range_constexpr(C.nslot):
                    core.mbarrier_init(mb + Int32(MB_WFULL + 8 * s), 1)
                    core.mbarrier_init(mb + Int32(MB_WEMPTY + 8 * s), 1)
                core.mbarrier_init(mb + Int32(MB_XFULL), 1 if C.x_tma else 128)
                core.mbarrier_init(mb + Int32(MB_ACCF), 1)
                core.mbarrier_init(mb + Int32(MB_RFULL), 1)
                core.mbarrier_arrive_expect_tx(mb + Int32(MB_RFULL), Int32(3 * TOK * 32 * 4))
            core.mbarrier_init(mb + Int32(MB_QBW), 1)
            core.mbarrier_init(mb + Int32(MB_UKW), 1)
            if cutlass.const_expr(C.coop):
                if qt >= Int32(0):
                    core.mbarrier_init(mb + Int32(MB_LEAFF), 1)
                    core.mbarrier_arrive_expect_tx(mb + Int32(MB_LEAFF), Int32(C.leaf_tx))
                    core.mbarrier_init(mb + Int32(MB_QXF), 1)
                    core.mbarrier_arrive_expect_tx(mb + Int32(MB_QXF), Int32(C.qx_tx))
            core.fence_mbarrier_init_release_cluster()
        if is_qa:
            if warp == Int32(4):
                T.tmem_alloc(mb + Int32(MB_TMEM), TMEM_COLS)
        T.tc_fence_before()
        core.sync_threads()
        T.tc_fence_after()
        tm = Int32(core.ld_shared_u32(mb + Int32(MB_TMEM)))
        pol = core.l2_policy("evict_first")
        # ---- constant loads before the PDL wait
        if warp == Int32(5):
            if lane == Int32(0):
                if is_qa:
                    wsrc = wq + Int64(blk) * Int64(KBC * BLKB)
                    for s in cutlass.range_constexpr(C.nslot):
                        self.qa_wcopy(base, wsrc, s, s, pol)
                    for kb in cutlass.range_constexpr(C.nslot, KBC):
                        core.bulk_prefetch_l2(wsrc + Int64(kb * BLKB), Int32(BLKB))
        if warp == Int32(6):
            if lane == Int32(0):
                if cutlass.const_expr(C.res):
                    if is_qa:  # copied after the QA MMAs (the ring is theirs until then)
                        if qt >= Int32(0):
                            core.bulk_prefetch_l2(wqb + Int64(qt) * Int64(C.qbw_bytes), Int32(C.qbw_bytes))
                        for ui in cutlass.range_constexpr(C.ukmax):
                            if Int32(ui) < nuk_here:
                                core.bulk_prefetch_l2(wuk + Int64(blk + Int32(GRID * ui)) * Int64(UKT_BYTES),
                                                      Int32(UKT_BYTES))
                    else:
                        self.qbuk_copy(base, wqb, wuk, qt, nuk_here, blk, pol)
                else:
                    self.qbuk_copy(base, wqb, wuk, qt, nuk_here, blk, pol)
        # norm gamma (q_b CTAs: 2 vectors of 16 bf16 per thread), kv gamma (KV CTAs: 16 per lane): loaded everywhere
        jn = tid % Int32(64)
        if cutlass.const_expr(C.coop):
            sqn = tid % Int32(16)
            jn = Int32(32) * (sqn // Int32(8)) + Int32(8) * (blk % Int32(4)) + sqn % Int32(8)
        gw = []
        for vv in cutlass.range_constexpr(2):
            for hf in cutlass.range_constexpr(2):
                gv = F.ld_v4(gq + Int64((Int32(1024 * vv) + jn * Int32(16)) * Int32(2) + Int32(16 * hf)))
                for e in cutlass.range_constexpr(4):
                    gw.append(gv[e])
        gkw = []
        for hf in cutlass.range_constexpr(2):
            gv = F.ld_v4(gk + Int64(lane * Int32(32) + Int32(16 * hf)))
            for e in cutlass.range_constexpr(4):
                gkw.append(gv[e])
        locv = Int64(0)
        if is_kv:
            tl = (blk - Int32(C.kv0)) * Int32(8) + warp
            if tl < rows:
                locv = F.ld_s64(loc + Int64(tl) * Int64(8))
                ax = Int32((axis_bits >> Int64(lane * Int32(2))) & Int64(3))
                pv = F.ld_s64(pos + (Int64(ax) * pstride + Int64(tl)) * Int64(8))
                cb = cos_sin + (pv * Int64(ROPE) + Int64(lane)) * Int64(2)
                cs = F.mrope_cs(F.ld_u16(cb), F.ld_u16(cb + Int64(ROPE)), Uint32(ax))
                F.st_shared_u32(base + Int32(C.off_rope) + Int32(1024) + (warp * Int32(32) + lane) * Int32(4), cs)
        if qt >= Int32(0):
            if (qt % Int32(16)) >= Int32(12):
                if tid < Int32(8 * TOK):
                    tq_ = tid // Int32(8)
                    iq_ = tid % Int32(8)
                    if tq_ < rows:
                        pjq = ((qt % Int32(16)) - Int32(12)) * Int32(8) + iq_
                        axq = Int32((axis_bits >> Int64(pjq * Int32(2))) & Int64(3))
                        pvq = F.ld_s64(pos + (Int64(axq) * pstride + Int64(tq_)) * Int64(8))
                        cbq = cos_sin + (pvq * Int64(ROPE) + Int64(pjq)) * Int64(2)
                        csq = F.mrope_cs(F.ld_u16(cbq), F.ld_u16(cbq + Int64(ROPE)), Uint32(axq))
                        F.st_shared_u32(base + Int32(C.off_rope) + (tq_ * Int32(8) + iq_) * Int32(4), csq)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        core.pdl_launch_dependents()
        core.pdl_wait()
        self.mark(marks, blk, tid, 1)
        # ---- phase; re-arm this CTA's share of the other halves; commit
        ph = Int32(F.ld_relaxed_u32(ctr + Int64(4)) & Uint32(1))
        oth = Int32(1) - ph
        NV1 = C.qab_half // 16
        TOTV = NV1 + C.qnb_half // 16
        PER = (TOTV + GRID - 1) // GRID
        if tid < Int32(PER):
            iv = blk * Int32(PER) + tid
            if iv < Int32(TOTV):
                ff = Uint32(0xFFFFFFFF)
                if iv < Int32(NV1):
                    F.st_plain_v4(qab + Int64(oth) * Int64(C.qab_half) + Int64(iv) * Int64(16), ff, ff, ff, ff)
                else:
                    F.st_plain_v4(qnb + Int64(oth) * Int64(C.qnb_half) + Int64(iv - Int32(NV1)) * Int64(16), ff, ff,
                                  ff, ff)
        if tid == Int32(0):
            inc = Int64(1)
            if blk == Int32(0):
                inc = Int64((1 << 32) - (GRID - 1))
            F.red_add_u64(ctr, inc)
        qabl = qab + Int64(ph) * Int64(C.qab_half)
        qnbl = qnb + Int64(ph) * Int64(C.qnb_half)
        # ---- QA
        if is_qa:
            p = blk // Int32(4)
            r = blk % Int32(4)
            if warp < Int32(4):
                if cutlass.const_expr(C.x_tma):
                    core.mbarrier_wait_parity(mb + Int32(MB_XFULL), Int32(0))
                else:
                    self.qa_load_x(base, x, xs, rows, r, tid)
                    core.mbarrier_arrive(mb + Int32(MB_XFULL))
                self.mark(marks, blk, tid, 11)
                self.qa_epilogue(base, tm, qabl, rows, p, r, warp, lane)
            elif warp == Int32(4):
                self.qa_mma(base, tm)
            elif warp == Int32(5):
                if lane == Int32(0):
                    if cutlass.const_expr(C.x_tma):
                        xb = mb + Int32(MB_XFULL)
                        core.mbarrier_arrive_expect_tx(xb, Int32(TOK * 1536 + KBC * 256))
                        for kb in cutlass.range_constexpr(KBC):
                            F.tma_2d(x_atom, base + Int32(C.off_ximg + kb * TOK * 128), r * Int32(1536) + Int32(kb * 128),
                                     Int32(0), xb)
                        for ia in cutlass.range_constexpr(KBC):
                            core.bulk_copy_g2s(base + Int32(C.off_sfb + ia * 512),
                                               xs + Int64((r * Int32(KBC) + Int32(ia)) * Int32(512)), Int32(256), xb)
                    wsrc = wq + Int64(blk) * Int64(KBC * BLKB)
                    for kb in cutlass.range_constexpr(C.nslot, KBC):
                        s = kb - C.nslot
                        core.mbarrier_wait_parity(mb + Int32(MB_WEMPTY + 8 * s), Int32(0))
                        self.qa_wcopy(base, wsrc, kb, s, pol)
                    if cutlass.const_expr(C.res):  # the ring is free once every QA MMA completed
                        core.mbarrier_wait_parity(mb + Int32(MB_ACCF), Int32(0))
                        self.qbuk_copy(base, wqb, wuk, qt, nuk_here, blk, pol)
                cute.arch.sync_warp()
            self.mark(marks, blk, tid, 2)
            core.sync_threads()
            if warp == Int32(4):
                T.tc_fence_after()
                T.tmem_free(tm, TMEM_COLS)
            # every DSMEM access of this cluster is done once each owner passed its RFULL wait: arrive now, wait at
            # exit (no end-of-kernel cluster rendezvous on the critical path)
            cute.arch.cluster_arrive()
        # ---- KV rows
        if is_kv:
            tl = (blk - Int32(C.kv0)) * Int32(8) + warp
            if tl < rows:
                self.kv_row(base, qabl, rows, gkw, eps_k, kv, kv_stride, locv, skip_loc, tl, lane)
        # ---- q_b tile
        if qt >= Int32(0):
            core.mbarrier_wait_parity(mb + Int32(MB_QBW), Int32(0))
            self.qb_tile(base, qabl, qnbl, zbuf, rows, gw, eps_q, qt, qpe, qp_s0, qp_s1, tid, warp, lane, marks, blk)
            self.mark(marks, blk, tid, 4)
        # ---- W_UK tiles
        if nuk_here > Int32(0):
            core.mbarrier_wait_parity(mb + Int32(MB_UKW), Int32(0))
            NTW = TOK // 8
            uix = warp // Int32(NTW)
            ntx = warp % Int32(NTW)
            if uix < nuk_here:
                if ntx * Int32(8) < rows:
                    self.uk_tile(base, qnbl, zbuf, rows, blk + uix * Int32(GRID), uix, ntx, qno, qn_s0, qn_s1, lane)
        self.mark(marks, blk, tid, 5)
        if is_qa:
            cute.arch.cluster_wait()
        self.mark(marks, blk, tid, 6)


# ---------------------------------------------------------------- packing (host)


def pack_qa(w1_u8, s1_sw):
    """w1 [2624, 6144] e4m3 bits (u8), s1_sw = FlashInfer block_scale_interleave(s1) (the stock SFA bytes, rows padded
    to 2688) -> [84, 12, BLKB] u8: CTA 4p + r, K-block i = the SW128 image of rows 128p.. x K tile 12r + i + its atom."""
    import torch

    n, k = w1_u8.shape
    assert (n, k) == (NA, H)
    w = torch.zeros(NAP, H, dtype=torch.uint8, device=w1_u8.device)
    w[:NA] = w1_u8
    nkt = k // 128
    w = w.reshape(NMT, 128, nkt, 128).permute(0, 2, 1, 3).reshape(NMT, nkt, 16, 8, 8, 16)
    r8 = torch.arange(8, device=w.device)[:, None]
    up = torch.arange(8, device=w.device)[None, :]
    w = w[:, :, :, r8, up ^ r8, :].reshape(NMT, nkt, 16384)
    a = s1_sw.reshape(-1)[: NMT * nkt * 512].reshape(NMT, nkt, 512)
    blk = torch.cat([w, a], dim=2)
    return blk.reshape(NMT, 4, KBC, BLKB).reshape(NQA, KBC, BLKB).contiguous()


def pack_qb(w3_u8, s3, f16w: bool = QB_F16W):
    """q_b weight [heads * 256, 2048] e4m3 bits, raw ue8m0 scales [heads * 256, 64] -> [heads * 16, QBW_BYTES]: per
    16-feature tile, per K32 block kb, lane (g, t): words W[g][32kb + 4t..], W[g + 8][..], W[g][32kb + 16 + 4t..],
    W[g + 8][..] (the m16n8k32 A fragment), then the tile's scales [16 rows][64 blocks]."""
    import torch

    n, k = w3_u8.shape
    nt = n // 16
    dev = w3_u8.device
    W = w3_u8.reshape(nt, 16, k // 32, 32).permute(0, 2, 1, 3)  # [nt, kb, row, byte]
    ln = torch.arange(32, device=dev).view(32, 1, 1)
    wi = torch.arange(4, device=dev).view(1, 4, 1)
    by = torch.arange(4, device=dev).view(1, 1, 4)
    row = ((ln // 4) + 8 * (wi % 2)).expand(32, 4, 4)
    col = 4 * (ln % 4) + 16 * (wi // 2) + by  # [32, 4, 4]
    A = W[:, :, row, col]  # [nt, kb, 32, 4, 4]
    if f16w:  # exact: every e4m3 value is an f16; element order = the in-kernel cvt.f16x2.e4m3x2 unpack's
        A = A.contiguous().view(torch.float8_e4m3fn).to(torch.float16).view(torch.uint8)
    A = A.reshape(nt, 65536 if f16w else 32768)
    S = s3.reshape(nt, 16 * (k // 32))
    return torch.cat([A, S], dim=1).contiguous()


def pack_uk(w_kc_rm):
    """W_UK [heads, 192, 512] bf16 (k, n) -> [heads * 32, 6144] u8: per 16-feature tile, chunk c, lane (g, q): 8 bf16
    w_t[n0 + g][32c + 8q ..] then w_t[n0 + g + 8][..] (w_t = the stock bmm's [n, k] operand)."""
    import torch

    heads = w_kc_rm.shape[0]
    dev = w_kc_rm.device
    wt = w_kc_rm.transpose(1, 2)  # [h, 512, 192]
    u = torch.arange(heads * 32, device=dev).view(-1, 1, 1, 1, 1)
    c = torch.arange(6, device=dev).view(1, -1, 1, 1, 1)
    ln = torch.arange(32, device=dev).view(1, 1, -1, 1, 1)
    hl = torch.arange(2, device=dev).view(1, 1, 1, -1, 1)
    e = torch.arange(8, device=dev).view(1, 1, 1, 1, -1)
    h = u // 32
    n = (u % 32) * 16 + ln // 4 + 8 * hl
    kk = 32 * c + 8 * (ln % 4) + e
    vals = wt[h, n, kk]  # [U, 6, 32, 2, 8]
    return vals.contiguous().view(torch.uint8).reshape(heads * 32, UKT_BYTES).contiguous()


class FrontRunner:
    """The persistent front of one device: compiled kernels per (tok, marks), the Lamport halves + phase counter, and
    weight packing. Not thread-safe; one per device."""

    def __init__(self, device, heads: int = 8, coop: bool = True, canary_qa: bool = CANARY_QA, canary_uk: bool = True,
                 qb_f16w: bool = QB_F16W, x_tma=X_TMA, qa_res: bool = QA_RES, bulk_x: bool = BULK_X,
                 poll_ns: int = POLL_NS):
        import torch

        self.device = device
        self.heads = heads
        self.coop = coop
        self.opts = dict(coop=coop, canary_qa=canary_qa, canary_uk=canary_uk, qb_f16w=qb_f16w, x_tma=x_tma,
                         qa_res=qa_res, bulk_x=bulk_x, poll_ns=poll_ns)
        self._k = {}
        c = FrontCfg(heads, 16)
        self.qab = torch.full((2, c.qab_half), 255, dtype=torch.uint8, device=device)
        self.qnb = torch.full((2, c.qnb_half), 255, dtype=torch.uint8, device=device)
        self.ctr = torch.zeros(1, dtype=torch.int64, device=device)
        self.zbuf = torch.zeros(64, dtype=torch.uint8, device=device)
        self.marks = torch.zeros(GRID * NMARK, dtype=torch.int64, device=device)

    def kernel(self, tok: int, marks: bool = False):
        key = (tok, marks)
        k = self._k.get(key)
        if k is None:
            z, o = Int64(0), Int32(1)
            f = Float32(1e-5)
            k = cute.compile(FrontTc(FrontCfg(self.heads, tok, **self.opts), marks), z, z, z, z, z, o, z, z, z, z, z, z, z, z, z,
                             z, z, z, z, z, z, z, z, z, z, z, z, f, f, cuda.CUstream(0))
            self._k[key] = k
        return k

    @staticmethod
    def pack(w1_u8, s1_sw, w3_u8, s3, w_kc_rm, qb_f16w: bool = QB_F16W):
        return pack_qa(w1_u8, s1_sw), pack_qb(w3_u8, s3, qb_f16w), pack_uk(w_kc_rm)

    def phase(self):
        return int((int(self.ctr.item()) >> 32) & 1)

    def run(self, blobs, x8, xs, rows, gq, gk, eps_q, eps_k, kv, kv_stride, loc, skip_loc, positions, cos_sin,
            axis_bits, q_nope_out, q_pe_out, marks=False, stream=None):
        """x8 [rows, 6144] e4m3 (u8 view ok), xs: its swizzled scales; kv: u8 base of the layer's KV pool, kv_stride in
        bytes; loc int64 [rows]; positions int64 [3, >= rows]; q_nope_out [rows, heads, 512] bf16 view; q_pe_out
        [rows, heads, 64] bf16 view."""
        import torch

        tok = 8 if rows <= 8 else 16
        k = self.kernel(tok, marks)
        s = stream if stream is not None else torch.cuda.current_stream(self.device).cuda_stream
        wq, wqb, wuk = blobs
        k(Int64(wq.data_ptr()), Int64(wqb.data_ptr()), Int64(wuk.data_ptr()), Int64(x8.data_ptr()),
          Int64(xs.data_ptr()), Int32(rows), Int64(gq.data_ptr()), Int64(gk.data_ptr()), Int64(self.qab.data_ptr()),
          Int64(self.qnb.data_ptr()), Int64(self.ctr.data_ptr()), Int64(self.zbuf.data_ptr()), Int64(kv.data_ptr()),
          Int64(kv_stride), Int64(loc.data_ptr()), Int64(skip_loc), Int64(positions.data_ptr()),
          Int64(positions.stride(0)), Int64(cos_sin.data_ptr()), Int64(axis_bits), Int64(q_nope_out.data_ptr()),
          Int64(q_nope_out.stride(0)), Int64(q_nope_out.stride(1)), Int64(q_pe_out.data_ptr()),
          Int64(q_pe_out.stride(0)), Int64(q_pe_out.stride(1)), Int64(self.marks.data_ptr()), Float32(eps_q),
          Float32(eps_k), cuda.CUstream(s))
