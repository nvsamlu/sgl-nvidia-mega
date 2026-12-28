# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Stage 1 (v0, timing skeleton): the attention front of one GLM-5.4 layer in one launch, TP4 (16 heads per rank)
or TP8 (8 heads per rank).

Replaces the stock chain qkv_a (``mxfp8_small_m_gemm``) -> q_a / kv_a RMSNorm + MXFP8 (``dual_rmsnorm_mxfp8_g32``)
-> q_b (cutlass MXFP8) -> W_UK absorb (``bf16_bmm_small_m_with_decode_prep``): at TP4 13.7 us (R=4) / 15.3 us (R=16)
of critical path per layer after the hop, 106 layers per verify forward.

One CTA per SM (152), 8 warps. Every CTA bulk-copies its constant weight slices into shared memory **before**
``griddepcontrol.wait`` (they land while the hop that precedes the kernel runs), then:

- P1 qkv_a: 164 tiles of 16 output features x K 6144 (``mma.sync`` m16n8k32 E4M3, weights as A, the 8/16 token rows
  as N, K split over the 8 warps, the ue8m0 block scales of both operands applied per 32-wide K block in FP32, a
  fixed-order cross-warp sum, BF16 out). q_a tiles 0-127 on CTAs 12-139; the 36 kv tiles on CTAs 0-11 (two each) and
  140-151, off the q critical path. Each finished tile counts itself in a flag (release).
- P3 q_b (CTAs 12-151, up to 2 tiles of 16 of the heads x 256 per-rank q_b features): wait for the 128 q_a tiles,
  recompute the row RMS of q_a in every CTA (no extra hop), normalize, quantize to MXFP8 g32 straight into the B
  fragments, MMA. Every finished nope tile counts itself in its head's flag.
- P4 W_UK absorb (CTAs 12-151, up to 4 tiles of 16 of the heads x 512 outputs, one warp each, ``mma.sync`` m16n8k16
  BF16, K = 192 in order): wait for the head's 12 nope tiles, write ``q_nope_out`` [rows, heads, 512] BF16.

Flags are counters that the last CTA resets (graph replays); every spin has a 2 s deadline, then traps.

v0 leaves out (off the critical path or epilogue-only; they come with the exactness pass): the kv path (kv_a norm,
k_pe MRoPE, FP8 KV row store), q_pe MRoPE, the stock MXFP8 rounding rules, the indexer outputs of full layers. Its numerics are its own, checked against a torch model of the same
math (``benchmark/bench_glm5_4_front.py``).

Weights are repacked once at load (``pack_front_weights``): per CTA one blob of MMA-fragment-ordered tiles, so every
lane reads its A fragment with one 16-byte shared load. The K order inside each 32-block is permuted (both operands
alike) so a lane's B fragment is 8 contiguous bytes of the activation row.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64

from ..primitives import ptx_core as core
from ..primitives import ptx_sys as sys_ops

H = 6144
QA = 2048
KVA = 512
ROPE = 64
NA = QA + KVA + ROPE  # 2624 fused q_a / kv_a outputs (replicated per rank)
NOPE = 192
QKH = NOPE + ROPE  # 256 q_b outputs per head
KVL = 512
TILE = 16
KB1 = H // 32  # 192 K blocks of qkv_a
KB3 = QA // 32  # 64 K blocks of q_b
NT1 = NA // TILE  # 164
NT1_QA = QA // TILE  # 128
NT3_HEAD = QKH // TILE  # 16
NOPE_TILES = NOPE // TILE  # 12
NT4_HEAD = KVL // TILE  # 32
KS4 = NOPE // 16  # 12 K steps of the absorb
GRID = 152
SPLIT = 12  # CTAs [0, SPLIT) take two kv tiles of qkv_a and nothing else
WORKERS = GRID - SPLIT  # 140
WARPS = 8
THREADS = 32 * WARPS
W1_BYTES = TILE * H + KB1 * TILE  # 98304 fragments + 3072 scales
W3_BYTES = TILE * QA + KB3 * TILE  # 32768 + 1024
W4_BYTES = TILE * NOPE * 2  # 6144
W3_OFF = W1_BYTES
W4_OFF = W1_BYTES + 2 * W3_BYTES
BLOB = max(2 * W1_BYTES, W4_OFF + 4 * W4_BYTES)  # 202752
C_QA, C_KV, C_DONE = 0, 1, 2
C_HEAD = 4
MAX_HEADS = 16
C_ROPE = C_HEAD + MAX_HEADS  # per head: q_b rope tiles done (4)
C_KVW = C_ROPE + MAX_HEADS  # CTAs [0, SPLIT) done with their KV rows and q_pe heads
N_COUNTERS = C_KVW + 1
# Flag handoff to the back unit (handoff=True): u32 words at counters[HAND_OFF:] in back_attn's layout
# (``back_attn.HAND_WORDS``): per head, one count per finished absorb tile (32) and one for its q_pe (1); word 64
# counts the split CTAs (KV rows written). Each CTA adds its counts after its exit fence (release pattern). The front
# never resets them: the back's last CTA does.
HAND_OFF = 64
HAND_KV = 64
HAND_HEAD_TARGET = 32 + 1  # NT4_HEAD absorb tiles + the q_pe head
HAND_KV_TARGET = 12  # SPLIT
COUNTER_WORDS = HAND_OFF + 66
# stamps (u64): 0 CTA0 entry, 1 CTA0 after the dependency wait, 2 q_a ready (CTA SPLIT), 3 its head ready
# (CTA SPLIT warp 0), 4 last CTA done
N_STAMPS = 16  # 5: the bench's stand-in end; 6-15: phase marks of CTA SPLIT (mark())
DEADLINE_NS = 2_000_000_000
CHUNK = 6  # qkv_a K blocks whose A fragments are loaded together

assert KB1 % WARPS == 0 and KB3 % WARPS == 0
assert HAND_HEAD_TARGET == NT4_HEAD + 1 and HAND_KV_TARGET == SPLIT
assert SPLIT + NT1_QA + (NT1 - NT1_QA - 2 * SPLIT) == GRID
KV_TILE_CTAS = SPLIT + (NT1 - NT1_QA - 2 * SPLIT)  # CTAs that count C_KV (24)
ROPE_TILES = NT3_HEAD - NOPE_TILES  # 4


def layout(heads: int):
    """(q_b tiles, absorb tiles) of one rank with ``heads`` heads; both must fit 2 / 4 per worker CTA."""
    nt3 = heads * NT3_HEAD
    nt4 = heads * NT4_HEAD
    if heads > MAX_HEADS or nt3 > 2 * WORKERS or nt4 > 4 * WORKERS:
        raise ValueError(f"heads={heads}: does not fit the worker CTAs")
    return nt3, nt4


def ld_cg_v2_u32(addr):
    code = "ld.global.cg.v2.u32 {$0,$1}, [$2];"
    return sys_ops._emit(code, "=r,=r,l", (Int64(addr),), (Uint32, Uint32), True, None, None)


def pow2_bits(e):
    """FP32 2^(e - 127) for a biased exponent 1 <= e <= 254 (Int32)."""
    return core.bits_f32(Uint32(e << Int32(23)))


@cute.jit
def bf16r(v):
    """FP32 -> BF16 (RN) -> FP32."""
    return core.bf16_to_f32(core.cvt_rn_bf16_f32(v))


def rope_pair(x0, x1, c, s):
    """Stock glm_loop_decode_prep rotate_pair in BF16 arithmetic: (hfma(c, x0, -hmul(s, x1)), hfma(s, x0, hmul(c, x1)));
    the FP32 FMA + one BF16 rounding may differ from __hfma by a double rounding (rare 1 ulp)."""
    t = bf16r(s * x1)
    u = bf16r(c * x1)
    return bf16r(core.fma_rn(c, x0, Float32(0.0) - t)), bf16r(core.fma_rn(s, x0, u))


def rope_cs(positions: Int64, pstride: Int32, cos_sin: Int64, axis_bits: Int64, r: Int32, lane: Int32):
    """cos / sin (FP32 of the BF16 cache) of pair ``lane`` for row ``r``: MRoPE axis from ``axis_bits``."""
    axis = (axis_bits >> Int64(lane * Int32(2))) & Int64(3)
    pos = core.ld_global_s64(positions + (axis * Int64(pstride) + Int64(r)) * Int64(8))
    cs = cos_sin + (pos * Int64(ROPE) + Int64(lane)) * Int64(2)
    return core.bf16_to_f32(core.ld_global_u16(cs)), core.bf16_to_f32(core.ld_global_u16(cs + Int64(ROPE)))


@cute.jit
def spin_until(addr: Int64, target: Int32):
    """Acquire-load ``addr`` until it reaches ``target`` (u32); trap after DEADLINE_NS."""
    v = sys_ops.ld_acquire_gpu_u32(addr)
    t0 = sys_ops.globaltimer()
    while v < Uint32(target):
        if sys_ops.globaltimer() - t0 > Uint64(DEADLINE_NS):
            sys_ops.trap()
        v = sys_ops.ld_acquire_gpu_u32(addr)


class Front:
    def __init__(self, *, heads: int = 16, max_rows: int = 8, eps: float = 1e-5, use_pdl: bool = True,
                 handoff: bool = False):
        if max_rows not in (8, 16):
            raise ValueError("max_rows: 8 or 16")
        self.heads = heads
        self.nt3, self.nt4 = layout(heads)
        self.nb = max_rows // 8
        self.eps = eps
        self.use_pdl = use_pdl
        self.handoff = handoff

    @cute.jit
    def __call__(
        self,
        blob: Int64,  # u8 [GRID, BLOB] (pack_front_weights)
        x: Int64,  # e4m3 [rows, H]: the hop's normalized MXFP8 hidden
        x_sf: Int64,  # u8 [KB1 / 4, 512]: its ue8m0 scales in the swizzled 128 x 4 atoms (rows <= 128)
        gamma: Int64,  # bf16 [QA]: q_a_layernorm.weight
        qa_out: Int64,  # bf16 [rows, NA] scratch (q_a | kv_a | k_pe)
        qb_out: Int64,  # bf16 [rows, heads * QKH] scratch
        q_out: Int64,  # bf16 [rows, heads, KVL]: W_UK-absorbed q_nope
        counters: Int64,  # u32 [N_COUNTERS], zero before the first launch
        stamps: Int64,  # u64 [N_STAMPS]
        rows: Int32,
        gamma_kv: Int64,  # bf16 [KVA]: kv_a_layernorm.weight
        kv_buf: Int64,  # u8 [slots, kv_stride]: this layer's KV rows (512 e4m3 latent + 64 e4m3 rope)
        kv_stride: Int32,  # bytes
        loc: Int64,  # int64 [rows]: KV row id of each row (skip_loc: not written)
        skip_loc: Int64,
        positions: Int64,  # int64 [3, pstride]: MRoPE (t, h, w) positions
        pstride: Int32,
        cos_sin: Int64,  # bf16 [max_pos, 64]: cos of pair j at j, sin at 32 + j
        axis_bits: Int64,  # 2 bits per pair: its MRoPE axis
        q_rope: Int64,  # bf16 [rows, heads, ROPE]: rotated q_pe
        stream: cuda.CUstream,
    ):
        self.kernel(blob, x, x_sf, gamma, qa_out, qb_out, q_out, counters, stamps, rows, gamma_kv, kv_buf, kv_stride,
                    loc, skip_loc, positions, pstride, cos_sin, axis_bits, q_rope).launch(
            grid=[GRID, 1, 1],
            block=[THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
            max_number_threads=[THREADS, 1, 1],
            min_blocks_per_mp=1,
        )

    def stage_acc(self, scratch_s, acc, warp, lane):
        """This warp's C fragments of one tile into the cross-warp scratch (no control flow: called inline)."""
        NB = self.nb
        for nb in range(NB):
            addr = scratch_s + ((warp * Int32(NB) + Int32(nb)) * Int32(32) + lane) * Int32(16)
            core.st_shared_v4(addr, [core.f32_bits(acc[nb][i]) for i in range(4)])

    @cute.jit
    def reduce_store(self, scratch_s: Int32, tid: Int32, out: Int64, out_stride: Int32, col0: Int32, rows: Int32):
        """Fixed-order sum of the 8 warps' staged C fragments of one 16-feature tile, BF16 to ``out[n, col0 + f]``."""
        NB = self.nb
        core.sync_threads()
        if tid < Int32(32 * NB):
            nbd = tid // Int32(32)
            ln = tid % Int32(32)
            s = [Float32(0.0) for _ in range(4)]
            for w in cutlass.range_constexpr(WARPS):
                v = core.ld_shared_v4(scratch_s + ((Int32(w * NB) + nbd) * Int32(32) + ln) * Int32(16))
                for i in cutlass.range_constexpr(4):
                    s[i] = s[i] + core.bits_f32(v[i])
            g = ln // Int32(4)
            q = ln % Int32(4)
            n0 = nbd * Int32(8) + q * Int32(2)
            for i in cutlass.range_constexpr(4):
                n = n0 + Int32(i % 2)
                f = col0 + g + Int32(8 * (i // 2))
                if n < rows:
                    off = (Int64(n) * Int64(out_stride) + Int64(f)) * Int64(2)
                    core.st_global_b16(out + off, core.cvt_rn_bf16_f32(s[i]))
        core.sync_threads()

    @cute.jit
    def mark(self, cta: Int32, tid: Int32, stamps: Int64, k: Int32):
        """Phase mark of CTA SPLIT's thread 0 (globaltimer into stamps[k])."""
        if (cta == Int32(SPLIT)) & (tid == Int32(0)):
            core.st_global_u64(stamps + Int64(k) * Int64(8), sys_ops.globaltimer())

    @cute.jit
    def count(self, tid: Int32, counters: Int64, word: Int32):
        """Count this CTA's finished tile in ``counters[word]`` (release, after the whole CTA's stores)."""
        core.sync_threads()
        if tid == Int32(0):
            sys_ops.red_add_release_gpu_u32(counters + Int64(word) * Int64(4), Uint32(1))

    @cute.kernel
    def kernel(
        self,
        blob: Int64,
        x: Int64,
        x_sf: Int64,
        gamma: Int64,
        qa_out: Int64,
        qb_out: Int64,
        q_out: Int64,
        counters: Int64,
        stamps: Int64,
        rows: Int32,
        gamma_kv: Int64,
        kv_buf: Int64,
        kv_stride: Int32,
        loc: Int64,
        skip_loc: Int64,
        positions: Int64,
        pstride: Int32,
        cos_sin: Int64,
        axis_bits: Int64,
        q_rope: Int64,
    ):
        NB = self.nb
        QB = self.heads * QKH
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        tid = Int32(t)
        cta = Int32(b)
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        g = lane // Int32(4)
        q = lane % Int32(4)

        smem = cutlass.utils.SmemAllocator()
        wbuf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout(BLOB), byte_alignment=128)
        scratch = smem.allocate_tensor(Float32, cute.make_layout(WARPS * NB * 32 * 4), byte_alignment=16)
        ss_buf = smem.allocate_tensor(Float32, cute.make_layout(WARPS * 16), byte_alignment=16)
        mbar = smem.allocate_array(Int64, 4)
        w_s = core.shared_address(wbuf.iterator)
        scratch_s = core.shared_address(scratch.iterator)
        ss_s = core.shared_address(ss_buf.iterator)
        bar = core.shared_address(mbar)

        is_worker = cta >= Int32(SPLIT)
        j = cta - Int32(SPLIT)
        n1 = Int32(1)
        tile1 = Int32(0)
        if cta < Int32(SPLIT):
            n1 = Int32(2)
            tile1 = Int32(NT1_QA) + cta * Int32(2)
        elif cta < Int32(SPLIT + NT1_QA):
            tile1 = j
        else:
            tile1 = Int32(NT1_QA + 2 * SPLIT) + (j - Int32(NT1_QA))
        n3 = Int32(0)
        n4 = Int32(0)
        if is_worker:
            for k in cutlass.range_constexpr(2):
                if j + Int32(k * WORKERS) < Int32(self.nt3):
                    n3 = n3 + Int32(1)
            for k in cutlass.range_constexpr(4):
                if j + Int32(k * WORKERS) < Int32(self.nt4):
                    n4 = n4 + Int32(1)

        # constant weights: bulk copies issued before the dependency wait
        if tid == Int32(0):
            if cta == Int32(0):
                core.st_global_u64(stamps + Int64(0), sys_ops.globaltimer())
            for i in cutlass.range_constexpr(3):
                core.mbarrier_init(bar + Int32(8 * i), 1)
            core.fence_mbarrier_init_release_cluster()
            src = blob + Int64(cta) * Int64(BLOB)
            nbytes1 = n1 * Int32(W1_BYTES)
            core.mbarrier_arrive_expect_tx(bar, nbytes1)
            core.bulk_copy_g2s(w_s, src, nbytes1, bar)
            nbytes3 = n3 * Int32(W3_BYTES)
            core.mbarrier_arrive_expect_tx(bar + Int32(8), nbytes3)
            if n3 > Int32(0):
                core.bulk_copy_g2s(w_s + Int32(W3_OFF), src + Int64(W3_OFF), nbytes3, bar + Int32(8))
            nbytes4 = n4 * Int32(W4_BYTES)
            core.mbarrier_arrive_expect_tx(bar + Int32(16), nbytes4)
            if n4 > Int32(0):
                core.bulk_copy_g2s(w_s + Int32(W4_OFF), src + Int64(W4_OFF), nbytes4, bar + Int32(16))
        core.sync_threads()
        # every CTA is resident once all have passed this point: only then may a dependent grid launch
        core.pdl_launch_dependents()
        if cutlass.const_expr(self.use_pdl):
            core.pdl_wait()
        if (tid == Int32(0)) & (cta == Int32(0)):
            core.st_global_u64(stamps + Int64(8), sys_ops.globaltimer())

        # ---------------- P1: qkv_a tiles ----------------
        # Every global load of a phase is issued before its first use (the asm loads are volatile: interleaving them
        # with their uses would serialize one L2 round trip per K block).
        KW1 = KB1 // WARPS
        kb0 = warp * Int32(KW1)
        sxw = []
        for nb in cutlass.range_constexpr(NB):
            cols = []
            for c in cutlass.range_constexpr(2):
                n = Int32(nb * 8 + c) + q * Int32(2)
                r = cutlass.min(n, rows - Int32(1))
                words = []
                for w4 in cutlass.range_constexpr(KW1 // 4):
                    # swizzled ue8m0 atoms (the hop's MXFP8 output): K tile of 128 -> 512 B, row r at
                    # (r % 32) * 16 + (r // 32) * 4, its 4 K blocks contiguous
                    kt = warp * Int32(KW1 // 4) + Int32(w4)
                    off = kt * Int32(512) + (r % Int32(32)) * Int32(16) + (r // Int32(32)) * Int32(4)
                    words.append(sys_ops.ld_cg_u32(x_sf + Int64(off)))
                cols.append(words)
            sxw.append(cols)
        xf = []
        for nb in cutlass.range_constexpr(NB):
            r = cutlass.min(Int32(nb * 8) + g, rows - Int32(1))
            xrow = x + Int64(r) * Int64(H) + Int64(q) * Int64(8) + Int64(kb0) * Int64(32)
            xf.append([ld_cg_v2_u32(xrow + Int64(kk * 32)) for kk in range(KW1)])
        core.mbarrier_wait_parity(bar, 0)
        self.mark(cta, tid, stamps, Int32(6))
        for i in cutlass.range_constexpr(2):
            if Int32(i) < n1:
                wb = w_s + Int32(i * W1_BYTES)
                acc = [[Float32(0.0) for _ in range(4)] for _ in range(NB)]
                for ch in cutlass.range_constexpr(KW1 // CHUNK):
                    af = []
                    sf = []
                    for u in cutlass.range_constexpr(CHUNK):
                        kb = kb0 + Int32(ch * CHUNK + u)
                        af.append(core.ld_shared_v4(wb + (kb * Int32(32) + lane) * Int32(16)))
                        sf.append(Int32(core.ld_shared_u16(wb + Int32(TILE * H) + kb * Int32(16) + g * Int32(2))))
                    for u in cutlass.range_constexpr(CHUNK):
                        kk = ch * CHUNK + u
                        ew = [sf[u] & Int32(0xFF), (sf[u] >> Int32(8)) & Int32(0xFF)]
                        for nb in cutlass.range_constexpr(NB):
                            zero = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
                            cm = core.mma_m16n8k32_e4m3(af[u], xf[nb][kk], zero)
                            for e in cutlass.range_constexpr(4):
                                word = sxw[nb][e % 2][kk // 4]
                                ex = Int32(word >> Uint32(8 * (kk % 4))) & Int32(0xFF)
                                s = pow2_bits(ew[e // 2] + ex - Int32(127))
                                acc[nb][e] = core.fma_rn(cm[e], s, acc[nb][e])
                self.mark(cta, tid, stamps, Int32(7))
                self.stage_acc(scratch_s, acc, warp, lane)
                self.reduce_store(scratch_s, tid, qa_out, Int32(NA), (tile1 + Int32(i)) * Int32(TILE), rows)
                self.mark(cta, tid, stamps, Int32(8))
        if cta < Int32(SPLIT):
            self.count(tid, counters, Int32(C_KV))
        elif cta < Int32(SPLIT + NT1_QA):
            self.count(tid, counters, Int32(C_QA))
        else:
            self.count(tid, counters, Int32(C_KV))
        self.mark(cta, tid, stamps, Int32(9))

        if is_worker:
            # ---------------- P3: q_a norm + MXFP8 + q_b tiles ----------------
            KW3 = KB3 // WARPS
            kb3 = warp * Int32(KW3)
            # constant: gamma of this lane's K slots, and the q_b A fragments / scales of the first tile
            gaddr = gamma + (Int64(kb3) * Int64(32) + Int64(q) * Int64(8)) * Int64(2)
            gvs = [core.ld_global_nc_v4(gaddr + Int64(kk * 64)) for kk in range(KW3)]
            if tid == Int32(0):
                spin_until(counters + Int64(4 * C_QA), Int32(NT1_QA))
                if cta == Int32(SPLIT):
                    core.st_global_u64(stamps + Int64(16), sys_ops.globaltimer())
            core.sync_threads()
            xs = []
            for nb in cutlass.range_constexpr(NB):
                r = cutlass.min(Int32(nb * 8) + g, rows - Int32(1))
                base = qa_out + (Int64(r) * Int64(NA) + Int64(q) * Int64(8) + Int64(kb3) * Int64(32)) * Int64(2)
                xs.append([sys_ops.ld_cg_v4_u32(base + Int64(kk * 64)) for kk in range(KW3)])
            for nb in cutlass.range_constexpr(NB):
                acc_ss = Float32(0.0)
                for kk in cutlass.range_constexpr(KW3):
                    for w in cutlass.range_constexpr(4):
                        f0, f1 = core.bf16x2_to_f32x2(xs[nb][kk][w])
                        acc_ss = core.fma_rn(f0, f0, acc_ss)
                        acc_ss = core.fma_rn(f1, f1, acc_ss)
                acc_ss = acc_ss + cute.arch.shuffle_sync_bfly(acc_ss, 1)
                acc_ss = acc_ss + cute.arch.shuffle_sync_bfly(acc_ss, 2)
                if q == Int32(0):
                    core.st_shared_f32(ss_s + (warp * Int32(16) + Int32(nb * 8) + g) * Int32(4), acc_ss)
            core.sync_threads()
            self.mark(cta, tid, stamps, Int32(10))
            rstd = []
            for nb in cutlass.range_constexpr(NB):
                tot = Float32(0.0)
                for w in cutlass.range_constexpr(WARPS):
                    tot = tot + core.ld_shared_f32(ss_s + (Int32(w * 16 + nb * 8) + g) * Int32(4))
                rstd.append(core.rsqrt_approx(tot * Float32(1.0 / QA) + Float32(self.eps)))
            bq = []
            exq = []
            for nb in cutlass.range_constexpr(NB):
                bl = []
                el = []
                for kk in cutlass.range_constexpr(KW3):
                    y = []
                    for w in cutlass.range_constexpr(4):
                        f0, f1 = core.bf16x2_to_f32x2(xs[nb][kk][w])
                        g0, g1 = core.bf16x2_to_f32x2(gvs[kk][w])
                        y.append(bf16r((f0 * g0) * rstd[nb]))
                        y.append(bf16r((f1 * g1) * rstd[nb]))
                    amax = core.abs_f32(y[0])
                    for e in cutlass.range_constexpr(1, 8):
                        amax = core.max_f32(amax, core.abs_f32(y[e]))
                    amax = core.max_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1))
                    amax = core.max_f32(amax, cute.arch.shuffle_sync_bfly(amax, 2))
                    # ue8m0 = ceil(log2(amax / 448)) + 127, at least 1
                    tb = Int32(core.f32_bits(amax * Float32(1.0 / 448.0)))
                    eb = (tb >> Int32(23)) & Int32(0xFF)
                    if (tb & Int32(0x7FFFFF)) != Int32(0):
                        eb = eb + Int32(1)
                    eb = cutlass.max(eb, Int32(1))
                    inv = pow2_bits(Int32(254) - eb)
                    p = []
                    for e in cutlass.range_constexpr(4):
                        p.append(Uint32(core.cvt_rn_satfinite_e4m3x2_f32(y[2 * e] * inv, y[2 * e + 1] * inv)))
                    bl.append((p[0] | (p[1] << Uint32(16)), p[2] | (p[3] << Uint32(16))))
                    el.append(eb)
                bq.append(bl)
                exq.append(el)
            # the C columns of this lane are rows 2q, 2q+1 of each N block: fetch their exponents
            exc = []
            for nb in cutlass.range_constexpr(NB):
                pair = []
                for c in cutlass.range_constexpr(2):
                    srcl = (q * Int32(2) + Int32(c)) * Int32(4)
                    pair.append([cute.arch.shuffle_sync(exq[nb][kk], srcl) for kk in range(KW3)])
                exc.append(pair)
            core.mbarrier_wait_parity(bar + Int32(8), 0)
            self.mark(cta, tid, stamps, Int32(11))
            # both q_b tiles of the CTA in one K pass (the second tile's MMAs run on whatever its slot holds when the
            # CTA has one tile, and are discarded): every nope tile is done in the first round, so no head waits
            # for a CTA's second tile
            acc2 = [[[Float32(0.0) for _ in range(4)] for _ in range(NB)] for _ in range(2)]
            for i in cutlass.range_constexpr(2):
                wb = w_s + Int32(W3_OFF + i * W3_BYTES)
                af = []
                sf = []
                for kk in cutlass.range_constexpr(KW3):
                    kb = kb3 + Int32(kk)
                    af.append(core.ld_shared_v4(wb + (kb * Int32(32) + lane) * Int32(16)))
                    sf.append(Int32(core.ld_shared_u16(wb + Int32(TILE * QA) + kb * Int32(16) + g * Int32(2))))
                for kk in cutlass.range_constexpr(KW3):
                    ew = [sf[kk] & Int32(0xFF), (sf[kk] >> Int32(8)) & Int32(0xFF)]
                    for nb in cutlass.range_constexpr(NB):
                        zero = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
                        cm = core.mma_m16n8k32_e4m3(af[kk], bq[nb][kk], zero)
                        for e in cutlass.range_constexpr(4):
                            s = pow2_bits(ew[e // 2] + exc[nb][e % 2][kk] - Int32(127))
                            acc2[i][nb][e] = core.fma_rn(cm[e], s, acc2[i][nb][e])
            self.mark(cta, tid, stamps, Int32(12))
            for i in cutlass.range_constexpr(2):
                if Int32(i) < n3:
                    tile = j + Int32(i * WORKERS)
                    self.stage_acc(scratch_s, acc2[i], warp, lane)
                    self.reduce_store(scratch_s, tid, qb_out, Int32(QB), tile * Int32(TILE), rows)
                    if (tile % Int32(NT3_HEAD)) < Int32(NOPE_TILES):
                        self.count(tid, counters, Int32(C_HEAD) + tile // Int32(NT3_HEAD))
                    else:
                        self.count(tid, counters, Int32(C_ROPE) + tile // Int32(NT3_HEAD))
                    self.mark(cta, tid, stamps, Int32(13))

            # ---------------- P4: W_UK absorb, one warp per tile ----------------
            self.mark(cta, tid, stamps, Int32(14))
            core.mbarrier_wait_parity(bar + Int32(16), 0)
            if warp < n4:
                t4 = j + warp * Int32(WORKERS)
                head = t4 // Int32(NT4_HEAD)
                jj = t4 % Int32(NT4_HEAD)
                wb = w_s + Int32(W4_OFF) + warp * Int32(W4_BYTES)
                a4 = [core.ld_shared_v4(wb + (Int32(ks * 32) + lane) * Int32(16)) for ks in range(KS4)]
                spin_until(counters + (Int64(C_HEAD) + Int64(head)) * Int64(4), Int32(NOPE_TILES))
                if (cta == Int32(SPLIT)) & (tid == Int32(0)):
                    core.st_global_u64(stamps + Int64(24), sys_ops.globaltimer())
                bv = []
                for nb in cutlass.range_constexpr(NB):
                    r = cutlass.min(Int32(nb * 8) + g, rows - Int32(1))
                    base = qb_out + (Int64(r) * Int64(QB) + Int64(head) * Int64(QKH) + Int64(q) * Int64(4)) * Int64(2)
                    bv.append([ld_cg_v2_u32(base + Int64(ks * 32)) for ks in range(KS4)])
                for nb in cutlass.range_constexpr(NB):
                    cacc = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
                    for ks in cutlass.range_constexpr(KS4):
                        cacc = core.mma_m16n8k16_bf16(a4[ks], bv[nb][ks], cacc)
                    n0 = Int32(nb * 8) + q * Int32(2)
                    for e in cutlass.range_constexpr(4):
                        n = n0 + Int32(e % 2)
                        f = jj * Int32(TILE) + g + Int32(8 * (e // 2))
                        if n < rows:
                            qoff = (Int64(n) * Int64(self.heads * KVL) + Int64(head) * Int64(KVL) + Int64(f)) * Int64(2)
                            core.st_global_b16(q_out + qoff, core.cvt_rn_bf16_f32(cacc[e]))

        else:
            # ---------------- P2 (CTAs [0, SPLIT)): KV row + q_pe MRoPE, as stock glm_loop_decode_prep ----------------
            p2_gk = []
            for h2 in cutlass.range_constexpr(2):
                p2_gk.append(core.ld_global_nc_v4(gamma_kv + (Int64(lane) * Int64(16) + Int64(h2 * 8)) * Int64(2)))
            if tid == Int32(0):
                spin_until(counters + Int64(4 * C_KV), Int32(KV_TILE_CTAS))
            core.sync_threads()
            for k in cutlass.range_constexpr((16 + SPLIT - 1) // SPLIT):
                r = cta + Int32(k * SPLIT)
                if (r < rows) & (warp == Int32(0)):
                    p2_row = qa_out + Int64(r) * Int64(NA * 2)
                    p2_xv = [sys_ops.ld_cg_v4_u32(p2_row + (Int64(QA) + Int64(lane) * Int64(16) + Int64(h2 * 8)) * Int64(2))
                          for h2 in range(2)]
                    p2_kp = core.ld_global_u32(p2_row + (Int64(QA + KVA) + Int64(lane) * Int64(2)) * Int64(2))
                    p2_c, p2_s = rope_cs(positions, pstride, cos_sin, axis_bits, r, lane)
                    p2_loc = core.ld_global_s64(loc + Int64(r) * Int64(8))
                    p2_kx = []
                    for h2 in cutlass.range_constexpr(2):
                        for w in cutlass.range_constexpr(4):
                            p2_f0, p2_f1 = core.bf16x2_to_f32x2(p2_xv[h2][w])
                            p2_kx.append(p2_f0)
                            p2_kx.append(p2_f1)
                    p2_ss = Float32(0.0)
                    for e in cutlass.range_constexpr(16):
                        p2_ss = core.fma_rn(p2_kx[e], p2_kx[e], p2_ss)
                    for o in cutlass.range_constexpr(5):
                        p2_ss = p2_ss + cute.arch.shuffle_sync_bfly(p2_ss, 1 << o)
                    p2_rs = core.rsqrt_approx(p2_ss * Float32(1.0 / KVA) + Float32(self.eps))
                    p2_words = []
                    for h2 in cutlass.range_constexpr(2):
                        for w in cutlass.range_constexpr(2):
                            p2_bb = []
                            for u in cutlass.range_constexpr(2):
                                p2_g0, p2_g1 = core.bf16x2_to_f32x2(p2_gk[h2][2 * w + u])
                                p2_x0 = p2_kx[h2 * 8 + (2 * w + u) * 2]
                                p2_x1 = p2_kx[h2 * 8 + (2 * w + u) * 2 + 1]
                                p2_bb.append(Uint32(core.cvt_rn_satfinite_e4m3x2_f32(bf16r((p2_x0 * p2_g0) * p2_rs),
                                                                                  bf16r((p2_x1 * p2_g1) * p2_rs))))
                            p2_words.append(p2_bb[0] | (p2_bb[1] << Uint32(16)))
                    p2_k0, p2_k1 = core.bf16x2_to_f32x2(p2_kp)
                    p2_o0, p2_o1 = rope_pair(p2_k0, p2_k1, p2_c, p2_s)
                    if p2_loc != skip_loc:
                        p2_dst = kv_buf + p2_loc * Int64(kv_stride)
                        core.st_global_v4(p2_dst + Int64(lane) * Int64(16), p2_words)
                        core.st_global_b16(p2_dst + Int64(KVA) + Int64(lane) * Int64(2),
                                           core.cvt_rn_satfinite_e4m3x2_f32(p2_o0, p2_o1))
            for k in cutlass.range_constexpr((MAX_HEADS + SPLIT - 1) // SPLIT):
                p2_h = cta + Int32(k * SPLIT)
                if p2_h < Int32(self.heads):
                    if tid == Int32(0):
                        spin_until(counters + (Int64(C_ROPE) + Int64(p2_h)) * Int64(4), Int32(ROPE_TILES))
                    core.sync_threads()
                    for nb in cutlass.range_constexpr(NB):
                        r = warp + Int32(nb * 8)
                        if r < rows:
                            p2_qsrc = qb_out + (Int64(r) * Int64(QB) + Int64(p2_h) * Int64(QKH) + Int64(NOPE)
                                            + Int64(lane) * Int64(2)) * Int64(2)
                            p2_qv = sys_ops.ld_cg_u32(p2_qsrc)
                            p2_c, p2_s = rope_cs(positions, pstride, cos_sin, axis_bits, r, lane)
                            p2_x0, p2_x1 = core.bf16x2_to_f32x2(p2_qv)
                            p2_o0, p2_o1 = rope_pair(p2_x0, p2_x1, p2_c, p2_s)
                            p2_dq = q_rope + ((Int64(r) * Int64(self.heads) + Int64(p2_h)) * Int64(ROPE)
                                           + Int64(lane) * Int64(2)) * Int64(2)
                            core.st_global_u32(p2_dq, core.cvt_rn_bf16x2_f32(p2_o0, p2_o1))
            if (cta == Int32(0)) & (tid == Int32(0)):
                core.st_global_u64(stamps + Int64(15 * 8), sys_ops.globaltimer())
            self.count(tid, counters, Int32(C_KVW))

        # ---------------- done: the last CTA resets the flags for the next launch ----------------
        core.sync_threads()
        if tid == Int32(0):
            sys_ops.fence_acq_rel_gpu()
            if cutlass.const_expr(self.handoff):
                # Handoff counts ride on this CTA's one exit fence (fence + relaxed RMW = release): its absorb tiles'
                # heads (workers) or its KV rows + q_pe heads (split CTAs). Per-warp / per-phase release adds cost
                # an extra gpu fence each (+0.5 us on the front's tail, k44).
                if is_worker:
                    for k in cutlass.range_constexpr(4):
                        if Int32(k) < n4:
                            hh = (j + Int32(k * WORKERS)) // Int32(NT4_HEAD)
                            sys_ops.atom_add_u32(counters + (Int64(HAND_OFF) + Int64(hh)) * Int64(4), Uint32(1))
                else:
                    sys_ops.atom_add_u32(counters + Int64(4 * (HAND_OFF + HAND_KV)), Uint32(1))
                    for k in cutlass.range_constexpr((MAX_HEADS + SPLIT - 1) // SPLIT):
                        if cta + Int32(k * SPLIT) < Int32(self.heads):
                            sys_ops.atom_add_u32(
                                counters + (Int64(HAND_OFF) + Int64(cta + Int32(k * SPLIT))) * Int64(4), Uint32(1))
            prev = sys_ops.atom_add_acq_rel_gpu_u32(counters + Int64(4 * C_DONE), Uint32(1))
            if prev == Uint32(GRID - 1):
                for w in cutlass.range_constexpr(N_COUNTERS):
                    sys_ops.st_relaxed_gpu_u32(counters + Int64(4 * w), Uint32(0))
                core.st_global_u64(stamps + Int64(32), sys_ops.globaltimer())


# ----------------------------------------------------------------------------------------------------------------
# Host-side repacking (torch), once per layer at load


def _frag_e4m3(w_tile):
    """[16, K] uint8 -> m16n8k32 A fragments [K/32, 32 lanes, 16 B] with the kernel's K permutation."""
    kb = w_tile.shape[1] // 32
    v = w_tile.reshape(2, 8, kb, 4, 2, 4)  # half, g, kb, q, part, byte
    return v.permute(2, 1, 3, 4, 0, 5).reshape(-1)


def _frag_scales(s_tile):
    """[16, KB] uint8 -> [KB, 8, 2] (rows g and g + 8 adjacent)."""
    kb = s_tile.shape[1]
    return s_tile.reshape(2, 8, kb).permute(2, 1, 0).reshape(-1)


def _frag_bf16(wt):
    """[16, K] bf16 (output feature x contraction) -> m16n8k16 A fragments [K/16, 32 lanes, 8 bf16]."""
    ks = wt.shape[1] // 16
    v = wt.reshape(2, 8, ks, 4, 2, 2)  # half, g, ks, q, part, elem
    return v.permute(2, 1, 3, 4, 0, 5).reshape(-1)


def pack_front_weights(w1, s1, w3, s3, w_kc):
    """Per-CTA weight blobs [GRID, BLOB] uint8.

    w1 uint8 [NA, H] (fused q_a | kv_a | k_pe, e4m3 bits), s1 uint8 [NA, KB1] (ue8m0); w3 uint8 [heads * QKH, QA],
    s3 uint8 [heads * QKH, KB3]; w_kc bf16 [heads, NOPE, KVL] (q_nope @ w_kc[h])."""
    import torch

    heads = w_kc.shape[0]
    nt3, nt4 = layout(heads)
    out = torch.zeros(GRID, BLOB, dtype=torch.uint8, device=w1.device)

    def rows(t):
        return slice(t * TILE, (t + 1) * TILE)

    for c in range(GRID):
        if c < SPLIT:
            t1 = [NT1_QA + 2 * c, NT1_QA + 2 * c + 1]
        elif c < SPLIT + NT1_QA:
            t1 = [c - SPLIT]
        else:
            t1 = [NT1_QA + 2 * SPLIT + (c - SPLIT - NT1_QA)]
        for i, t in enumerate(t1):
            blob = torch.cat([_frag_e4m3(w1[rows(t)]), _frag_scales(s1[rows(t)])])
            out[c, i * W1_BYTES : (i + 1) * W1_BYTES] = blob
        if c < SPLIT:
            continue
        jw = c - SPLIT
        for i, t in enumerate([t for t in (jw, jw + WORKERS) if t < nt3]):
            blob = torch.cat([_frag_e4m3(w3[rows(t)]), _frag_scales(s3[rows(t)])])
            out[c, W3_OFF + i * W3_BYTES : W3_OFF + (i + 1) * W3_BYTES] = blob
        for i, t in enumerate([t for t in (jw + k * WORKERS for k in range(4)) if t < nt4]):
            h, jj = divmod(t, NT4_HEAD)
            wt = w_kc[h][:, jj * TILE : (jj + 1) * TILE].t().contiguous()  # [16, NOPE]
            out[c, W4_OFF + i * W4_BYTES : W4_OFF + (i + 1) * W4_BYTES] = _frag_bf16(wt).view(torch.uint8)
    return out
