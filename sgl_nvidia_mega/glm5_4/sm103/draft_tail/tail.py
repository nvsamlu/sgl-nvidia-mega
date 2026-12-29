# SPDX-License-Identifier: Apache-2.0
"""mtpk-1 b1: the GLM-5.4 MTP draft tail as one kernel per draft step (TP vocab-sharded LM head, one activation row).

Stock chain it replaces (draft decode / draft extend at one row):
  bf16_gemv_small_m (lm_head shard) -> multimem all-gather of the logits -> fp32 cast copy -> split argmax ->
  finalize (token, topk_p = 1, draft_tokens column, positions + 1, M-RoPE + 1).

This kernel:
  * GEMV. grid = G CTAs (one per SM), CTA ``b`` owns a contiguous range of the rank's ``n`` weight rows. Warp NC (the
    producer) streams the rows into an SMEM ring with ``cp.async.bulk`` (one 12 KB row per stage, evict_first), before
    ``griddepcontrol.wait``: the weights never depend on the previous kernel. Consumer warp ``c`` owns stages
    ``c*D .. c*D+D-1`` (one consumer per stage, so the parity waits stay exact) and rows ``c, c+NC, ...``.
    Every row is reduced EXACTLY as bf16_gemv_small_m reduces it: lane ``l`` accumulates
    ``k = s*256 + l*8 + i`` (s = 0..23, i = 0..7, in that order) with ``fma.rn.f32`` from 0, then the butterfly
    ``v += shfl.bfly(v, 16, 8, 4, 2, 1)``, then ``cvt.rn.bf16``. The logits are therefore bit-identical to stock's
    (any launch shape of bf16_gemv_small_m is bitwise the same, per its own test).
  * Sampler, per vocab row ``g`` (global index): score = the bf16 logit as fp32 (NaN -> -1e30 like stock's
    _draft_topk1 kernels, -0.0 -> +0.0, columns >= ``valid`` -> -inf);
      - argmax mode (PROB False, or a greedy row): key = ordered(score) << 32 | (2^18 - 1 - g): the largest key is the
        largest score, ties to the lowest index, as stock's split argmax (Triton argmax, tie_break_left) resolves them;
      - Gumbel mode (PROB True and a sampled row, top_k > 1 and T > 0): score = l / T + G_g, with
        G_g = -log(-log(u_g)) and u_g from Philox4x32-10(counter = (g, pos_lo, pos_hi, step), key = seed): the argmax
        over the whole vocabulary of l/T + G is an exact draw from softmax(l / T) (Gumbel-max), and it decomposes over
        vocab shards because the noise of column g depends only on g.
  * Reduction: each CTA red.max.u64 its best key into the rank's workspace word, then one atom.add.acq_rel counter;
    the last CTA reads the rank's best key, resets the workspace (self-cleaning across launches and graph replays)
    and runs the exchange.
  * Exchange (world > 1): wire word = key | tag << 18 (tag: 14 bits, 1..16383, device counter), stored into slot
    ``(slot * W + rank)`` of every rank's symmetric buffer with one ``multimem.st`` (or W unicast stores); lanes
    ``0..W-1`` poll their slot until its tag is this launch's; the warp max is the global key. 3 rotating slots.
  * Commit: token (int64), topk_p 1.0, draft_tokens[:, col], positions + 1, M-RoPE rows + 1, optional embedding row
    of the token (the next draft step's input) and optional debug bf16 logits.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32, Uint64
from cutlass.memory import SmemAllocator

from sgl_nvidia_mega.glm5_3.sm103.primitives import ptx_core as C
from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_sys as S

K = 6144
KSTEP = 256
NSTEP = K // KSTEP  # 24
ROWB = K * 2  # 12288 bytes per weight row
IDX_BITS = 18
IDX_MASK = (1 << IDX_BITS) - 1
TAG_MASK = (1 << 14) - 1
SLOTS = 3
NEG_BIG_BITS = 0xF149F2CA  # fp32 -1e30 (stock's NaN score)
NEG_INF_BITS = 0xFF800000
DEADLINE_NS = 10_000_000_000  # exchange poll deadline (ns): a peer that never arrives traps instead of hanging
# Philox4x32-10
PH_M0 = 0xD2511F53
PH_M1 = 0xCD9E8D57
PH_W0 = 0x9E3779B9
PH_W1 = 0xBB67AE85
LN2_HI = 0.693145751953125
LN2_LO = 1.42860682030941723212e-06

# workspace (int64 x 8 per rank): [0] best key (u64), [1] lo: CTA arrival count, [2] lo: tag, hi: slot, [3..] unused
WS_WORDS = 8


# ------------------------------------------------------------------------------------------------ PTX helpers
@C.ptx_op(Uint32)
def shfl_bfly_u32(v, off):
    return "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r", (Uint32(v), Int32(off))


@C.ptx_op(Int32)
def vote_all(p):
    return ("{\n\t.reg .pred p, q;\n\tsetp.ne.s32 p, $1, 0;\n\tvote.sync.all.pred q, p, 0xffffffff;\n\t"
            "selp.s32 $0, 1, 0, q;\n\t}", "=r,r", (Int32(p),))


@C.ptx_op()
def bar_sync(bid, nthreads):
    return "bar.sync $0, $1;", "r,r", (Int32(bid), Int32(nthreads))


@C.ptx_op()
def bar_warp():
    return "bar.warp.sync 0xffffffff;", "", ()


@C.ptx_op()
def red_max_u64(addr, v):
    return "red.relaxed.gpu.global.max.u64 [$0], $1;", "l,l", (Int64(addr), Uint64(v))


@C.ptx_op(Uint64)
def ld_relaxed_gpu_u64(addr):
    return "ld.relaxed.gpu.global.u64 $0, [$1];", "=l,l", (Int64(addr),)


@C.ptx_op(Uint32)
def ld_global_u32(addr):
    return "ld.global.u32 $0, [$1];", "=r,l", (Int64(addr),)


@C.ptx_op(Int64)
def ld_global_s64(addr):
    return "ld.global.s64 $0, [$1];", "=l,l", (Int64(addr),)


@C.ptx_op()
def st_global_s64(addr, v):
    return "st.global.s64 [$0], $1;", "l,l", (Int64(addr), Int64(v))


@C.ptx_op()
def st_global_u64(addr, v):
    return "st.global.u64 [$0], $1;", "l,l", (Int64(addr), Uint64(v))


@C.ptx_op()
def st_global_u32(addr, v):
    return "st.global.u32 [$0], $1;", "l,r", (Int64(addr), Uint32(v))


@C.ptx_op()
def st_global_f32(addr, v):
    return "st.global.f32 [$0], $1;", "l,f", (Int64(addr), Float32(v))


@C.ptx_op()
def st_global_b16(addr, v):
    return "st.global.b16 [$0], $1;", "l,h", (Int64(addr), Uint16(v))


@C.ptx_op()
def st_global_v4(addr, a, b, c, d):
    return "st.global.v4.u32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", (Int64(addr), Uint32(a), Uint32(b), Uint32(c),
                                                                     Uint32(d))


@C.ptx_op((Uint32, Uint32, Uint32, Uint32))
def ld_global_v4(addr):
    return "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", (Int64(addr),)


@C.ptx_op((Uint32, Uint32, Uint32, Uint32))
def ld_shared_v4(addr):
    return "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", (Int32(addr),)


@C.ptx_op()
def st_shared_u64(addr, v):
    return "st.shared.u64 [$0], $1;", "r,l", (Int32(addr), Uint64(v))


@C.ptx_op(Uint64)
def ld_shared_u64(addr):
    return "ld.shared.u64 $0, [$1];", "=l,r", (Int32(addr),)


@C.ptx_op()
def st_shared_u32(addr, v):
    return "st.shared.u32 [$0], $1;", "r,r", (Int32(addr), Uint32(v))


@C.ptx_op(Uint32)
def ld_shared_u32(addr):
    return "ld.shared.u32 $0, [$1];", "=r,r", (Int32(addr),)


@C.ptx_op()
def mc_st_b64(addr, v):
    return "multimem.st.relaxed.sys.global.b64 [$0], $1;", "l,l", (Int64(addr), Uint64(v))


@C.ptx_arith(Uint32)
def mulhi_u32(a, b):
    return "mul.hi.u32 $0, $1, $2;", "=r,r,r", (Uint32(a), Uint32(b))


@C.ptx_arith(Uint32)
def mullo_u32(a, b):
    return "mul.lo.u32 $0, $1, $2;", "=r,r,r", (Uint32(a), Uint32(b))


@C.ptx_arith(Float32)
def cvt_rn_f32_s32(a):
    return "cvt.rn.f32.s32 $0, $1;", "=f,r", (Int32(a),)


@C.ptx_arith(Float32)
def cvt_rn_f32_u32(a):
    return "cvt.rn.f32.u32 $0, $1;", "=f,r", (Uint32(a),)


@C.ptx_arith(Uint32)
def sel_u32(p, a, b):
    """p != 0 ? a : b"""
    return ("{ .reg .pred q; setp.ne.u32 q, $1, 0; selp.b32 $0, $2, $3, q; }", "=r,r,r,r",
            (Uint32(p), Uint32(a), Uint32(b)))


@C.ptx_arith(Uint64)
def max_u64(a, b):
    return "max.u64 $0, $1, $2;", "=l,l,l", (Uint64(a), Uint64(b))


@C.ptx_arith(Uint32)
def lt_s32(a, b):
    return "{ .reg .pred q; setp.lt.s32 q, $1, $2; selp.u32 $0, 1, 0, q; }", "=r,r,r", (Int32(a), Int32(b))


@C.ptx_arith(Uint32)
def gt_u32(a, b):
    return "{ .reg .pred q; setp.gt.u32 q, $1, $2; selp.u32 $0, 1, 0, q; }", "=r,r,r", (Uint32(a), Uint32(b))


@C.ptx_arith(Uint32)
def eq_u32(a, b):
    return "{ .reg .pred q; setp.eq.u32 q, $1, $2; selp.u32 $0, 1, 0, q; }", "=r,r,r", (Uint32(a), Uint32(b))


@C.ptx_arith(Uint32)
def isnan_f32(a):
    return "{ .reg .pred q; testp.notanumber.f32 q, $1; selp.u32 $0, 1, 0, q; }", "=r,f", (Float32(a),)


@C.ptx_arith(Uint32)
def gum_row(tk, tf):
    """1 if a sampled row: top_k > 1 and T > 0."""
    return ("{ .reg .pred q, r; setp.gt.s32 q, $1, 1; setp.gt.f32 r, $2, 0f00000000; and.pred q, q, r; "
            "selp.u32 $0, 1, 0, q; }", "=r,r,f", (Int32(tk), Float32(tf)))


@C.ptx_op(Uint32)
def shfl_idx0_u32(v):
    return "shfl.sync.idx.b32 $0, $1, 0, 0x1f, 0xffffffff;", "=r,r", (Uint32(v),)


@C.ptx_op(Uint32)
def shfl_idx_u32(v, src):
    return "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r", (Uint32(v), Int32(src))


# ------------------------------------------------------------------------------------------------ device functions
@cute.jit
def f32_from_bf16_bits(h: Uint32) -> Float32:
    return C.bits_f32(h << Uint32(16))


@cute.jit
def ordered_key(score: Float32, gidx: Int32, nan_to_big: cutlass.Constexpr[bool]) -> Uint64:
    """64-bit argmax key of one (score, global index): order-preserving score bits << 32 | (IDX_MASK - gidx)."""
    b = C.f32_bits(C.add_rn(score, Float32(0.0)))  # -0.0 -> +0.0
    if cutlass.const_expr(nan_to_big):
        # NaN -> -1e30, as stock's split argmax scores it
        b = sel_u32(isnan_f32(score), Uint32(NEG_BIG_BITS), b)
    neg = b >> Uint32(31)
    o = sel_u32(neg, ~b, b | Uint32(0x80000000))
    return (Uint64(o) << Uint64(32)) | Uint64(Uint32(IDX_MASK) - Uint32(gidx))


@cute.jit
def warp_max_u64(v: Uint64) -> Uint64:
    for off in cutlass.range_constexpr(5):
        sh = 16 >> off
        hi = shfl_bfly_u32(Uint32(v >> Uint64(32)), sh)
        lo = shfl_bfly_u32(Uint32(v & Uint64(0xFFFFFFFF)), sh)
        v = max_u64(v, (Uint64(hi) << Uint64(32)) | Uint64(lo))
    return v


@cute.jit
def log_acc(x: Float32) -> Float32:
    """Natural log of a positive normal fp32 to ~2 ulp: x = m * 2^e with m in [sqrt(1/2), sqrt(2)),
    log(m) = 2 atanh(s), s = (m - 1) / (m + 1), series to s^9 (|s| <= 0.1716: truncation < 3e-9 relative)."""
    b = C.f32_bits(x)
    e = Int32((b >> Uint32(23)) & Uint32(0xFF)) - Int32(127)
    mb = (b & Uint32(0x007FFFFF)) | Uint32(0x3F800000)
    big = gt_u32(mb, Uint32(0x3FB504F3))
    mb = mb - big * Uint32(0x00800000)
    e = e + Int32(big)
    m = C.bits_f32(mb)
    f = C.sub_rn(m, Float32(1.0))
    s = C.div_rn(f, C.add_rn(f, Float32(2.0)))
    z = C.mul_rn(s, s)
    p = C.fma_rn(z, Float32(1.0 / 9.0), Float32(1.0 / 7.0))
    p = C.fma_rn(z, p, Float32(1.0 / 5.0))
    p = C.fma_rn(z, p, Float32(1.0 / 3.0))
    p = C.fma_rn(z, p, Float32(1.0))
    lm = C.mul_rn(C.add_rn(s, s), p)
    ef = cvt_rn_f32_s32(e)
    return C.fma_rn(ef, Float32(LN2_HI), C.fma_rn(ef, Float32(LN2_LO), lm))


@cute.jit
def philox_u01(c0: Uint32, c1: Uint32, c2: Uint32, c3: Uint32, k0: Uint32, k1: Uint32):
    """First two 32-bit outputs of Philox4x32-10 (Random123 constants)."""
    for r in cutlass.range_constexpr(10):
        hi0 = mulhi_u32(Uint32(PH_M0), c0)
        lo0 = mullo_u32(Uint32(PH_M0), c0)
        hi1 = mulhi_u32(Uint32(PH_M1), c2)
        lo1 = mullo_u32(Uint32(PH_M1), c2)
        n0 = hi1 ^ c1 ^ k0
        n2 = hi0 ^ c3 ^ k1
        c0 = n0
        c1 = lo1
        c2 = n2
        c3 = lo0
        k0 = k0 + Uint32(PH_W0)
        k1 = k1 + Uint32(PH_W1)
    return c0, c1


@cute.jit
def log1m_acc(w: Float32) -> Float32:
    """log(1 - w) for w in (0, 1), accurate for tiny w: w < 1 - 1/sqrt(2): -2 atanh(w / (2 - w)) (|s| <= 0.1716,
    the same series as log_acc), else log_acc(1 - w)."""
    out = Float32(0.0)
    if w < Float32(0.2928932188134524):
        s = C.div_rn(w, C.sub_rn(Float32(2.0), w))
        z = C.mul_rn(s, s)
        p = C.fma_rn(z, Float32(1.0 / 9.0), Float32(1.0 / 7.0))
        p = C.fma_rn(z, p, Float32(1.0 / 5.0))
        p = C.fma_rn(z, p, Float32(1.0 / 3.0))
        p = C.fma_rn(z, p, Float32(1.0))
        out = C.neg_f32(C.mul_rn(C.add_rn(s, s), p))
    else:
        out = log_acc(C.sub_rn(Float32(1.0), w))
    return out


@cute.jit
def gumbel(gidx: Int32, pos_lo: Uint32, pos_hi: Uint32, step: Uint32, seed_lo: Uint32, seed_hi: Uint32) -> Float32:
    """G = -log(E), E = -log(1 - w) ~ Exp(1), w = hi 2^-24 + lo 2^-56 + 2^-57 uniform in (0, 1) from two Philox
    words (hi = r0 >> 8: 24 bits, exact; lo = (r0 & 0xff) << 24 | r1 >> 8: 32 bits), clamped to 1 - 2^-24. The upper
    tail of G (small E, small w) is where a deep-tail token beats a dominant one; w keeps fp32's 2^-24 relative
    resolution down to 2^-57, so that tail is not quantized (a 23-bit u = 1 - w stops at G ~ 16.6 with coarse steps:
    measured bias at max_p 0.97 over 154880 tokens, d1 11:17Z)."""
    r0, r1 = philox_u01(Uint32(gidx), pos_lo, pos_hi, step, seed_lo, seed_hi)
    hi = r0 >> Uint32(8)
    lo = ((r0 & Uint32(0xFF)) << Uint32(24)) | (r1 >> Uint32(8))
    w = C.fma_rn(cvt_rn_f32_u32(hi), Float32(5.9604644775390625e-08),
                 C.fma_rn(cvt_rn_f32_u32(lo), Float32(1.3877787807814457e-17), Float32(6.938893903907228e-18)))
    if w > Float32(0.99999994039535522):
        w = Float32(0.99999994039535522)
    e = C.neg_f32(log1m_acc(w))
    return C.neg_f32(log_acc(e))


@cute.jit
def sample_score(lf: Float32, gidx: Int32, gum: Int32, temp: Float32, pos_lo: Uint32, pos_hi: Uint32, step: Uint32,
                 seed_lo: Uint32, seed_hi: Uint32) -> Float32:
    """Gumbel score l / T + G for a sampled row (gum != 0), else the logit. NaN logits are mapped to -1e30 first."""
    lf = C.bits_f32(sel_u32(isnan_f32(lf), Uint32(NEG_BIG_BITS), C.f32_bits(lf)))
    out = lf
    if gum != Int32(0):
        out = C.add_rn(C.div_rn(lf, temp), gumbel(gidx, pos_lo, pos_hi, step, seed_lo, seed_hi))
    return out


# ------------------------------------------------------------------------------------------------ the kernel
class DraftTail:
    """One launch = one draft step's tail for ONE activation row on one TP rank.

    Constexpr config: world W (1 = no exchange), NC consumer warps, D stages per consumer, PROB (Gumbel mode compiled
    in), MCAST (multimem exchange; else unicast through the peer table), EMB (copy the token's embedding row)."""

    def __init__(self, world: int = 1, nc: int = 8, d: int = 2, prob: bool = False, mcast: bool = True,
                 emb: bool = False, opt: int = 0):
        assert 1 <= world <= 32 and 1 <= nc <= 16 and 1 <= d and nc * d <= 18
        self.world, self.nc, self.d, self.prob, self.mcast, self.emb = world, nc, d, prob, mcast, emb
        # experiment bits: 1 no compute (stream only), 2 asm spin wait, 4 grouped smem loads (8 chunks per group),
        # 8 fast release (row -> registers, release, then FMAs), 16 no tail (no reduction / exchange / commit),
        # 64 plain launch (default: programmatic dependent launch; the producer streams weights before the wait),
        # 128 no rows (the tail / exchange latency alone)
        self.opt = opt
        self.stages = nc * d
        self.smem = 1024 + self.stages * ROWB

    @cute.jit
    def __call__(self, x: Int64, w: Int64, n: Int32, gbase: Int32, valid: Int32, ws: Int64, mc: Int64, uc: Int64,
                 peers: Int64, rank: Int32, tok: Int64, topp: Int64, dtok: Int64, pos: Int64, mrope: Int64,
                 mrope_stride: Int32, embt: Int64, embo: Int64, lout: Int64, temp: Int64, topk: Int64, seed: Int64,
                 step: Int32, grid: Int32, stream: cuda.CUstream):
        self.kernel(x, w, n, gbase, valid, ws, mc, uc, peers, rank, tok, topp, dtok, pos, mrope, mrope_stride, embt,
                    embo, lout, temp, topk, seed, step, grid).launch(
            grid=[grid, 1, 1], block=[(self.nc + 1) * 32, 1, 1], min_blocks_per_mp=1, stream=stream,
            use_pdl=not (self.opt & 64))

    @cute.kernel
    def kernel(self, x: Int64, w: Int64, n: Int32, gbase: Int32, valid: Int32, ws: Int64, mc: Int64, uc: Int64,
               peers: Int64, rank: Int32, tok: Int64, topp: Int64, dtok: Int64, pos: Int64, mrope: Int64,
               mrope_stride: Int32, embt: Int64, embo: Int64, lout: Int64, temp: Int64, topk: Int64, seed: Int64,
               step: Int32, grid: Int32):
        NC = self.nc
        D = self.d
        W = self.world
        tid, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        warp = tid // 32
        lane = tid % 32
        sm = SmemAllocator().allocate_tensor(Uint8, cute.make_layout(self.smem), 1024)
        base = Int32(sm.iterator.toint())
        full = base
        empty = base + 8 * 32
        keys = base + 16 * 32  # NC u64 slots
        flag = base + 16 * 32 + 8 * 16  # u32: last-CTA flag; +8: token (u64)
        ring = base + 1024
        if tid == 0:
            for s in cutlass.range_constexpr(self.stages):
                C.mbarrier_init(full + 8 * s, 1)
                C.mbarrier_init(empty + 8 * s, 1)
            C.fence_mbarrier_init_release_cluster()
        cute.arch.sync_threads()

        # this CTA's rows [r0, r0 + nr)
        q = n // grid
        rem = n % grid
        lt = lt_s32(blk, rem)
        nr = q + Int32(lt)
        if cutlass.const_expr(self.opt & 128):  # experiment: no rows (tail / exchange latency only)
            nr = Int32(0)
        r0 = blk * q + Int32(sel_u32(lt, Uint32(blk), Uint32(rem)))

        if warp == NC:
            # ---------------------------------------------------------------- producer (weights only: before PDL wait)
            if lane == 0:
                pol = C.l2_policy("evict_first")
                src = w + Int64(r0) * ROWB
                for pit in cutlass.range(nr, unroll=1):
                    pc = pit % NC
                    pj = pit // NC
                    ps = pc * D + pj % D
                    if pj >= D:
                        C.mbarrier_wait_parity(empty + 8 * ps, ((pj // D) - 1) & 1)
                    C.mbarrier_arrive_expect_tx(full + 8 * ps, ROWB)
                    C.bulk_copy_g2s(ring + ps * ROWB, src + Int64(pit) * ROWB, ROWB, full + 8 * ps, pol)
        else:
            # ---------------------------------------------------------------- consumers
            C.pdl_wait()
            xw = []
            for st in cutlass.range_constexpr(NSTEP):
                xv4 = ld_global_v4(x + Int64(st * KSTEP * 2) + Int64(lane) * 16)
                xw.append(xv4)
            gum = Int32(0)
            tf = Float32(1.0)
            pos_lo = Uint32(0)
            pos_hi = Uint32(0)
            seed_lo = Uint32(0)
            seed_hi = Uint32(0)
            if cutlass.const_expr(self.prob):
                tf = C.ld_global_f32(temp)
                tk = Int32(ld_global_u32(topk))
                gum = Int32(gum_row(tk, tf))
                p64 = ld_global_s64(pos)
                s64 = ld_global_s64(seed)
                pos_lo = Uint32(p64 & Int64(0xFFFFFFFF))
                pos_hi = Uint32((p64 >> Int64(32)) & Int64(0xFFFFFFFF))
                seed_lo = Uint32(s64 & Int64(0xFFFFFFFF))
                seed_hi = Uint32((s64 >> Int64(32)) & Int64(0xFFFFFFFF))
            # commit inputs, prefetched under the GEMV (warp 0; only the last CTA uses them): lane 0 position,
            # lanes 1-3 M-RoPE rows, lane 4 the exchange tag, lane 5 the slot cursor
            pre = Int64(0)
            if warp == 0:
                if lane == 0:
                    if pos != Int64(0):
                        pre = ld_global_s64(pos)
                if lane >= 1 and lane <= 3:
                    if mrope != Int64(0):
                        pre = ld_global_s64(mrope + Int64(lane - 1) * Int64(mrope_stride) * 8)
                if lane == 4:
                    pre = Int64(ld_global_u32(ws + 16))
                if lane == 5:
                    pre = Int64(ld_global_u32(ws + 20))
            best = Uint64(0)
            nmine = (nr - warp + NC - 1) // NC
            for j in cutlass.range(nmine, unroll=1):
                it = warp + j * NC
                s = warp * D + j % D
                if cutlass.const_expr(self.opt & 2):
                    C.mbarrier_wait_parity_spin(full + 8 * s, (j // D) & 1)
                else:
                    C.mbarrier_wait_parity(full + 8 * s, (j // D) & 1)
                acc = Float32(0.0)
                rb = ring + s * ROWB + lane * 16
                if cutlass.const_expr(self.opt & 1):
                    pass
                elif cutlass.const_expr(self.opt & 8):
                    # fast release: the row to registers, the stage back to the producer, then the FMA chain
                    wr = []
                    for st in cutlass.range_constexpr(NSTEP):
                        wr.append(ld_shared_v4(rb + st * 512))
                    bar_warp()
                    if lane == 0:
                        C.mbarrier_arrive(empty + 8 * s)
                    for st in cutlass.range_constexpr(NSTEP):
                        wv = wr[st]
                        xv = xw[st]
                        for qq in cutlass.range_constexpr(4):
                            xa, xb = C.bf16x2_to_f32x2(xv[qq])
                            wa, wb = C.bf16x2_to_f32x2(wv[qq])
                            acc = C.fma_rn(xa, wa, acc)
                            acc = C.fma_rn(xb, wb, acc)
                elif cutlass.const_expr(self.opt & 4):
                    for gq in cutlass.range_constexpr(NSTEP // 8):
                        wg = []
                        for st in cutlass.range_constexpr(8):
                            wg.append(ld_shared_v4(rb + (gq * 8 + st) * 512))
                        for st in cutlass.range_constexpr(8):
                            wv = wg[st]
                            xv = xw[gq * 8 + st]
                            for qq in cutlass.range_constexpr(4):
                                xa, xb = C.bf16x2_to_f32x2(xv[qq])
                                wa, wb = C.bf16x2_to_f32x2(wv[qq])
                                acc = C.fma_rn(xa, wa, acc)
                                acc = C.fma_rn(xb, wb, acc)
                else:
                    for st in cutlass.range_constexpr(NSTEP):
                        wv = ld_shared_v4(rb + st * 512)
                        xv = xw[st]
                        for qq in cutlass.range_constexpr(4):
                            xa, xb = C.bf16x2_to_f32x2(xv[qq])
                            wa, wb = C.bf16x2_to_f32x2(wv[qq])
                            acc = C.fma_rn(xa, wa, acc)
                            acc = C.fma_rn(xb, wb, acc)
                if cutlass.const_expr(not (self.opt & 8)):
                    bar_warp()
                    if lane == 0:
                        C.mbarrier_arrive(empty + 8 * s)
                for bo in cutlass.range_constexpr(5):
                    acc = C.add_rn(acc, C.bits_f32(shfl_bfly_u32(C.f32_bits(acc), 16 >> bo)))
                h = Uint32(C.cvt_rn_bf16_f32(acc))
                lrow = r0 + it
                gidx = gbase + lrow
                if lane == 0:
                    if lout != Int64(0):
                        st_global_b16(lout + Int64(lrow) * 2, Uint16(h))
                lf = f32_from_bf16_bits(h)
                key = Uint64(0)
                if cutlass.const_expr(self.prob):
                    sc = sample_score(lf, gidx, gum, tf, pos_lo, pos_hi, Uint32(step), seed_lo, seed_hi)
                    key = ordered_key(sc, gidx, False)
                else:
                    key = ordered_key(lf, gidx, True)
                if gidx >= valid:
                    key = ordered_key(C.bits_f32(Uint32(NEG_INF_BITS)), gidx, False)
                best = max_u64(best, key)
            if lane == 0:
                st_shared_u64(keys + 8 * warp, best)
            bar_sync(1, NC * 32)
            tail_warp = 0 if not (self.opt & 16) else 99  # 99: no such warp (the no-tail experiment)
            if warp == tail_warp:
                cb = Uint64(0)
                if lane < NC:
                    cb = ld_shared_u64(keys + 8 * lane)
                cb = warp_max_u64(cb)
                last = Uint32(0)
                if lane == 0:
                    red_max_u64(ws, cb)
                    old = S.atom_add_acq_rel_gpu_u32(ws + 8, Uint32(1))
                    last = eq_u32(old + Uint32(1), Uint32(grid))
                last = shfl_idx0_u32(last)
                if last != Uint32(0):
                    # -------------------------------------------------------- the rank's key, reset, exchange
                    rk = Uint64(0)
                    tag = Uint32(0)
                    slot = Uint32(0)
                    if lane == 0:
                        rk = ld_relaxed_gpu_u64(ws)
                        st_global_u64(ws, Uint64(0))
                        st_global_u32(ws + 8, Uint32(0))
                    tag = shfl_idx_u32(Uint32(pre & Int64(0xFFFFFFFF)), 4) + Uint32(1)
                    tag = sel_u32(gt_u32(tag, Uint32(TAG_MASK)), Uint32(1), tag)
                    slot = (shfl_idx_u32(Uint32(pre & Int64(0xFFFFFFFF)), 5) + Uint32(1)) % Uint32(SLOTS)
                    hi = shfl_idx0_u32(Uint32(rk >> Uint64(32)))
                    lo = shfl_idx0_u32(Uint32(rk & Uint64(0xFFFFFFFF)))
                    rk = (Uint64(hi) << Uint64(32)) | Uint64(lo)
                    gk = rk
                    if cutlass.const_expr(W > 1):
                        word = rk | (Uint64(tag) << Uint64(IDX_BITS))
                        xoff = Int64(slot * Uint32(W) + Uint32(rank)) * 8
                        if cutlass.const_expr(self.mcast):
                            if lane == 0:
                                mc_st_b64(mc + xoff, word)
                        else:
                            if lane < W:
                                peer = ld_global_s64(peers + Int64(lane) * 8)
                                S.st_relaxed_sys_u64(peer + xoff, word)
                        got = Uint64(0)
                        mine = Int32(1)
                        if lane < W:
                            got = S.ld_relaxed_sys_u64(uc + Int64(slot * Uint32(W) + Uint32(lane)) * 8)
                            mine = Int32(eq_u32(Uint32((got >> Uint64(IDX_BITS)) & Uint64(TAG_MASK)), tag))
                        ok = vote_all(mine)
                        t0 = S.globaltimer()
                        while ok == Int32(0):
                            if lane < W:
                                got = S.ld_relaxed_sys_u64(uc + Int64(slot * Uint32(W) + Uint32(lane)) * 8)
                                mine = Int32(eq_u32(Uint32((got >> Uint64(IDX_BITS)) & Uint64(TAG_MASK)), tag))
                            ok = vote_all(mine)
                            if S.globaltimer() - t0 > Uint64(DEADLINE_NS):
                                S.trap()
                        gk = warp_max_u64(got)
                    idx = Int64(Uint64(IDX_MASK) - (gk & Uint64(IDX_MASK)))
                    if lane == 0:
                        st_global_u32(ws + 16, tag)
                        st_global_u32(ws + 20, slot)
                        st_global_s64(tok, idx)
                        st_shared_u64(flag + 8, Uint64(idx))
                        if topp != Int64(0):
                            st_global_f32(topp, Float32(1.0))
                        if dtok != Int64(0):
                            st_global_s64(dtok, idx)
                        if pos != Int64(0):
                            st_global_s64(pos, pre + Int64(1))
                    if lane >= 1 and lane <= 3:
                        if mrope != Int64(0):
                            st_global_s64(mrope + Int64(lane - 1) * Int64(mrope_stride) * 8, pre + Int64(1))
                    if cutlass.const_expr(self.emb):
                        # the next draft step's input embedding row (12 KB), by this warp: all loads first (the
                        # volatile asm keeps program order; interleaved ld/st would serialize 24 HBM latencies)
                        esrc = embt + idx * ROWB
                        evs = []
                        for est in cutlass.range_constexpr(NSTEP):
                            evs.append(ld_global_v4(esrc + Int64(est * 512) + Int64(lane) * 16))
                        for est in cutlass.range_constexpr(NSTEP):
                            ev = evs[est]
                            st_global_v4(embo + Int64(est * 512) + Int64(lane) * 16, ev[0], ev[1], ev[2], ev[3])
        C.pdl_launch_dependents()


# ------------------------------------------------------------------------------------------------ host runner
class DraftTailRunner:
    """Compiled DraftTail kernels of one device and the rank's workspace. Not thread-safe; one per device."""

    def __init__(self, device, sm_count: int | None = None):
        import torch

        self.device = device
        self._k = {}
        self.ws = torch.zeros(WS_WORDS, dtype=torch.int64, device=device)
        self.sms = sm_count or torch.cuda.get_device_properties(device).multi_processor_count

    def kernel(self, world, nc, d, prob, mcast, emb, opt=0):
        key = (world, nc, d, prob, mcast, emb, opt)
        k = self._k.get(key)
        if k is None:
            z = Int64(0)
            k = cute.compile(DraftTail(world, nc, d, prob, mcast, emb, opt), z, z, Int32(1), Int32(0), Int32(1), z, z, z,
                             z, Int32(0), z, z, z, z, z, Int32(0), z, z, z, z, z, z, Int32(0), Int32(1),
                             cuda.CUstream(0))
            self._k[key] = k
        return k

    def run(self, x, w, *, gbase, valid, tok, world=1, rank=0, mc=0, uc=0, peers=None, topp=None, dtok=None,
            pos=None, mrope=None, embt=None, embo=None, lout=None, temp=None, topk=None, seed=None, step=0, nc=8,
            d=2, prob=False, mcast=True, grid=None, stream=None, opt=0):
        """x: [1, 6144] bf16 (row stride irrelevant: one row), w: [n, 6144] bf16 contiguous, tok: int64 [>= 1]."""
        import torch

        def p(t):
            return Int64(t.data_ptr() if t is not None else 0)

        assert x.dtype == torch.bfloat16 and x.shape[-1] == K and x.stride(-1) == 1 and x.data_ptr() % 16 == 0
        assert w.dtype == torch.bfloat16 and w.is_contiguous() and w.shape[1] == K
        emb = embt is not None
        k = self.kernel(world, nc, d, prob, mcast, emb, opt)
        s = stream if stream is not None else torch.cuda.current_stream(self.device).cuda_stream
        g = grid or self.sms
        mstride = mrope.stride(0) if mrope is not None else 0
        k(p(x), p(w), Int32(w.shape[0]), Int32(gbase), Int32(valid), p(self.ws), Int64(mc), Int64(uc), p(peers),
          Int32(rank), p(tok), p(topp), p(dtok), p(pos), p(mrope), Int32(mstride), p(embt), p(embo), p(lout),
          p(temp), p(topk), p(seed), Int32(step), Int32(g), cuda.CUstream(s))


# ------------------------------------------------------------------------------------------------ sampler test kernel
class GumbelArgmax:
    """Test kernel for the distribution check: for sample j in [0, ns), token_j = argmax_g key(l_g / T + G_g(seed,
    pos0 + j, step)) over bf16 logits l[0..V) -- the same device functions (gumbel, sample_score, ordered_key) as
    DraftTail's Gumbel mode. One CTA (8 warps) per sample."""

    @cute.jit
    def __call__(self, logits: Int64, v: Int32, out: Int64, ns: Int32, tf: Float32, pos0: Int64, step: Int32,
                 seed: Int64, stream: cuda.CUstream):
        self.kernel(logits, v, out, tf, pos0, step, seed).launch(grid=[ns, 1, 1], block=[256, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, logits: Int64, v: Int32, out: Int64, tf: Float32, pos0: Int64, step: Int32, seed: Int64):
        tid, _, _ = cute.arch.thread_idx()
        j, _, _ = cute.arch.block_idx()
        warp = tid // 32
        lane = tid % 32
        sm = SmemAllocator().allocate_tensor(Uint8, cute.make_layout(128), 16)
        keys = Int32(sm.iterator.toint())
        p64 = pos0 + Int64(j)
        pos_lo = Uint32(p64 & Int64(0xFFFFFFFF))
        pos_hi = Uint32((p64 >> Int64(32)) & Int64(0xFFFFFFFF))
        seed_lo = Uint32(seed & Int64(0xFFFFFFFF))
        seed_hi = Uint32((seed >> Int64(32)) & Int64(0xFFFFFFFF))
        best = Uint64(0)
        for g in cutlass.range(tid, v, 256, unroll=1):
            h = Uint32(C.ld_global_u16(logits + Int64(g) * 2))
            sc = sample_score(f32_from_bf16_bits(h), g, Int32(1), tf, pos_lo, pos_hi, Uint32(step), seed_lo,
                              seed_hi)
            best = max_u64(best, ordered_key(sc, g, False))
        best = warp_max_u64(best)
        if lane == 0:
            st_shared_u64(keys + 8 * warp, best)
        cute.arch.sync_threads()
        if warp == 0:
            b2 = Uint64(0)
            if lane < 8:
                b2 = ld_shared_u64(keys + 8 * lane)
            b2 = warp_max_u64(b2)
            if lane == 0:
                st_global_s64(out + Int64(j) * 8, Int64(Uint64(IDX_MASK) - (b2 & Uint64(IDX_MASK))))


class GumbelRunner:
    def __init__(self):
        self._k = None

    def run(self, logits, out, tf, pos0, step, seed, stream=None):
        import torch

        if self._k is None:
            z = Int64(0)
            self._k = cute.compile(GumbelArgmax(), z, Int32(1), z, Int32(1), Float32(1.0), z, Int32(0), z,
                                   cuda.CUstream(0))
        s = stream if stream is not None else torch.cuda.current_stream(logits.device).cuda_stream
        self._k(Int64(logits.data_ptr()), Int32(logits.numel()), Int64(out.data_ptr()), Int32(out.numel()),
                Float32(tf), Int64(pos0), Int32(step), Int64(seed), cuda.CUstream(s))
