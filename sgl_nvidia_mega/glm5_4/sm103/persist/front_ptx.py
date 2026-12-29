# SPDX-License-Identifier: Apache-2.0
"""PTX helpers of tpmk-2's persistent front (front_tc.py): Lamport polls with back-off, FlashInfer's warp-split-K MXFP8
fragment arithmetic (bit for bit: cvt.rn.f16x2.e4m3x2 unpack, two FP16 m16n8k16 from a zero accumulator, ue8m0 decode,
mul.rn + fma.rn scale fold), BF16 MRoPE arithmetic as sglang's glm_loop_decode_prep rotate_pair (native bf16 ops), the
dual_rmsnorm_mxfp8_g32 quantization rule."""

from __future__ import annotations

from cutlass import Float32, Int32, Int64, Uint32

from sgl_nvidia_mega.glm5_3.sm103.primitives.ptx_core import ptx_arith, ptx_op

DEADLINE_NS = 2_000_000_000

_POLL = {}


def _poll_code(n: int, sleep_ns: int):
    nw = 4 * n
    lines = ["{", ".reg .pred p, q;", ".reg .u64 t0, t1;", "mov.u64 t0, %globaltimer;", "PB4P_${:uid}:"]
    for i in range(n):
        lines.append(f"ld.relaxed.gpu.global.v4.u32 {{${4 * i}, ${4 * i + 1}, ${4 * i + 2}, ${4 * i + 3}}}, "
                     f"[${nw + i}];")
    lines.append("setp.eq.u32 p, $0, 0xffffffff;")
    for w in range(1, nw):
        lines.append(f"setp.eq.or.u32 p, ${w}, 0xffffffff, p;")
    lines += ["@!p bra PB4D_${:uid};"]
    if sleep_ns:
        lines.append(f"nanosleep.u32 {sleep_ns};")
    lines += ["mov.u64 t1, %globaltimer;", "sub.u64 t1, t1, t0;", f"setp.gt.u64 q, t1, {DEADLINE_NS};", "@q trap;",
              "bra PB4P_${:uid};", "PB4D_${:uid}:", "}"]
    return "\n".join(lines), nw


def _poll_n_code(n: int, sleep_ns: int):
    """As _poll_code, but only vectors i < $nv (an s32 operand after the addresses) are loaded; the others read 0."""
    nw = 4 * n
    nv = f"${nw + n}"
    lines = ["{", ".reg .pred p, q;", ".reg .u64 t0, t1;"] + [f".reg .pred v{i};" for i in range(n)]
    for i in range(n):
        lines.append(f"setp.lt.s32 v{i}, {i}, {nv};")
    for w in range(nw):
        lines.append(f"mov.u32 ${w}, 0;")
    lines += ["mov.u64 t0, %globaltimer;", "PN4P_${:uid}:"]
    for i in range(n):
        lines.append(f"@v{i} ld.relaxed.gpu.global.v4.u32 {{${4 * i}, ${4 * i + 1}, ${4 * i + 2}, ${4 * i + 3}}}, "
                     f"[${nw + i}];")
    lines.append("setp.eq.u32 p, $0, 0xffffffff;")
    for w in range(1, nw):
        lines.append(f"setp.eq.or.u32 p, ${w}, 0xffffffff, p;")
    lines += ["@!p bra PN4D_${:uid};"]
    if sleep_ns:
        lines.append(f"nanosleep.u32 {sleep_ns};")
    lines += ["mov.u64 t1, %globaltimer;", "sub.u64 t1, t1, t0;", f"setp.gt.u64 q, t1, {DEADLINE_NS};", "@q trap;",
              "bra PN4P_${:uid};", "PN4D_${:uid}:", "}"]
    return "\n".join(lines), nw


_POLLN = {}


def poll_v4n(addrs, nv, sleep_ns: int = 0):
    """poll_v4 over the first ``nv`` (runtime s32) of ``addrs`` only; the words of the other vectors are 0 and their
    addresses are never dereferenced (no hot dummy line)."""
    n = len(addrs)
    key = (n, sleep_ns)
    if key not in _POLLN:
        code, nw = _poll_n_code(n, sleep_ns)

        @ptx_op(tuple([Uint32] * nw))
        def _op(*a, _code=code, _nw=nw, _n=n):
            return _code, ",".join(["=r"] * _nw + ["l"] * _n + ["r"]), tuple(Int64(x) for x in a[:-1]) + (
                Int32(a[-1]),)

        _POLLN[key] = _op
    out = _POLLN[key](*addrs, nv)
    return list(out) if isinstance(out, (tuple, list)) else [out]


def poll_v4(addrs, sleep_ns: int = 0):
    """Per thread: one 16-B vector at each 64-bit global address, re-loaded (ld.relaxed.gpu) until no 32-bit word is
    0xFFFFFFFF (nanosleep ``sleep_ns`` between rounds; trap after 2 s). Returns the words (word j of vector i at 4i+j)."""
    n = len(addrs)
    key = (n, sleep_ns)
    if key not in _POLL:
        code, nw = _poll_code(n, sleep_ns)

        @ptx_op(tuple([Uint32] * nw))
        def _op(*a, _code=code, _nw=nw, _n=n):
            return _code, ",".join(["=r"] * _nw + ["l"] * _n), tuple(Int64(x) for x in a)

        _POLL[key] = _op
    out = _POLL[key](*addrs)
    return list(out) if isinstance(out, (tuple, list)) else [out]


@ptx_op()
def spin_v4(addr, sleep_ns: int = 64):
    """Spin (back-off) until the 16-B vector at ``addr`` holds no 0xFFFFFFFF word (a canary before a full poll)."""
    code = ("{ .reg .pred p, q; .reg .b32 a, b, c, d; .reg .u64 t0, t1; mov.u64 t0, %globaltimer;\n"
            "SV_${:uid}: ld.relaxed.gpu.global.v4.u32 {a, b, c, d}, [$0];\n"
            "setp.eq.u32 p, a, 0xffffffff; setp.eq.or.u32 p, b, 0xffffffff, p; setp.eq.or.u32 p, c, 0xffffffff, p;\n"
            "setp.eq.or.u32 p, d, 0xffffffff, p; @!p bra SVD_${:uid};\n"
            f"nanosleep.u32 {sleep_ns}; mov.u64 t1, %globaltimer; sub.u64 t1, t1, t0;\n"
            f"setp.gt.u64 q, t1, {DEADLINE_NS}; @q trap; bra SV_${{:uid}};\nSVD_${{:uid}}: }}")
    return code, "l", (Int64(addr),)


@ptx_op()
def st_relaxed_v4(addr, a, b, c, d):
    return ("st.relaxed.gpu.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r",
            (Int64(addr), Uint32(a), Uint32(b), Uint32(c), Uint32(d)))


@ptx_op()
def st_plain_v4(addr, a, b, c, d):
    return ("st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r",
            (Int64(addr), Uint32(a), Uint32(b), Uint32(c), Uint32(d)))


@ptx_op()
def st_global_u32(addr, v):
    return "st.global.b32 [$0], $1;", "l,r", (Int64(addr), Uint32(v))


@ptx_op()
def st_global_u16(addr, v):
    return "{ .reg .b16 h; cvt.u16.u32 h, $1; st.global.b16 [$0], h; }", "l,r", (Int64(addr), Uint32(v))


@ptx_op((Uint32, Uint32, Uint32, Uint32))
def ld_v4(addr):
    return "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", (Int64(addr),)


@ptx_op((Uint32, Uint32, Uint32, Uint32))
def ld_v4_pred(addr, pred):
    """16 B global load if ``pred`` (s32) > 0, else zeros (the address is not dereferenced)."""
    return ("{ .reg .pred p; setp.gt.s32 p, $5, 0; mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; mov.u32 $3, 0;\n"
            "@p ld.global.v4.u32 {$0, $1, $2, $3}, [$4]; }", "=r,=r,=r,=r,l,r", (Int64(addr), Int32(pred)))


@ptx_op()
def st_async_b32(remote, v, remote_bar):
    """4 bytes to a peer CTA's shared memory, completing on its mbarrier (mapped addresses)."""
    return ("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [$0], $1, [$2];", "r,r,r",
            (Int32(remote), Uint32(v), Int32(remote_bar)))


@ptx_op(Uint32)
def ld_u32(addr):
    return "ld.global.u32 $0, [$1];", "=r,l", (Int64(addr),)


@ptx_op(Uint32)
def ld_shared_u32(addr):
    return "ld.shared.u32 $0, [$1];", "=r,r", (Int32(addr),)


@ptx_op((Uint32, Uint32, Uint32, Uint32))
def ld_shared_v4(addr):
    return "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", (Int32(addr),)


@ptx_op()
def st_shared_v4(addr, a, b, c, d):
    return ("st.shared.v4.u32 [$0], {$1, $2, $3, $4};", "r,r,r,r,r",
            (Int32(addr), Uint32(a), Uint32(b), Uint32(c), Uint32(d)))


@ptx_op()
def st_shared_u32(addr, v):
    return "st.shared.u32 [$0], $1;", "r,r", (Int32(addr), Uint32(v))


@ptx_op()
def st_shared_u8(addr, v):
    return "{ .reg .b16 h; cvt.u16.u32 h, $1; st.shared.b8 [$0], h; }", "r,r", (Int32(addr), Uint32(v))


@ptx_op()
def st_shared_f32(addr, v):
    return "st.shared.f32 [$0], $1;", "r,f", (Int32(addr), Float32(v))


@ptx_op(Float32)
def ld_shared_f32(addr):
    return "ld.shared.f32 $0, [$1];", "=f,r", (Int32(addr),)


@ptx_op()
def bar_named(bid, n):
    return "bar.sync $0, $1;", "r,r", (Int32(bid), Int32(n))


# ------------------------------------------------------------------ FlashInfer warp-split-K MXFP8 arithmetic


@ptx_arith((Uint32, Uint32))
def unpack_e4m3x4(reg):
    """The four E4M3 bytes of ``reg`` as two FP16x2 words (bytes 0-1, bytes 2-3); exact."""
    return ("{ .reg .b16 l, h; mov.b32 {l, h}, $2; cvt.rn.f16x2.e4m3x2 $0, l; cvt.rn.f16x2.e4m3x2 $1, h; }",
            "=r,=r,r", (Uint32(reg),))


@ptx_arith((Float32, Float32, Float32, Float32))
def mma_k32_from_f16(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3):
    """FlashInfer _mma_k32_from_f16: two FP16 m16n8k16 into a zero accumulator. ``a0..a7`` = (A reg 0 lo, A reg 1 lo,
    A reg 0 hi, A reg 1 hi, A reg 2 lo, A reg 3 lo, A reg 2 hi, A reg 3 hi), ``b0..b3`` = (B reg 0 lo, B reg 0 hi,
    B reg 1 lo, B reg 1 hi): the operand order of FlashInfer's asm."""
    code = ("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {0f00000000, 0f00000000, 0f00000000, 0f00000000};\n"
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{$0, $1, $2, $3}, {$10, $11, $12, $13}, {$14, $15}, {$0, $1, $2, $3};")
    ops = (a0, a1, a2, a3, b0, b1, a4, a5, a6, a7, b2, b3)
    return code, "=&f,=&f,=&f,=&f," + ",".join(["r"] * 12), tuple(Uint32(x) for x in ops)


@ptx_arith(Float32)
def e8m0_byte_f32(word, byte_idx: int):
    """FP32 of the UE8M0 byte ``byte_idx`` (compile-time) of ``word`` (cvt.rn.bf16x2.ue8m0x2, FlashInfer's decode)."""
    half = "hi" if byte_idx >= 2 else "lo"
    widen = "and.b32 $0, t, 0xFFFF0000;" if byte_idx % 2 else "shl.b32 $0, t, 16;"
    code = ("{ .reg .b16 lo, hi; .reg .b32 t; mov.b32 {lo, hi}, $1; "
            f"cvt.rn.bf16x2.ue8m0x2 t, {half}; {widen} }}")
    return code, "=f,r", (Uint32(word),)


@ptx_arith(Float32)
def fma_scaled(partial, ws, xs, acc):
    """acc + partial * (ws * xs) as mul.rn.f32 + fma.rn.f32 (FlashInfer _fma_scaled_f32)."""
    return ("{ .reg .f32 s; mul.rn.f32 s, $2, $3; fma.rn.f32 $0, $1, s, $4; }", "=f,f,f,f,f",
            (Float32(partial), Float32(ws), Float32(xs), Float32(acc)))


# ------------------------------------------------------------------ dual_rmsnorm_mxfp8_g32 arithmetic


@ptx_arith((Float32, Float32))
def sq_acc_bf16x2(w, acc0, acc1):
    """acc0 + lo^2, acc1 + hi^2 (fma.rn.f32.bf16, the stock fma_f32_bf16)."""
    return ("{ .reg .b16 l, h; mov.b32 {l, h}, $2; fma.rn.f32.bf16 $0, l, l, $3; fma.rn.f32.bf16 $1, h, h, $4; }",
            "=f,=f,r,f,f", (Uint32(w), Float32(acc0), Float32(acc1)))


@ptx_arith(Uint32)
def norm_bf16x2(w, g, r):
    """bf16x2 of (fma_f32_bf16(e, g, -0.0) * r) per half: the stock RMSNorm output rounding."""
    code = ("{ .reg .b16 el, eh, gl, gh, z; .reg .f32 a, b; mov.b32 {el, eh}, $1; mov.b32 {gl, gh}, $2; "
            "mov.b16 z, 0x8000; "
            "fma.rn.f32.bf16 a, el, gl, 0f80000000; fma.rn.f32.bf16 b, eh, gh, 0f80000000; "
            "mul.rn.f32 a, a, $3; mul.rn.f32 b, b, $3; cvt.rn.bf16x2.f32 $0, b, a; }")
    return code, "=r,r,r,f", (Uint32(w), Uint32(g), Float32(r))


@ptx_arith(Float32)
def absmax_bf16x2(w, m):
    """max(m, |lo|, |hi|) of a bf16x2 word in FP32 (exact)."""
    code = ("{ .reg .f32 a, b; shl.b32 a, $1, 16; and.b32 b, $1, 0xffff0000; abs.f32 a, a; abs.f32 b, b; "
            "max.f32 a, a, b; max.f32 $0, a, $2; }")
    return code, "=f,r,f", (Uint32(w), Float32(m))


@ptx_arith(Uint32)
def e4m3x4_scaled(w0, w1, qs):
    """Four E4M3 bytes (RN, satfinite) of the bf16 values of words w0 (bytes 0-1) and w1 (bytes 2-3), each times qs."""
    code = ("{ .reg .f32 a, b, c, d; .reg .b16 p, q; "
            "shl.b32 a, $1, 16; and.b32 b, $1, 0xffff0000; shl.b32 c, $2, 16; and.b32 d, $2, 0xffff0000; "
            "mul.rn.f32 a, a, $3; mul.rn.f32 b, b, $3; mul.rn.f32 c, c, $3; mul.rn.f32 d, d, $3; "
            "cvt.rn.satfinite.e4m3x2.f32 p, b, a; cvt.rn.satfinite.e4m3x2.f32 q, d, c; mov.b32 $0, {p, q}; }")
    return code, "=r,r,r,f", (Uint32(w0), Uint32(w1), Float32(qs))


@ptx_arith(Uint32)
def e4m3x4_plain(w0, w1):
    """Four E4M3 bytes (RN, satfinite, no scale) of the bf16 values of w0 (bytes 0-1) and w1 (bytes 2-3)."""
    code = ("{ .reg .f32 a, b, c, d; .reg .b16 p, q; "
            "shl.b32 a, $1, 16; and.b32 b, $1, 0xffff0000; shl.b32 c, $2, 16; and.b32 d, $2, 0xffff0000; "
            "cvt.rn.satfinite.e4m3x2.f32 p, b, a; cvt.rn.satfinite.e4m3x2.f32 q, d, c; mov.b32 $0, {p, q}; }")
    return code, "=r,r,r", (Uint32(w0), Uint32(w1))


@ptx_arith(Uint32)
def e4m3x2_plain(w):
    """Two E4M3 bytes (RN, satfinite) of the bf16x2 word ``w`` in bits 0-15 (lo in bits 0-7)."""
    code = ("{ .reg .f32 a, b; .reg .b16 p; shl.b32 a, $1, 16; and.b32 b, $1, 0xffff0000; "
            "cvt.rn.satfinite.e4m3x2.f32 p, b, a; cvt.u32.u16 $0, p; }")
    return code, "=r,r", (Uint32(w),)


@ptx_arith((Uint32, Float32))
def ue8m0_stock(amax):
    """sglang dual_rmsnorm_mxfp8_g32 / mxfp8 rule: n = amax * fl(1/448); sf = 0 if n <= 0 else min(exp(n) + bump, 254),
    bump = mantissa != 0 and not (exp == 0 and mantissa <= 0x400000); qs = 0 if sf == 0 else bits((254 - sf) << 23)."""
    code = (
        "{ .reg .f32 n; .reg .b32 b, e, m, t, s; .reg .pred pb, pz, pd, pn;\n"
        "mul.rn.f32 n, $2, 0f3B124925; mov.b32 b, n;\n"
        "shr.b32 e, b, 23; and.b32 e, e, 255; and.b32 m, b, 0x7fffff;\n"
        "setp.ne.u32 pb, m, 0; setp.eq.u32 pz, e, 0; setp.le.u32 pd, m, 0x400000; and.pred pd, pz, pd;\n"
        "not.pred pd, pd; and.pred pb, pb, pd; selp.u32 t, 1, 0, pb; add.u32 s, e, t; min.u32 s, s, 254;\n"
        "setp.le.f32 pn, n, 0f00000000; selp.u32 s, 0, s, pn; mov.b32 $0, s;\n"
        "sub.u32 t, 254, s; shl.b32 t, t, 23; setp.eq.u32 pz, s, 0; selp.b32 t, 0, t, pz; mov.b32 $1, t; }"
    )
    return code, "=r,=f,f", (Float32(amax),)


@ptx_arith(Float32)
def rsqrt_eps(s, inv_n: float, eps):
    """rsqrtf(s * inv_n + eps) as the stock norm (fma contraction; inv_n a power of two, so exact either way)."""
    import struct

    bits = struct.unpack("<I", struct.pack("<f", inv_n))[0]
    return ("{ .reg .f32 t; fma.rn.f32 t, $1, 0f%08X, $2; rsqrt.approx.f32 $0, t; }" % bits, "=f,f,f",
            (Float32(s), Float32(eps)))


@ptx_arith(Float32)
def shfl_bfly_f32(v, m: int):
    return f"shfl.sync.bfly.b32 $0, $1, {m}, 0x1f, 0xffffffff;", "=f,f", (Float32(v),)


@ptx_arith(Uint32)
def shfl_bfly_u32(v, m: int):
    return f"shfl.sync.bfly.b32 $0, $1, {m}, 0x1f, 0xffffffff;", "=r,r", (Uint32(v),)


@ptx_arith(Float32)
def add_f32(a, b):
    return "add.rn.f32 $0, $1, $2;", "=f,f,f", (Float32(a), Float32(b))


@ptx_arith(Uint32)
def pack_bf16x2(lo, hi):
    return "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", (Float32(lo), Float32(hi))


# ------------------------------------------------------------------ MRoPE (glm_loop_decode_prep rotate_pair)


@ptx_arith(Uint32)
def mrope_cs(c16, s16, axis):
    """(cs, sn) bf16 bits packed lo/hi: cs = ((a==0?c:0) + (a==1?c:0)) + (a==2?c:0) in bf16 RN adds; sn likewise."""
    code = ("{ .reg .b16 c, s, z, c0, c1, c2, s0, s1, s2, x, y; .reg .pred p0, p1, p2;\n"
            "cvt.u16.u32 c, $1; cvt.u16.u32 s, $2; mov.b16 z, 0;\n"
            "setp.eq.u32 p0, $3, 0; setp.eq.u32 p1, $3, 1; setp.eq.u32 p2, $3, 2;\n"
            "selp.b16 c0, c, z, p0; selp.b16 c1, c, z, p1; selp.b16 c2, c, z, p2;\n"
            "selp.b16 s0, s, z, p0; selp.b16 s1, s, z, p1; selp.b16 s2, s, z, p2;\n"
            "add.rn.bf16 x, c0, c1; add.rn.bf16 x, x, c2; add.rn.bf16 y, s0, s1; add.rn.bf16 y, y, s2;\n"
            "mov.b32 $0, {x, y}; }")
    return code, "=r,r,r,r", (Uint32(c16), Uint32(s16), Uint32(axis))


@ptx_arith(Uint32)
def rope_rotate(x, cssn):
    """rotate_pair: x = bf16x2 (x.x lo, x.y hi), cssn = (cs lo, sn hi) -> (hfma(cs, x.x, -(sn * x.y)),
    hfma(sn, x.x, cs * x.y)) in native bf16 RN ops."""
    code = ("{ .reg .b16 xl, xh, c, s, t, u, r0, r1; mov.b32 {xl, xh}, $1; mov.b32 {c, s}, $2;\n"
            "mul.rn.bf16 t, s, xh; neg.bf16 t, t; fma.rn.bf16 r0, c, xl, t;\n"
            "mul.rn.bf16 u, c, xh; fma.rn.bf16 r1, s, xl, u; mov.b32 $0, {r0, r1}; }")
    return code, "=r,r,r", (Uint32(x), Uint32(cssn))


@ptx_op(Uint32)
def ld_u16(addr):
    return "{ .reg .b16 h; ld.global.u16 h, [$1]; cvt.u32.u16 $0, h; }", "=r,l", (Int64(addr),)


@ptx_op(Int64)
def ld_s64(addr):
    return "ld.global.s64 $0, [$1];", "=l,l", (Int64(addr),)


@ptx_op(Uint32)
def ld_relaxed_u32(addr):
    return "ld.relaxed.gpu.global.u32 $0, [$1];", "=r,l", (Int64(addr),)


@ptx_op()
def red_add_u64(addr, v):
    return "red.relaxed.gpu.global.add.u64 [$0], $1;", "l,l", (Int64(addr), Int64(v))


@ptx_op(Int64)
def globaltimer():
    return "mov.u64 $0, %globaltimer;", "=l", ()


@ptx_op()
def st_global_u64(addr, v):
    return "st.global.u64 [$0], $1;", "l,l", (Int64(addr), Int64(v))


@ptx_arith(Uint32)
def shfl_idx_u32(v, src):
    return "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r", (Uint32(v), Int32(src))


@ptx_arith(Uint32)
def bf16_bits(x):
    """bf16 (RN) bits of ``x`` in bits 0-15."""
    return "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.u32.u16 $0, h; }", "=r,f", (Float32(x),)


@ptx_arith(Int32)
def recv_slot(k, r):
    """k - (k > r): the receive slot of source rank k at receiver rank r."""
    return "{ .reg .pred p; .reg .s32 t; setp.gt.s32 p, $1, $2; selp.s32 t, 1, 0, p; sub.s32 $0, $1, t; }", "=r,r,r", (
        Int32(k), Int32(r))


@ptx_arith(Float32)
def sel_eq_f32(a, b, x, y):
    """x if a == b else y."""
    return "{ .reg .pred p; setp.eq.s32 p, $1, $2; selp.f32 $0, $3, $4, p; }", "=f,r,r,f,f", (
        Int32(a), Int32(b), Float32(x), Float32(y))


# ---------------------------------------------------------------- TMA (tensor) issue from a raw shared address


def _as_llvm_ptr(space, value, loc, ip):
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import llvm

    if hasattr(value, "toint"):
        value = value.toint(loc=loc, ip=ip)
    if hasattr(value, "ir_value"):
        value = value.ir_value(loc=loc, ip=ip)
    return llvm.inttoptr(ir.Type.parse(f"!llvm.ptr<{space}>"), value, loc=loc, ip=ip)


def _tma_2d_impl(atom, dst, x, y, bar, *, loc=None, ip=None):
    import cutlass
    from cutlass._mlir.dialects import cute as cute_ir
    from cutlass._mlir.dialects import cute_nvgpu as nvgpu_ir
    from cutlass._mlir.dialects import nvvm

    executable = nvgpu_ir.atom_make_exec_tma(atom._trait.value, loc=loc, ip=ip)
    ptr_type = cute_ir.PtrType.get(nvgpu_ir.TmaDescriptorTiledType.get(), cutlass.AddressSpace.generic, 64)
    pointer = nvgpu_ir.get_tma_desc_addr(ptr_type, executable, loc=loc, ip=ip)
    descriptor = _as_llvm_ptr(0, pointer.toint().ir_value(loc=loc, ip=ip), loc, ip)
    destination = _as_llvm_ptr(7, Int32(dst), loc, ip)
    coordinates = [Int32(x).ir_value(loc=loc, ip=ip), Int32(y).ir_value(loc=loc, ip=ip)]
    nvvm.cp_async_bulk_tensor_shared_cluster_global(destination, descriptor, coordinates,
                                                    _as_llvm_ptr(3, Int32(bar), loc, None), [], loc=loc)


def _wrap_user_op(fn):
    from cutlass.cutlass_dsl import dsl_user_op

    return dsl_user_op(fn)


tma_2d = _wrap_user_op(_tma_2d_impl)
tma_2d.__doc__ = ("cp.async.bulk.tensor.2d global -> shared (this CTA), completing on mbarrier ``bar``; box at element "
                  "coordinates (x, y) of the atom's tensor map. Issued by the calling lane (no elect).")


@ptx_op()
def bulk_s2s_cluster(remote_dst, src, size, remote_bar):
    """Bulk copy of ``size`` bytes (multiple of 16, 16-B aligned) from this CTA's shared memory to a peer CTA's
    (mapped destination and mbarrier addresses), completing on the peer's mbarrier."""
    return ("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
            "r,r,r,r", (Int32(remote_dst), Int32(src), Int32(size), Int32(remote_bar)))
