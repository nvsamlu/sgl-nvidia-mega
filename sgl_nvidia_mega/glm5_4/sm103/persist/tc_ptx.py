# SPDX-License-Identifier: Apache-2.0
"""PTX helpers of plmk-2's tcgen05 ping-pong units (pingpong_tc.py): Lamport v4 polls, relaxed vector stores, the
o_proj K-block burst (SFB copy + 4 block-scaled MXF8 MMAs + slot commit), a lone scale-factor copy, the stock MXFP8
quantization arithmetic (sglang device::mxfp8::ue8m0_scale_from_amax), remote mbarrier arrive."""

from __future__ import annotations

from cutlass import Float32, Int32, Int64, Uint32, Uint64

from sgl_nvidia_mega.glm5_3.sm103.primitives.ptx_core import ptx_arith, ptx_op

DEADLINE_NS = 2_000_000_000

_MMA_MX = "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale"
_CP_SF = "tcgen05.cp.cta_group::1.32x128b.warpx4"
_COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"

# ------------------------------------------------------------------ Lamport polls

_POLL = {}


def _poll_code(n: int, check: bool):
    nw = 4 * n
    lines = ["{", ".reg .pred p, q;", ".reg .u64 t0, t1;"]
    if check:
        lines += ["mov.u64 t0, %globaltimer;", "PT4P_${:uid}:"]
    for i in range(n):
        lines.append(f"ld.relaxed.gpu.global.v4.u32 {{${4 * i}, ${4 * i + 1}, ${4 * i + 2}, ${4 * i + 3}}}, "
                     f"[${nw + i}];")
    if check:
        lines.append("setp.eq.u32 p, $0, 0xffffffff;")
        for w in range(1, nw):
            lines.append(f"setp.eq.or.u32 p, ${w}, 0xffffffff, p;")
        lines += ["@!p bra PT4D_${:uid};", "mov.u64 t1, %globaltimer;", "sub.u64 t1, t1, t0;",
                  f"setp.gt.u64 q, t1, {DEADLINE_NS};", "@q trap;", "bra PT4P_${:uid};", "PT4D_${:uid}:"]
    lines.append("}")
    return "\n".join(lines), nw


def poll_v4(addrs, check: bool):
    """Per thread: one 16-B vector at each address of ``addrs`` (64-bit global). With ``check`` all of them are
    re-loaded (ld.relaxed.gpu) until no 32-bit word is 0xFFFFFFFF (trap after 2 s). Returns the words, 4 per address
    (word j of vector i at 4 i + j)."""
    n = len(addrs)
    key = (n, check)
    if key not in _POLL:
        code, nw = _poll_code(n, check)

        @ptx_op(tuple([Uint32] * nw))
        def _op(*a, _code=code, _nw=nw, _n=n):
            return _code, ",".join(["=r"] * _nw + ["l"] * _n), tuple(Int64(x) for x in a)

        _POLL[key] = _op
    out = _POLL[key](*addrs)
    return list(out) if isinstance(out, (tuple, list)) else [out]


# ------------------------------------------------------------------ stores


@ptx_op()
def st_relaxed_v4(addr, a, b, c, d):
    return ("st.relaxed.gpu.global.v4.u32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r",
            (Int64(addr), Uint32(a), Uint32(b), Uint32(c), Uint32(d)))


@ptx_op()
def st_plain_v4(addr, a, b, c, d):
    return ("st.global.v4.u32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r",
            (Int64(addr), Uint32(a), Uint32(b), Uint32(c), Uint32(d)))


@ptx_op()
def st_relaxed_u32(addr, v):
    return "st.relaxed.gpu.global.u32 [$0], $1;", "l,r", (Int64(addr), Uint32(v))


@ptx_op()
def st_plain_u32(addr, v):
    return "st.global.u32 [$0], $1;", "l,r", (Int64(addr), Uint32(v))


@ptx_op()
def st_shared_v4_u32(addr, a, b, c, d):
    return "st.shared.v4.u32 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", (Int32(addr), Uint32(a), Uint32(b), Uint32(c),
                                                                       Uint32(d))


@ptx_op((Uint32, Uint32, Uint32, Uint32))
def ld_shared_v4_u32(addr):
    return "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", (Int32(addr),)


@ptx_op((Float32, Float32, Float32, Float32))
def ld_shared_v4_f32(addr):
    return "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r", (Int32(addr),)


@ptx_op()
def st_shared_v2_f32(addr, a, b):
    return "st.shared.v2.f32 [$0], {$1, $2};", "r,f,f", (Int32(addr), Float32(a), Float32(b))


@ptx_op()
def st_shared_u8(addr, v):
    return "st.shared.u8 [$0], $1;", "r,r", (Int32(addr), Uint32(v))


@ptx_op()
def bar_named(bid, n):
    return f"bar.sync {bid}, {n};", "", ()


@ptx_op()
def mbarrier_arrive_remote(remote_bar):
    """Arrive on a peer CTA's mbarrier (mapa-ed shared::cluster address), default semantics."""
    return "mbarrier.arrive.shared::cluster.b64 _, [$0];", "r", (Uint32(remote_bar),)


# ------------------------------------------------------------------ tcgen05


def idesc_mxf8(m: int, n: int) -> int:
    """kind::mxf8f6f4 block_scale: E4M3 x E4M3, K-major, UE8M0 scales (bit 23), N >> 3 at 17, M >> 4 at 24."""
    return ((m >> 4) << 24) | ((n >> 3) << 17) | (1 << 23)


def _sf_ids(kk: int) -> int:
    return (kk << 29) | (kk << 4)


@ptx_op()
def cp_sf(lead, taddr, desc):
    """One 512-B scale atom (32 rows x 16 B, multicast to the 4 lane quarters) smem -> TMEM by the leader lane."""
    code = "{ .reg .pred e; setp.ne.b32 e, $0, 0; @e " + _CP_SF + " [$1], $2; }"
    return code, "r,r,l", (Int32(lead), Uint32(taddr), Uint64(desc))


def _okb_code(bstep: int, commit: bool):
    """$0 lead, $1 d, $2 a desc (SW128 128x128 B weight block), $3 b desc (no-swizzle B, K-block start), $4 sfa TMEM,
    $5 sfb TMEM, $6 accumulate flag of MMA 0, $7 idesc, $8 SFB atom desc, $9 slot-empty bar. A advances 32 B per MMA
    (2 desc units), B 2 K-cores (bstep desc units)."""
    lines = ["{", ".reg .pred e, pa, pt;", ".reg .b64 a<4>, b<4>;", ".reg .b32 id<4>;",
             "setp.ne.b32 e, $0, 0;", "setp.ne.b32 pa, $6, 0;", "setp.eq.b32 pt, 0, 0;",
             f"@e {_CP_SF} [$5], $8;"]
    for kk in range(4):
        lines.append(f"add.s64 a{kk}, $2, {2 * kk}; add.s64 b{kk}, $3, {bstep * kk}; add.u32 id{kk}, $7, "
                     f"{_sf_ids(kk)};")
    for kk in range(4):
        p = "pa" if kk == 0 else "pt"
        lines.append(f"@e {_MMA_MX} [$1], a{kk}, b{kk}, id{kk}, [$4], [$5], {p};")
    if commit:
        lines.append(f"@e {_COMMIT} [$9];")
    lines.append("}")
    return "\n".join(lines)


@ptx_op()
def okb_burst(lead, d, a, b, sfa, sfb, acc, idesc, cpb, bar, *, bstep: int, commit: bool = True):
    return (_okb_code(bstep, commit), "r,r,l,l,r,r,r,r,l,r",
            (Int32(lead), Uint32(d), Uint64(a), Uint64(b), Uint32(sfa), Uint32(sfb), Int32(acc), Uint32(idesc),
             Uint64(cpb), Uint32(bar)))


@ptx_op()
def tc_commit(lead, bar):
    code = "{ .reg .pred e; setp.ne.b32 e, $0, 0; @e " + _COMMIT + " [$1]; }"
    return code, "r,r", (Int32(lead), Uint32(bar))


# ------------------------------------------------------------------ stock MXFP8 quantization (sglang mxfp8.cuh)


@ptx_arith((Uint32, Float32))
def ue8m0_stock(amax):
    """sglang device::mxfp8::ue8m0_scale_from_amax: n = amax * fl(1/448); sf = 0 if n <= 0 else min(exp(n) + bump,
    254) with bump = mantissa != 0 and not (exp == 0 and mantissa <= 0x400000); inv = 0 if sf == 0 else
    bits((254 - sf) << 23)."""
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


@ptx_arith(Uint32)
def e4m3_byte(x, inv):
    """E4M3 byte (RN, satfinite) of fl(x * inv) in bits 0-7 (stock: cast<fp8_e4m3_t>(val * inv_scale))."""
    code = ("{ .reg .f32 s, z; .reg .b16 p; mul.rn.f32 s, $1, $2; mov.f32 z, 0f00000000; "
            "cvt.rn.satfinite.e4m3x2.f32 p, z, s; cvt.u32.u16 $0, p; and.b32 $0, $0, 255; }")
    return code, "=r,f,f", (Float32(x), Float32(inv))


@ptx_arith(Float32)
def bf16_round(x):
    """__bfloat162float(__float2bfloat16_rn(x))."""
    code = "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.f32.bf16 $0, h; }"
    return code, "=f,f", (Float32(x),)


@ptx_arith(Uint32)
def pack_bf16x2(lo, hi):
    """BF16x2 word, ``lo`` (RN) in bits 0-15, ``hi`` in bits 16-31."""
    return "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", (Float32(lo), Float32(hi))


# ------------------------------------------------------------------ S3 (back_tc.py): plane push, epochs, bf16 staging


@ptx_op()
def st_shared_bf16(addr, x):
    """bf16 (RN, = __float2bfloat16_rn) of ``x`` to shared memory."""
    return "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.shared.b16 [$0], h; }", "r,f", (Int32(addr), Float32(x))


@ptx_op(Uint32)
def ld_relaxed_u32(addr):
    return "ld.relaxed.gpu.global.u32 $0, [$1];", "=r,l", (Int64(addr),)


@ptx_op(Int64)
def ld_u64(addr):
    return "ld.global.u64 $0, [$1];", "=l,l", (Int64(addr),)


@ptx_op()
def red_add_u64(addr, v):
    return "red.relaxed.gpu.global.add.u64 [$0], $1;", "l,l", (Int64(addr), Int64(v))


@ptx_arith(Uint32)
def lamport_word(w):
    """sglang VecLamport<bf16>::clear_pos_zero on one 32-bit word: 0 -> 0x00008000 (-0.0 in the low bf16)."""
    return "{ .reg .pred p; setp.eq.u32 p, $1, 0; selp.b32 $0, 0x8000, $1, p; }", "=r,r", (Uint32(w),)


@ptx_op()
def st_relaxed_sys_v4(addr, a, b, c, d):
    """sglang distributed::ptx::st_relaxed_16B."""
    return ("st.relaxed.sys.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r",
            (Int64(addr), Uint32(a), Uint32(b), Uint32(c), Uint32(d)))


@ptx_op()
def st_multimem_v4(addr, a, b, c, d):
    """sglang distributed::ptx::st_multimem_16B (the bits as 4 x f32)."""
    return ("multimem.st.weak.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r",
            (Int64(addr), Uint32(a), Uint32(b), Uint32(c), Uint32(d)))
