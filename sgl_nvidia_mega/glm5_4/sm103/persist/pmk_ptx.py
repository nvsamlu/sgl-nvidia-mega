# SPDX-License-Identifier: Apache-2.0
"""PTX helpers of the pmk-1 persistent DEP32 layer kernel: one K-block's tcgen05 burst (MXFP8 block-scaled or BF16),
TMEM row loads, vector fp32 reductions to global memory, named barriers."""

from __future__ import annotations

from cutlass import Float32, Int32, Int64, Uint32, Uint64

from sgl_nvidia_mega.glm5_3.sm103.primitives.ptx_core import ptx_op

_MMA_MX = "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale"
_MMA_BF16 = "tcgen05.mma.cta_group::1.kind::f16"
_CP_SF = "tcgen05.cp.cta_group::1.32x128b.warpx4"
_COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"


def idesc_mxf8(m: int, n: int) -> int:
    """kind::mxf8f6f4 block_scale: E4M3 x E4M3 (formats 0), K-major, UE8M0 scales (bit 23), N >> 3 at 17, M >> 4 at
    24; per-MMA SFA id at bits 29-30, SFB id at bits 4-5."""
    return ((m >> 4) << 24) | ((n >> 3) << 17) | (1 << 23)


def idesc_bf16(m: int, n: int) -> int:
    """kind::f16: BF16 x BF16 -> FP32, K-major."""
    return (1 << 4) | (1 << 7) | (1 << 10) | ((n >> 3) << 17) | ((m >> 4) << 24)


def _sf_ids(kk: int) -> int:
    return (kk << 29) | (kk << 4)


def _kblock(mx: bool, rp: int, commit_b: bool):
    """One 128-B K-block: (mx) SFA + SFB atom copies; 4 MMAs M128 x N rp (K32 e4m3 / K16 bf16 = 32 B each).
    $0 lead, $1 d (TMEM acc), $2 a desc (SW128 weight block), $3 b desc (no-swizzle [kcore][rg][8][16] B block),
    $4 sfa TMEM, $5 sfb TMEM, $6 accumulate flag of the first MMA, $7 idesc, $8 weight-empty bar, $9 B-empty bar,
    $10 SFA atom desc, $11 SFB atom desc. A advances 32 B per MMA (2 desc units), B 2 K-cores = 2 x rp x 16 B."""
    bstep = (2 * rp * 16) >> 4
    lines = [
        "{",
        ".reg .pred e, pa, pt;",
        ".reg .b64 a<4>, b<4>;",
        ".reg .b32 id<4>;",
        "setp.ne.b32 e, $0, 0;",
        "setp.ne.b32 pa, $6, 0;",
        "setp.eq.b32 pt, 0, 0;",
    ]
    if mx:
        lines.append(f"@e {_CP_SF} [$4], $10;")
        lines.append(f"@e {_CP_SF} [$5], $11;")
    for kk in range(4):
        lines.append(f"add.s64 a{kk}, $2, {2 * kk}; add.s64 b{kk}, $3, {bstep * kk}; add.u32 id{kk}, $7, "
                     f"{_sf_ids(kk) if mx else 0};")
    for kk in range(4):
        p = "pa" if kk == 0 else "pt"
        if mx:
            lines.append(f"@e {_MMA_MX} [$1], a{kk}, b{kk}, id{kk}, [$4], [$5], {p};")
        else:
            lines.append(f"@e {_MMA_BF16} [$1], a{kk}, b{kk}, id{kk}, {p};")
    lines.append(f"@e {_COMMIT} [$8];")
    if commit_b:
        lines.append(f"@e {_COMMIT} [$9];")
    lines.append("}")
    return "\n".join(lines)


@ptx_op()
def kblock_burst(lead, d, a, b, sfa, sfb, acc, idesc, bar_w, bar_b, cpa, cpb, *, mx=True, rp=8, commit_b=True):
    code = _kblock(mx, rp, commit_b)
    ops = (
        Int32(lead),
        Uint32(d),
        Uint64(a),
        Uint64(b),
        Uint32(sfa),
        Uint32(sfb),
        Int32(acc),
        Uint32(idesc),
        Uint32(bar_w),
        Uint32(bar_b),
        Uint64(cpa),
        Uint64(cpb),
    )
    return code, "r,r,l,l,r,r,r,r,r,r,l,l", ops


@ptx_op()
def commit(lead, bar):
    code = "{ .reg .pred e; setp.ne.b32 e, $0, 0; @e " + _COMMIT + " [$1]; }"
    return code, "r,r", (Int32(lead), Uint32(bar))


def _tmem_rows(n8: int):
    lines = ["{", f".reg .b32 t<{n8}>;"]
    for t in range(n8):
        lines.append(f"add.u32 t{t}, ${8 * n8}, {8 * t};")
    for t in range(n8):
        regs = ", ".join(f"${8 * t + j}" for j in range(8))
        lines.append(f"tcgen05.ld.sync.aligned.32x32b.x8.b32 {{{regs}}}, [t{t}];")
    lines.append("tcgen05.wait::ld.sync.aligned;")
    lines.append("}")
    return "\n".join(lines)


def _mk_tmem_rows(n8):
    @ptx_op(tuple([Float32] * (8 * n8)))
    def f(taddr):
        return _tmem_rows(n8), ",".join(["=f"] * (8 * n8) + ["r"]), (Uint32(taddr),)

    return f


tmem_rows1 = _mk_tmem_rows(1)
tmem_rows2 = _mk_tmem_rows(2)
tmem_rows3 = _mk_tmem_rows(3)


@ptx_op()
def red_add_v4_f32(addr, a, b, c, d):
    return "red.global.add.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f", (
        Int64(addr), Float32(a), Float32(b), Float32(c), Float32(d))


@ptx_op()
def named_bar_sync(bid, count):
    return "bar.sync $0, $1;", "r,r", (Int32(bid), Int32(count))


@ptx_op()
def st_global_u64(addr, v):
    return "st.global.u64 [$0], $1;", "l,l", (Int64(addr), Uint64(v))


@ptx_op()
def st_global_v2_u64(addr, a, b):
    return "st.global.v2.u64 [$0], {$1, $2};", "l,l,l", (Int64(addr), Uint64(a), Uint64(b))
