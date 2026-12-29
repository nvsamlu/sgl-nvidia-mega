# SPDX-License-Identifier: Apache-2.0
"""depmk-1 DEP-S2 stage A: the DEP back pair (persist/dep_back.py; H64, attention TP 1) vs the served stock pair, real
layer weights, 1 GPU.

Stock (forward_mla, DEP decode under capture): rows <= 8 bf16_bmm_small_m_mxfp8 -> FlashInfer cute-dsl MXFP8 GEMM with
the swizzled input scales; rows 9-16 bf16 bmm (nvjet, out = the [rows, 64, 256] view) -> FlashInfer mxfp8_quantize +
the same GEMM.
Exactness: rows 1..16: X / XS (the MXFP8 o_proj operand the V role hands over) vs bf16_bmm_small_m_mxfp8 (run on 8-row
slices above 8 rows), Y vs the stock GEMM on that operand (bitwise expected everywhere), Y vs the served stock path
(= the same at rows <= 8; nvjet + FlashInfer quantize above: Q2 stats); repeated eager calls, CUDA-graph replays, a
strided input view, the phase counter.
Timing: CUDA graph of L layers [attention stand-in (spin, SPIN_CTAS CTAs, PDL trigger late = stock attention or early)
-> back pair -> stock add + RMSNorm -> router tiny GEMM], distinct weights per layer, L2 flushed before each replay;
slope L1 -> L2; stock then dep, then reversed. Optional in-kernel stamps (per-CTA globaltimer).

  python3 bench_depmk_back.py --rows 1 4 8 12 16 --time-rows 8 16 --out FILE
"""

import argparse
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_plmk_pingpong import load_layer  # noqa: E402

HEADS = 64


def build_spin():
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64, Uint8, Uint64

    from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_core as core
    from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_sys as sys_ops

    from cutlass.memory import SmemAllocator

    class Spin:
        def __init__(self, ctas, late, smem):
            self.ctas, self.late, self.smem = ctas, late, smem

        @cute.jit
        def __call__(self, ns: Int64, stamps: Int64, stream: cuda.CUstream):
            self.kernel(ns, stamps).launch(grid=[self.ctas, 1, 1], block=[128, 1, 1], stream=stream)

        @cute.kernel
        def kernel(self, ns: Int64, stamps: Int64):
            t, _, _ = cute.arch.thread_idx()
            b, _, _ = cute.arch.block_idx()
            if cutlass.const_expr(self.smem > 0):
                # occupy the SM like the real attention (1 CTA/SM, big smem): no co-resident DepBack CTA
                sm = SmemAllocator().allocate_tensor(Uint8, cute.make_layout(self.smem), 1024)
                if Int32(t) == Int32(1 << 20):
                    sm[0] = Uint8(0)
            if cutlass.const_expr(not self.late):
                core.pdl_launch_dependents()
            t0 = sys_ops.globaltimer()
            t1 = sys_ops.globaltimer()
            while t1 - t0 < Uint64(ns):
                t1 = sys_ops.globaltimer()
            if (Int32(t) == Int32(0)) & (Int32(b) == Int32(0)):
                core.st_global_u64(stamps, sys_ops.globaltimer())

    z = Int64(0)
    s0 = cuda.CUstream(0)
    return lambda ctas, late, smem=0: cute.compile(Spin(ctas, late, smem), z, z, s0)


def unswizzle_sf(sf, rows, ncols):
    """FlashInfer 128x4 swizzled scale bytes (first 128-row tile) -> [rows, ncols] u8."""
    m = torch.arange(rows, device=sf.device)[:, None]
    k = torch.arange(ncols, device=sf.device)[None, :]
    off = (k // 4) * 512 + (m % 32) * 16 + (m // 32) * 4 + k % 4
    return sf.view(torch.uint8).reshape(-1)[off]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 6, 8, 9, 12, 16])
    ap.add_argument("--model", default="/model")
    ap.add_argument("--layer", type=int, default=30)
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 9])
    ap.add_argument("--time-rows", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--spin-us", type=float, default=10.0)
    ap.add_argument("--spin-ctas", type=int, default=9)
    ap.add_argument("--spin-smem", type=int, default=0, help="bytes of smem per spin CTA (200000: 1 CTA/SM)")
    ap.add_argument("--early", action="store_true", help="also time with an early-trigger attention stand-in")
    ap.add_argument("--nv", type=int, default=None)
    ap.add_argument("--ns", type=int, default=None)
    ap.add_argument("--nbs", type=int, default=4)
    ap.add_argument("--ko", type=int, default=4, help="O slots in flight until X chunk 0 (0: no gate)")
    ap.add_argument("--vfirst", type=int, default=1, help="1: V CTAs take the first block indices")
    ap.add_argument("--sv", type=int, default=None)
    ap.add_argument("--stamp", action="store_true")
    ap.add_argument("--no-time", action="store_true")
    ap.add_argument("--no-exact", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import cuda.bindings.driver as cuda
    from cutlass import Int64

    from sgl_nvidia_mega.glm5_4.sm103.persist import dep_back as DB

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    res = []

    def emit(rec):
        print(json.dumps(rec), flush=True)
        res.append(rec)
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)

    from flashinfer import block_scale_interleave
    from flashinfer.autotuner import autotune

    from sglang.kernels.ops.gemm.bf16_bmm_small_m import (
        bf16_bmm_small_m,
        bf16_bmm_small_m_mxfp8,
        can_use_bf16_bmm_small_m,
        can_use_bf16_bmm_small_m_mxfp8,
    )
    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
    from sglang.kernels.ops.layernorm.norm import fused_add_rmsnorm
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_blockscaled_linear

    R = DB.DepRunner(dev, nv=a.nv, ns=a.ns, nbs=a.nbs, sv=a.sv, ko=a.ko, vfirst=bool(a.vfirst))
    emit(dict(gpu=props.name, sms=props.multi_processor_count, l2_mb=props.L2_cache_size / 2**20,
              cfg8=R.cfg(8).desc(), cfg16=R.cfg(16).desc(), layer=a.layer))
    wv, wo_u8, so_u8 = load_layer(a.model, a.layer, HEADS, dev)
    so_il = block_scale_interleave(so_u8.contiguous()).contiguous()
    wo_f8 = wo_u8.view(torch.float8_e4m3fn)
    wvT = wv.transpose(1, 2)  # [64, 512, 256] view = the server's w_vc
    R.check_weights(wo_u8, so_il, wv)
    gen = torch.Generator(device="cpu").manual_seed(7)

    def gemm(v8, vs):
        return flashinfer_mxfp8_blockscaled_linear(v8, wo_f8, so_il, input_scale=vs, output_dtype=torch.bfloat16,
                                                   backend="cute-dsl")

    def stock_pair(x, wvT_, wo_, so_):
        """The served pair (forward_mla under capture)."""
        rows = x.shape[0]
        if can_use_bf16_bmm_small_m_mxfp8(x, wvT_):
            v8, vs = bf16_bmm_small_m_mxfp8(x, wvT_)
            return flashinfer_mxfp8_blockscaled_linear(v8, wo_, so_, input_scale=vs, output_dtype=torch.bfloat16,
                                                       backend="cute-dsl")
        v = torch.empty(rows, HEADS * 256, dtype=torch.bfloat16, device=dev)
        ov = v.view(rows, HEADS, 256)
        if can_use_bf16_bmm_small_m(x, wvT_):
            bf16_bmm_small_m(x, wvT_, out=ov)
        else:
            torch.bmm(x.transpose(0, 1), wvT_, out=ov.transpose(0, 1))
        return flashinfer_mxfp8_blockscaled_linear(v, wo_, so_, output_dtype=torch.bfloat16, backend="cute-dsl")

    def ref_operand(x):
        """The MXFP8 operand with bf16_bmm_small_m_mxfp8's arithmetic, 8 rows at a time: (v8 [rows, 16384] u8,
        scales [rows, 512] u8, swizzled scales for the GEMM)."""
        rows = x.shape[0]
        q, s = [], []
        for r0 in range(0, rows, 8):
            xx = x[r0:r0 + 8].contiguous()
            v8, vs = bf16_bmm_small_m_mxfp8(xx, wvT)
            q.append(v8.view(torch.uint8))
            s.append(unswizzle_sf(vs, xx.shape[0], 512))
        q = torch.cat(q)
        s = torch.cat(s)
        pad = torch.zeros(128, 512, dtype=torch.uint8, device=dev)
        pad[:rows] = s
        return q, s, block_scale_interleave(pad).contiguous()

    def tok_of(rows):
        return 8 if rows <= 8 else 16

    def mkx(rows):
        # per-head magnitudes spread over ~2^±3 so the MXFP8 block scales vary
        hs = torch.exp2(torch.randint(-3, 4, (1, HEADS, 1), generator=gen).float())
        return (torch.randn(rows, HEADS, 512, generator=gen) * hs * 0.25).to(torch.bfloat16).to(dev)

    def used_phase():
        return ((int(R.xctr.item()) >> 32) - 1) & 1

    # FlashInfer tactics as the server's warmup autotune picks them
    with autotune(True):
        for rows in sorted(set(a.rows + a.time_rows)):
            stock_pair(mkx(rows), wvT, wo_f8, so_il)
    torch.cuda.synchronize()
    # which kernels the stock pair launches (names, grids)
    for rows in a.time_rows:
        try:
            from torch.profiler import ProfilerActivity, profile
            x = mkx(rows)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                stock_pair(x, wvT, wo_f8, so_il)
                torch.cuda.synchronize()
            import tempfile
            tf = tempfile.mktemp(suffix=".json")
            prof.export_chrome_trace(tf)
            evs = [e for e in json.load(open(tf))["traceEvents"] if e.get("cat") == "kernel"]
            evs.sort(key=lambda e: e["ts"])
            emit({"rows": rows, "arm": "stock_kernels",
                  "k": [[e["name"][:90], e.get("args", {}).get("grid"), round(e["dur"], 2)] for e in evs]})
        except Exception as ex:  # noqa: BLE001
            emit({"rows": rows, "arm": "stock_kernels", "error": repr(ex)[-300:]})

    ok_all = True
    if not a.no_exact:
        ex = {"rows": {}}
        try:
            for rows in a.rows:
                tok = tok_of(rows)
                x = mkx(rows)
                d = {}
                q_ref, s_ref, s_ref_sw = ref_operand(x)
                y_ref = gemm(q_ref.view(torch.float8_e4m3fn), s_ref_sw)
                y_srv = stock_pair(x, wvT, wo_f8, so_il)
                y = torch.full((rows, 6144), -1, dtype=torch.bfloat16, device=dev)
                R.run(tok, wo_u8, so_il, wv, x, rows, y)
                torch.cuda.synchronize()
                ph = used_phase()
                xq = R.xb[ph].view(16, 16384)[:rows]
                xs = R.xsb[ph].view(512, 32)[:, :rows].t()
                d["x_eq"] = bool(torch.equal(xq, q_ref))
                d["xs_eq"] = bool(torch.equal(xs, s_ref))
                if not d["x_eq"]:
                    bad = (xq != q_ref)
                    d["x_ndiff"] = int(bad.sum())
                    d["x_bad_groups"] = sorted(set((bad.nonzero()[:, 1] // 32).tolist()))[:12]
                if not d["xs_eq"]:
                    d["xs_ndiff"] = int((xs != s_ref).sum())
                d["y_eq_ref"] = bool(torch.equal(y.view(torch.int16), y_ref.view(torch.int16)))
                d["y_eq_srv"] = bool(torch.equal(y.view(torch.int16), y_srv.view(torch.int16)))
                yf, yr, ys = y.float(), y_ref.float(), y_srv.float()
                den = yr.abs().max().item() + 1e-30
                d["y_maxrel_ref"] = round((yf - yr).abs().max().item() / den, 6)
                d["y_maxrel_srv"] = round((yf - ys).abs().max().item() / den, 6)
                d["srv_vs_ref_maxrel"] = round((ys - yr).abs().max().item() / den, 6)
                d["y_eqfrac_srv"] = round(float((y.view(torch.int16) == y_srv.view(torch.int16)).float().mean()), 6)
                if not d["y_eq_ref"]:
                    diff = (y.view(torch.int16) != y_ref.view(torch.int16))
                    d["y_ndiff"] = int(diff.sum())
                    d["y_bad_rows"] = sorted(set(diff.nonzero()[:, 0].tolist()))[:16]
                    d["y_bad_cols128"] = sorted(set((diff.nonzero()[:, 1] // 128).tolist()))[:16]
                # strided input view ([rows, 64, 576][..., :512])
                xb_ = torch.zeros(rows, HEADS, 576, dtype=torch.bfloat16, device=dev)
                xb_[:, :, :512] = x
                y2 = torch.empty_like(y)
                R.run(tok, wo_u8, so_il, wv, xb_[:, :, :512], rows, y2)
                torch.cuda.synchronize()
                d["strided_eq"] = bool(torch.equal(y2.view(torch.int16), y_ref.view(torch.int16)))
                print(json.dumps({"rows": rows, **d}), flush=True)
                ex["rows"][rows] = d
                ok_all &= d["x_eq"] and d["xs_eq"] and d["y_eq_ref"] and d["strided_eq"]
            # repeated calls: eager then graph; the X phase flips every call
            rows = 12
            x = mkx(rows)
            q_ref, s_ref, s_ref_sw = ref_operand(x)
            y_ref = gemm(q_ref.view(torch.float8_e4m3fn), s_ref_sw)
            y = torch.empty(rows, 6144, dtype=torch.bfloat16, device=dev)
            c0 = int(R.xctr.item())
            rep = []
            for i in range(5):
                y.zero_()
                R.run(16, wo_u8, so_il, wv, x, rows, y)
                torch.cuda.synchronize()
                rep.append(bool(torch.equal(y.view(torch.int16), y_ref.view(torch.int16))))
            x6 = x[:6].contiguous()
            q6, s6, s6sw = ref_operand(x6)
            y6_ref = gemm(q6.view(torch.float8_e4m3fn), s6sw)
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            yb = torch.empty(rows + 6, 6144, dtype=torch.bfloat16, device=dev)
            with torch.cuda.stream(s):
                with torch.cuda.graph(g, stream=s):
                    R.run(16, wo_u8, so_il, wv, x, rows, yb[:rows])
                    R.run(8, wo_u8, so_il, wv, x6, 6, yb[rows:])
            torch.cuda.current_stream().wait_stream(s)
            grep = []
            for i in range(5):
                yb.zero_()
                g.replay()
                torch.cuda.synchronize()
                grep.append(bool(torch.equal(yb[:rows].view(torch.int16), y_ref.view(torch.int16)))
                            and bool(torch.equal(yb[rows:].view(torch.int16), y6_ref.view(torch.int16))))
            c1 = int(R.xctr.item())
            ex["repeat_eager_eq"] = rep
            ex["repeat_graph_eq"] = grep
            ex["counter_ok"] = (c1 >> 32) - (c0 >> 32) == 15 and (c1 & 0xFFFFFFFF) == 0
            ok_all &= all(rep) and all(grep) and ex["counter_ok"]
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            ex["error"] = repr(e)[-2000:]
            ok_all = False
        ex["bitwise_all"] = ok_all
        emit(dict(arm="exact", **ex))

    if a.no_time:
        return

    # ---------------- timing: graph of L layers [spin -> back pair -> add + RMSNorm -> router], slope over L
    mk_spin = build_spin()
    spin = {False: mk_spin(a.spin_ctas, True, a.spin_smem), True: mk_spin(a.spin_ctas, False, a.spin_smem)}
    sbuf = torch.zeros(8, dtype=torch.int64, device=dev)
    sp = Int64(sbuf.data_ptr())
    ns = Int64(int(a.spin_us * 1000))
    flush = torch.ones(2 * props.L2_cache_size // 8, dtype=torch.int64, device=dev)
    LM = max(a.layers)
    s_wo = [wo_f8.clone() for _ in range(LM)]
    s_so = [so_il.clone() for _ in range(LM)]
    s_wv = [wv.clone().transpose(1, 2) for _ in range(LM)]
    w_norm = [(1.0 + 0.1 * torch.randn(6144, generator=gen)).bfloat16().to(dev) for _ in range(LM)]
    w_rt = [(0.02 * torch.randn(256, 6144, generator=gen)).bfloat16().to(dev) for _ in range(LM)]
    logits = torch.empty(16, 256, dtype=torch.float32, device=dev)
    ybuf = torch.empty(16, 6144, dtype=torch.bfloat16, device=dev)
    resid = torch.zeros(16, 6144, dtype=torch.bfloat16, device=dev)

    def cs():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def tm(g):
        vals = []
        for _ in range(a.iters):
            flush.add_(1)
            st = torch.cuda.Event(enable_timing=True)
            en = torch.cuda.Event(enable_timing=True)
            st.record()
            g.replay()
            en.record()
            torch.cuda.synchronize()
            vals.append(st.elapsed_time(en) * 1000)
        return statistics.median(vals)

    def graph(fn):
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
            torch.cuda.synchronize()
            with torch.cuda.graph(g, stream=s):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        return g

    for rows in a.time_rows:
        tok = tok_of(rows)
        x = mkx(rows)
        rs = resid[:rows]
        lg = logits[:rows]

        def layer_tail(y, l):
            fused_add_rmsnorm(y, rs, w_norm[l], 1e-5)
            tiny_gemm_bf16(y, w_rt[l], out=lg)

        def arm_stock(L, early):
            for l in range(L):
                spin[early](ns, sp, cs())
                y = stock_pair(x, s_wv[l], s_wo[l], s_so[l])
                layer_tail(y, l)

        def arm_dep(L, early):
            for l in range(L):
                spin[early](ns, sp, cs())
                R.run(tok, s_wo[l], s_so[l], s_wv[l].transpose(1, 2), x, rows, ybuf[:rows])
                layer_tail(ybuf[:rows], l)

        def arm_spin(L, early):
            for l in range(L):
                spin[early](ns, sp, cs())

        modes = [False, True] if a.early else [False]
        for early in modes:
            rec = {}
            order = (("stock", arm_stock), ("dep", arm_dep), ("spin", arm_spin), ("dep", arm_dep),
                     ("stock", arm_stock))
            for i, (name, fn) in enumerate(order):
                t = {}
                for L in a.layers:
                    g = graph(lambda L=L, fn=fn: fn(L, early))
                    tm(g)
                    t[L] = tm(g)
                    del g
                l1, l2 = min(a.layers), max(a.layers)
                key = name if name not in rec else name + "_rep"
                rec[key] = round((t[l2] - t[l1]) / (l2 - l1), 3)
                rec[key + "_L"] = {k: round(v, 2) for k, v in t.items()}
            rec["saving_us_per_layer"] = round((rec["stock"] + rec["stock_rep"] - rec["dep"] - rec["dep_rep"]) / 2, 3)
            rec["stock_back_us"] = round((rec["stock"] + rec["stock_rep"]) / 2 - rec["spin"], 3)
            rec["dep_back_us"] = round((rec["dep"] + rec["dep_rep"]) / 2 - rec["spin"], 3)
            emit(dict(arm="time", rows=rows, tok=tok, early=early, **rec))

        if a.stamp:
            # per-CTA timeline of one dep call after the spin (globaltimer ns; relative to the min post-PDL-wait
            # stamp): 0 start, 1 ready (cluster sync), 2 post-wait, 3 O first chunk / V first unit, 4 O polls done /
            # V done, 5 O accumulator full, 6 O Y written, 7 end
            R.kernel(tok, True)
            for early in modes:
                g = graph(lambda early=early: (spin[early](ns, sp, cs()),
                                               R.run(tok, s_wo[0], s_so[0], s_wv[0].transpose(1, 2), x, rows,
                                                     ybuf[:rows], stamp=True)))
                tl = []
                for _ in range(5):
                    flush.add_(1)
                    R.stamps.zero_()
                    g.replay()
                    torch.cuda.synchronize()
                    st = R.stamps.view(-1, DB.NSTAMP).cpu().double()
                    t0 = st[:, 2].min()
                    rel = (st - t0) / 1000.0
                    o, v = (rel[R.nv:], rel[:R.nv]) if a.vfirst else (rel[:DB.NO], rel[DB.NO:])
                    tl.append({"o_start_med": o[:, 0].median().item(), "o_start_max": o[:, 0].max().item(),
                               "v_start_max": v[:, 0].max().item(), "o_first_chunk_max": o[:, 3].max().item(),
                               "v_first_max": v[:, 3].max().item(), "o_ready_med": o[:, 1].median().item(),
                               "o_wait_max": o[:, 2].max().item(), "o_first_chunk_med": o[:, 3].median().item(),
                               "o_polls_done_max": o[:, 4].max().item(), "o_accf_med": o[:, 5].median().item(),
                               "o_accf_max": o[:, 5].max().item(), "o_y_max": o[:, 6].max().item(),
                               "o_end_max": o[:, 7].max().item(), "v_start_med": v[:, 0].median().item(),
                               "v_first_med": v[:, 3].median().item(), "v_done_med": v[:, 4].median().item(),
                               "v_done_max": v[:, 4].max().item(),
                               "spin_end": (float(sbuf[0].item()) - t0.item()) / 1000})
                keys = tl[0].keys()
                emit(dict(arm="stamps", rows=rows, tok=tok, early=early,
                          **{k: round(statistics.median(d[k] for d in tl), 2) for k in keys}))

if __name__ == "__main__":
    main()
