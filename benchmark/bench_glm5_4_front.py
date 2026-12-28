# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Stage-1 front unit (sgl_nvidia_mega/glm5_4/sm103/attention/front.py): correctness against a torch model of the
same math, and its critical path after the hop.

Timing: a stand-in for the hop (``Spin``: 24 CTAs that trigger their dependents at once, then spin ``--hop-us``) is
followed by the front kernel launched with PDL, so the front's weight bulk copies overlap the stand-in as they would
overlap the real hop. Reported (device globaltimer stamps, median over iterations): post = front done - stand-in done
(the critical path the unit adds after the hop), q_a ready and head ready (phase marks), and ``alone`` = the front
without a stand-in (weight loads exposed). Arms: L2 cold (read-only flush of 2 x L2 before each iteration) and warm.
Also a CUDA-graph event measure: (flush, spin, front) x N minus (flush, spin) x N.

Stock reference at TP4 (in-server profile, critical-path exclusive): 13.7 us at R=4, 15.3 us at R=16.

--list-keys DIR prints the checkpoint's tensor names, dtypes and shapes for one layer's attention (for the real-weight
exactness pass).
"""



import argparse
import json
import statistics
import sys

import torch


def list_keys(model_dir: str, layer: int):
    import os

    from safetensors import safe_open

    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    pref = f"layers.{layer}."
    keys = sorted(k for k in wm if pref in k and "visual" not in k and ("attn" in k or "norm" in k))
    files = {}
    for k in keys:
        files.setdefault(wm[k], []).append(k)
    for f, ks in files.items():
        with safe_open(os.path.join(model_dir, f), "pt") as h:
            for k in ks:
                t = h.get_slice(k)
                print(f"{k}\t{t.get_dtype()}\t{t.get_shape()}")
    other = sorted({k.rsplit(".layers.", 1)[0] for k in wm if ".layers." in k})
    print("layer prefixes:", other)
    cfg = os.path.join(model_dir, "config.json")
    if os.path.exists(cfg):
        c = json.load(open(cfg))
        tc = c.get("text_config", c)
        print({k: tc.get(k) for k in ("rms_norm_eps", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim",
                                      "qk_rope_head_dim", "v_head_dim", "num_attention_heads", "rope_scaling",
                                      "rope_theta")})
        qc = c.get("quantization_config", tc.get("quantization_config")) or {}
        print("quantization_config:", {k: v for k, v in qc.items() if k != "modules_to_not_convert"})


def build_spin():
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64, Uint64

    from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_core as core
    from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_sys as sys_ops

    class Spin:
        @cute.jit
        def __call__(self, ns: Int64, stamps: Int64, stream: cuda.CUstream):
            self.kernel(ns, stamps).launch(grid=[24, 1, 1], block=[128, 1, 1], stream=stream)

        @cute.kernel
        def kernel(self, ns: Int64, stamps: Int64):
            t, _, _ = cute.arch.thread_idx()
            b, _, _ = cute.arch.block_idx()
            core.pdl_launch_dependents()
            t0 = sys_ops.globaltimer()
            t1 = sys_ops.globaltimer()
            while t1 - t0 < Uint64(ns):
                t1 = sys_ops.globaltimer()
            if (Int32(t) == Int32(0)) & (Int32(b) == Int32(0)):
                core.st_global_u64(stamps + Int64(40), sys_ops.globaltimer())

    return Spin()


def build_mma_rate(kind: str, chains: int = 4, per_iter: int = 32):
    """152 CTAs x 8 warps, each warp ``iters`` x ``per_iter`` back-to-back mma.sync (``chains`` independent
    accumulators): the legacy MMA rate of the SM (MACs per clock per SM = total MACs / time / clock / 152)."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint32

    from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_core as core

    class Rate:
        @cute.jit
        def __call__(self, out: Int64, iters: Int32, stream: cuda.CUstream):
            self.kernel(out, iters).launch(grid=[152, 1, 1], block=[256, 1, 1], stream=stream)

        @cute.kernel
        def kernel(self, out: Int64, iters: Int32):
            t, _, _ = cute.arch.thread_idx()
            acc = cute.make_rmem_tensor((chains, 4), Float32)
            for c in cutlass.range_constexpr(chains):
                for k in cutlass.range_constexpr(4):
                    acc[c, k] = Float32(0.0)
            a = (Uint32(t), Uint32(t) + Uint32(1), Uint32(t) + Uint32(2), Uint32(t) + Uint32(3))
            b = (Uint32(t) ^ Uint32(5), Uint32(t) ^ Uint32(9))
            for it in cutlass.range(iters, unroll=1):
                for u in cutlass.range_constexpr(per_iter // chains):
                    for c in cutlass.range_constexpr(chains):
                        cc = tuple(acc[c, k] for k in range(4))
                        if cutlass.const_expr(kind == "e4m3"):
                            cc = core.mma_m16n8k32_e4m3(a, b, cc)
                        else:
                            cc = core.mma_m16n8k16_bf16(a, b, cc)
                        for k in cutlass.range_constexpr(4):
                            acc[c, k] = cc[k]
            tot = Float32(0.0)
            for c in cutlass.range_constexpr(chains):
                for k in cutlass.range_constexpr(4):
                    tot = tot + acc[c, k]
            if tot == Float32(1.2345):
                core.st_global_f32(out, tot)

    return Rate()


def mma_rates(dev):
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    out = torch.zeros(4, device=dev)
    res = {}
    for kind, macs in (("e4m3", 16 * 8 * 32), ("bf16", 16 * 8 * 16)):
        k = cute.compile(build_mma_rate(kind), Int64(0), Int32(1), cuda.CUstream(0))
        cs = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        iters = 2000
        k(Int64(out.data_ptr()), Int32(10), cs)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        k(Int64(out.data_ptr()), Int32(iters), cs)
        e1.record()
        torch.cuda.synchronize()
        sec = e0.elapsed_time(e1) / 1000
        total = 152 * 8 * iters * 32 * macs
        res[kind] = {"us": round(sec * 1e6, 1), "mac_per_clk_per_sm": round(total / sec / 2.07e9 / 152, 1)}
    return res


def make_inputs(heads, rows_alloc, dev, seed=0):
    from sgl_nvidia_mega.glm5_4.sm103.attention import front as F

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def e4m3(shape, std=1.0):
        v = torch.randn(shape, generator=gen) * std
        return v.to(torch.float8_e4m3fn).view(torch.uint8).to(dev)

    def scales(shape, lo, hi):
        return torch.randint(lo, hi + 1, shape, generator=gen, dtype=torch.int32).to(torch.uint8).to(dev)

    qb = heads * F.QKH
    d = {
        "x": e4m3((rows_alloc, F.H), 2.0),
        "x_sf": scales((rows_alloc, F.KB1), 122, 126),
        "w1": e4m3((F.NA, F.H), 2.0),
        "s1": scales((F.NA, F.KB1), 112, 116),
        "w3": e4m3((qb, F.QA), 2.0),
        "s3": scales((qb, F.KB3), 114, 118),
        "w_kc": (torch.randn((heads, F.NOPE, F.KVL), generator=gen) * 0.05).to(torch.bfloat16).to(dev),
        "gamma": (1.0 + 0.1 * torch.randn((F.QA,), generator=gen)).to(torch.bfloat16).to(dev),
        "gamma_kv": (1.0 + 0.1 * torch.randn((F.KVA,), generator=gen)).to(torch.bfloat16).to(dev),
    }
    # MRoPE: theta 8e6 over 32 pairs, sections [8, 12, 12] -> axis per pair; distinct t/h/w positions to exercise it
    inv = 8e6 ** (-torch.arange(0, 64, 2, dtype=torch.float64) / 64)
    pos = torch.arange(65536, dtype=torch.float64)[:, None] * inv[None]
    d["cos_sin"] = torch.cat([pos.cos(), pos.sin()], 1).to(torch.bfloat16).to(dev)
    axis = [0] * 8 + [1] * 12 + [2] * 12
    bits = sum(ax << (2 * j) for j, ax in enumerate(axis))
    d["axis"] = axis
    d["axis_bits"] = bits - ((bits >> 63) << 64)
    d["positions"] = torch.randint(1000, 60000, (3, rows_alloc), generator=gen, dtype=torch.int64).to(dev)
    d["loc"] = torch.randperm(4096, generator=gen)[:rows_alloc].to(torch.int64).to(dev)
    d["kv_buf"] = torch.zeros(4096, 576, dtype=torch.uint8, device=dev)
    return d


def load_real(d, model, layer, heads, dev):
    """Replace the weights with the checkpoint's (TP rank 0 heads)."""
    import os

    from safetensors import safe_open

    from sgl_nvidia_mega.glm5_4.sm103.attention import front as F

    wm = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
    pre = f"model.language_model.layers.{layer}.self_attn."

    def get(k):
        with safe_open(os.path.join(model, wm[pre + k]), "pt") as h:
            return h.get_tensor(pre + k).to(dev)

    d["w1"] = torch.cat([get("q_a_proj.weight"), get("kv_a_proj_with_mqa.weight")]).view(torch.uint8).contiguous()
    d["s1"] = torch.cat([get("q_a_proj.weight_scale_inv"), get("kv_a_proj_with_mqa.weight_scale_inv")]).view(
        torch.uint8).contiguous()
    nq = heads * F.QKH
    d["w3"] = get("q_b_proj.weight")[:nq].view(torch.uint8).contiguous()
    d["s3"] = get("q_b_proj.weight_scale_inv")[:nq].view(torch.uint8).contiguous()
    kvb = deq(get("kv_b_proj.weight").view(torch.uint8), get("kv_b_proj.weight_scale_inv").view(torch.uint8))
    d["w_kc"] = kvb.view(64, F.NOPE + 256, F.KVL)[:heads, : F.NOPE].to(torch.bfloat16).contiguous()
    d["gamma"] = get("q_a_layernorm.weight").to(torch.bfloat16)
    d["gamma_kv"] = get("kv_a_layernorm.weight").to(torch.bfloat16)
    return {"w1": list(d["w1"].shape), "w3": list(d["w3"].shape), "w_kc": list(d["w_kc"].shape)}


def deq(u8, sf):
    v = u8.view(torch.float8_e4m3fn).float()
    s = torch.pow(2.0, sf.float() - 127.0).repeat_interleave(32, dim=-1)
    return v * s


def reference_check(d, outs, rows, heads, eps):
    """Torch model of the kernel's math, each phase from the kernel's own previous output."""
    from sgl_nvidia_mega.glm5_4.sm103.attention import front as F

    res = {}
    x = deq(d["x"][:rows], d["x_sf"][:rows]).double()
    w1 = deq(d["w1"], d["s1"]).double()
    ref1 = (x @ w1.t()).float().to(torch.bfloat16)
    got1 = outs["qa"][:rows]
    res["qkv_a"] = cmp(got1, ref1)
    qa = got1[:, : F.QA].float()
    rstd = torch.rsqrt(qa.pow(2).mean(-1, keepdim=True) + eps)
    y = ((qa * d["gamma"].float()) * rstd).to(torch.bfloat16).float()  # stock: bf16((x * w) * r)
    blk = y.view(rows, F.KB3, 32)
    amax = blk.abs().amax(-1, keepdim=True)
    e = torch.ceil(torch.log2(amax / 448.0)).clamp(min=-126)
    e = torch.where(amax > 0, e, torch.full_like(e, -126))
    q8 = (blk / torch.pow(2.0, e)).to(torch.float8_e4m3fn).float() * torch.pow(2.0, e)
    w3 = deq(d["w3"], d["s3"]).double()
    ref3 = (q8.view(rows, F.QA).double() @ w3.t()).float().to(torch.bfloat16)
    got3 = outs["qb"][:rows]
    res["q_b"] = cmp(got3, ref3)
    qn = got3.view(rows, heads, F.QKH)[..., : F.NOPE].double()
    ref4 = torch.einsum("rhk,hkn->rhn", qn, d["w_kc"].double()).float().to(torch.bfloat16)
    got4 = outs["q"][:rows]
    res["absorb"] = cmp(got4, ref4)
    if "kv_buf" in outs:
        bf = torch.bfloat16

        def rope(x, r):  # x [rows, ..., 64] bf16 -> rotated bf16, stock rotate_pair
            j = torch.arange(32, device=x.device)
            ax = torch.tensor(d["axis"], device=x.device)
            p = d["positions"][ax[None, :], torch.arange(rows, device=x.device)[:, None]]  # [rows, 32]
            c = d["cos_sin"][p, j[None, :]].float()
            s_ = d["cos_sin"][p, 32 + j[None, :]].float()
            shape = [rows] + [1] * (x.dim() - 2) + [32]
            c, s_ = c.view(shape), s_.view(shape)
            x0, x1 = x[..., 0::2].float(), x[..., 1::2].float()
            t = (s_ * x1).to(bf).float()
            u = (c * x1).to(bf).float()
            o = torch.stack([(c * x0 - t).to(bf), (s_ * x0 + u).to(bf)], -1)
            return o.flatten(-2)

        kv = got1[:, F.QA: F.QA + F.KVA].float()
        rs = torch.rsqrt(kv.pow(2).mean(-1, keepdim=True) + eps)
        yk = ((kv * d["gamma_kv"].float()) * rs).to(bf).float().to(torch.float8_e4m3fn).view(torch.uint8)
        kr = rope(got1[:, F.QA + F.KVA:], None).float().to(torch.float8_e4m3fn).view(torch.uint8)
        row = outs["kv_buf"][d["loc"][:rows]]
        res["kv_nope_bytes_equal"] = round((row[:, : F.KVA] == yk).float().mean().item(), 4)
        res["kv_rope_bytes_equal"] = round((row[:, F.KVA:] == kr).float().mean().item(), 4)
        e4 = lambda u8: u8.view(torch.float8_e4m3fn).float()
        res["kv_row_max_rel"] = round(((e4(row[:, : F.KVA]) - e4(yk)).abs().max() / e4(yk).abs().max()).item(), 5)
        qr = rope(got3.view(rows, heads, F.QKH)[..., F.NOPE:], None)
        res["q_rope"] = cmp(outs["q_rope"][:rows], qr)
    return res


def cmp(got, ref):
    g, r = got.float(), ref.float()
    diff = (g - r).abs()
    scale = r.abs().max().item() or 1.0
    return {
        "max_rel": round(diff.max().item() / scale, 6),
        "exact_frac": round((got.view(torch.int16) == ref.view(torch.int16)).float().mean().item(), 4),
        "finite": bool(torch.isfinite(g).all().item()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, nargs="+", default=[16, 8])
    ap.add_argument("--rows", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--hop-us", type=float, default=8.0)
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--list-keys", default=None)
    ap.add_argument("--layer", type=int, default=30)
    ap.add_argument("--out", default=None)
    ap.add_argument("--mma-rate", action="store_true")
    ap.add_argument("--real-layer", type=int, default=None)
    ap.add_argument("--model", default="/model")
    a = ap.parse_args()

    if a.list_keys:
        try:
            list_keys(a.list_keys, a.layer)
        except Exception as ex:  # keep going to the kernel test
            print("list-keys failed:", repr(ex))

    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    from sgl_nvidia_mega.glm5_4.sm103.attention import front as F

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    l2 = props.L2_cache_size
    flush = torch.ones(2 * l2 // 8, dtype=torch.int64, device=dev)
    stream = torch.cuda.current_stream()
    cs = cuda.CUstream(stream.cuda_stream)
    z, one = Int64(0), Int32(1)
    spin = cute.compile(build_spin(), z, z, cuda.CUstream(0))
    if a.mma_rate:
        try:
            print(json.dumps({"mma_rate": mma_rates(dev)}), flush=True)
        except Exception as ex:
            import traceback

            traceback.print_exc()
            print(json.dumps({"mma_rate_error": repr(ex)[:300]}), flush=True)
    results = []

    for heads in a.heads:
        for rows in a.rows:
            max_rows = 8 if rows <= 8 else 16
            rec = {"heads": heads, "rows": rows, "max_rows": max_rows}
            try:
                import time

                t0 = time.time()
                kern = cute.compile(F.Front(heads=heads, max_rows=max_rows, eps=a.eps), *([z] * 9), one,
                                    z, z, one, z, z, z, one, z, z, z, cuda.CUstream(0))
                rec["compile_s"] = round(time.time() - t0, 1)
                d = make_inputs(heads, max_rows, dev)
                if a.real_layer is not None:
                    rec["real"] = load_real(d, a.model, a.real_layer, heads, dev)
                blob = F.pack_front_weights(d["w1"], d["s1"], d["w3"], d["s3"], d["w_kc"])
                qa = torch.zeros(max_rows, F.NA, dtype=torch.bfloat16, device=dev)
                qb = torch.zeros(max_rows, heads * F.QKH, dtype=torch.bfloat16, device=dev)
                qo = torch.zeros(max_rows, heads, F.KVL, dtype=torch.bfloat16, device=dev)
                cnt = torch.zeros(F.N_COUNTERS, dtype=torch.int32, device=dev)
                st = torch.zeros(F.N_STAMPS, dtype=torch.int64, device=dev)  # 5: stand-in end
                # the hop's swizzled scale atoms: [K/128][row % 32][row // 32][4]
                sw = torch.zeros(F.KB1 // 4, 32, 4, 4, dtype=torch.uint8, device=dev)
                for r in range(max_rows):
                    sw[:, r % 32, r // 32, :] = d["x_sf"][r].view(F.KB1 // 4, 4)
                args = [Int64(t.data_ptr()) for t in (blob, d["x"], sw, d["gamma"], qa, qb, qo, cnt, st)]
                qr = torch.zeros(max_rows, heads, F.ROPE, dtype=torch.bfloat16, device=dev)
                kv_args = [Int64(d["gamma_kv"].data_ptr()), Int64(d["kv_buf"].data_ptr()), Int32(576),
                           Int64(d["loc"].data_ptr()), Int64(-1), Int64(d["positions"].data_ptr()),
                           Int32(d["positions"].stride(0)), Int64(d["cos_sin"].data_ptr()), Int64(d["axis_bits"]),
                           Int64(qr.data_ptr())]

                def run_front():
                    kern(*args, Int32(rows), *kv_args, cs)

                run_front()
                torch.cuda.synchronize()
                rec["counters_reset"] = bool((cnt == 0).all().item())
                rec["check"] = reference_check(d, {"qa": qa, "qb": qb, "q": qo, "kv_buf": d["kv_buf"], "q_rope": qr},
                                               rows, heads, a.eps)
                # replay stability: a second launch gives the same bits
                q1 = qo.clone()
                run_front()
                torch.cuda.synchronize()
                rec["replay_bitwise"] = bool(torch.equal(q1, qo))

                hop_ns = Int64(int(a.hop_us * 1000))
                for arm, cold in (("cold", True), ("warm", False)):
                    post, qa_r, hd_r, wait_r, alone, marks = [], [], [], [], [], []
                    for it in range(a.iters + 3):
                        if cold:
                            flush.sum()
                            # in-server the hop has just written x: only the weights are cold
                            d["x"].sum()
                            sw.sum()
                        torch.cuda._sleep(int(300 * 2070))
                        spin(hop_ns, Int64(st.data_ptr()), cs)
                        run_front()
                        torch.cuda.synchronize()
                        s = st.tolist()
                        if it >= 3:
                            marks.append([(s[k] - s[5]) / 1000 for k in (1, 6, 7, 8, 9, 2, 10, 11, 12, 13, 14, 3, 4)])
                            post.append((s[4] - s[5]) / 1000)
                            wait_r.append((s[1] - s[5]) / 1000)
                            qa_r.append((s[2] - s[5]) / 1000)
                            hd_r.append((s[3] - s[5]) / 1000)
                        if cold:
                            flush.sum()
                            d["x"].sum()
                            sw.sum()
                        torch.cuda._sleep(int(100 * 2070))
                        run_front()
                        torch.cuda.synchronize()
                        s = st.tolist()
                        if it >= 3:
                            alone.append((s[4] - s[0]) / 1000)
                    rec[arm] = {
                        "post_us": round(statistics.median(post), 2),
                        "post_p90": round(sorted(post)[int(0.9 * len(post))], 2),
                        "wait_ret_us": round(statistics.median(wait_r), 2),
                        "qa_ready_us": round(statistics.median(qa_r), 2),
                        "head_ready_us": round(statistics.median(hd_r), 2),
                        "alone_us": round(statistics.median(alone), 2),
                        # CTA SPLIT: wait_ret, w1_landed, p1_mma, p1_reduced, p1_counted, qa_seen, qa_loaded,
                        # quantized, qb0_mma, qb1_mma, p3_done, head_seen, all_done (us after the stand-in)
                        "marks": [round(statistics.median(m[k] for m in marks), 2) for k in range(13)],
                    }
                # CUDA-graph event measure (cold): (flush, spin, front) x N minus (flush, spin) x N
                try:
                    n = 20

                    def body(with_front):
                        for _ in range(n):
                            flush.sum()
                            spin(hop_ns, Int64(st.data_ptr()), cs)
                            if with_front:
                                run_front()

                    times = {}
                    for wf in (True, False):
                        gr = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(gr):
                            body(wf)
                        gr.replay()
                        torch.cuda.synchronize()
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        vals = []
                        for _ in range(5):
                            e0.record()
                            gr.replay()
                            e1.record()
                            torch.cuda.synchronize()
                            vals.append(e0.elapsed_time(e1) * 1000 / n)
                        times[wf] = statistics.median(vals)
                    rec["graph_added_us"] = round(times[True] - times[False], 2)
                    rec["graph_base_us"] = round(times[False], 2)
                except Exception as ex:
                    rec["graph_error"] = repr(ex)[:300]
            except Exception as ex:
                import traceback

                traceback.print_exc()
                rec["error"] = repr(ex)[:500]
            print(json.dumps(rec), flush=True)
            results.append(rec)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
