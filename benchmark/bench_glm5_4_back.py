# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-5.4 back unit at TP8 (8 heads): glm54_back_attn (sparse MLA [+ window bank] + W_UV fold +
MXFP8 epilogue) vs stock SGLang (sparse_mla_decode_fp8 -> bf16_bmm_small_m_mxfp8), exactness vs an
FP32 reference and vs stock, and critical-path time (spin stand-in -> chain -> stamp kernel, L2-cold).
"""

import argparse
import json
import math
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 4, 6])
    ap.add_argument("--slots", type=int, default=262144)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--out", default=None)
    ap.add_argument("--real-layer", type=int, default=None, help="W_UV of this checkpoint layer (TP8 rank 0 heads)")
    ap.add_argument("--model", default="/model")
    ap.add_argument("--heads", type=int, default=8)
    a = ap.parse_args()

    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from bench_glm5_4_attn import Timer
    from sglang.kernels.ops.attention.glm_loop_fp8_sparse_decode import sparse_mla_decode_fp8
    from sglang.kernels.ops.gemm.bf16_bmm_small_m import bf16_bmm_small_m_mxfp8
    from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_sm100 import mxfp8_small_m_gemm_sm100

    from sgl_nvidia_mega.glm5_4.sm103.attention import back_attn as BA

    dev = torch.device("cuda")
    flush = torch.ones(2 * torch.cuda.get_device_properties(dev).L2_cache_size // 8, dtype=torch.int64, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(5)
    H = a.heads
    kv = (torch.randn(a.slots, 576, generator=gen) * 1.4).to(torch.float8_e4m3fn).to(dev)
    kvb = (torch.randn(a.slots // 4, 576, generator=gen) * 1.4).to(torch.float8_e4m3fn).to(dev)
    w_uv = (torch.randn(H, 512, 256, generator=gen) * 0.03).to(torch.bfloat16).to(dev)
    if a.real_layer is not None:
        import os

        from safetensors import safe_open

        wm = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
        k = f"model.language_model.layers.{a.real_layer}.self_attn.kv_b_proj.weight"
        with safe_open(os.path.join(a.model, wm[k]), "pt") as h:
            w = h.get_tensor(k).to(dev)
        with safe_open(os.path.join(a.model, wm[k + "_scale_inv"]), "pt") as h:
            sw = h.get_tensor(k + "_scale_inv").to(dev)
        wd = w.float() * torch.pow(2.0, sw.view(torch.uint8).float() - 127.0).repeat_interleave(32, dim=-1)
        wd = wd.view(64, 448, 512)[:H, 192:, :]  # [8, 256 v, 512 latent]
        w_uv = wd.transpose(1, 2).to(torch.bfloat16).contiguous()  # [8, 512, 256]
        print(json.dumps({"real_w_uv": k, "absmax": round(wd.abs().max().item(), 4),
                          "rms": round(wd.pow(2).mean().sqrt().item(), 5)}), flush=True)
    vb_proj = w_uv.transpose(1, 2).contiguous()
    w_uvk = vb_proj.transpose(1, 2)
    w_o = torch.randn(6144, 2048, generator=gen).to(torch.float8_e4m3fn).to(dev)
    w_os = torch.full((6144 * 64,), 120, dtype=torch.uint8, device=dev)
    sm_scale = 1.0 / math.sqrt(256)
    T = Timer()
    timed = T.run

    def deq_mx(qx, sx, rows):
        cols = qx.shape[1]
        cb = (cols // 32 + 3) // 4
        r = torch.arange(rows, device=dev).view(-1, 1)
        g = torch.arange(cols // 32, device=dev).view(1, -1)
        off = ((r >> 7) * cb + (g >> 2)) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3)
        e = sx.view(torch.uint8).reshape(-1)[off.reshape(-1)].view(rows, -1).float()
        return qx[:rows].float() * torch.exp2(e - 127).repeat_interleave(32, 1)

    results = []
    for rows in a.rows:
        rec = {"rows": rows, "heads": H}
        try:
            idx = torch.stack([torch.randperm(a.slots, generator=gen)[:2048] for _ in range(rows)]).int().to(dev)
            win = torch.stack([torch.randperm(a.slots // 4, generator=gen)[:128] for _ in range(rows)]).int()
            win[0, :5] = -1  # masked window slots
            win = win.to(dev)
            seq = torch.full((rows,), 1 << 20, dtype=torch.int32, device=dev)
            qb = torch.randn(rows, H, 576, generator=gen).to(torch.bfloat16).to(dev)
            q_nope, q_rope = qb[..., :512].contiguous(), qb[..., 512:].contiguous()

            def stock(dual):
                return sparse_mla_decode_fp8(q=q_nope, q_rope=q_rope, num_heads=H, kv_a=kv, idx_a=idx,
                                             kv_b=kvb if dual else None, idx_b=win if dual else None,
                                             sm_scale=sm_scale)

            def ref(dual):
                kg = kv[idx.long()].float()
                if dual:
                    wl = win.long()
                    kw = kvb[wl.clamp(min=0)].float()
                    kg = torch.cat([kg, kw], 1)
                sc = torch.einsum("rhd,rkd->rhk", qb.float(), kg) * sm_scale
                if dual:
                    mask = torch.cat([torch.zeros_like(idx, dtype=torch.bool), wl < 0], 1)
                    sc = sc.masked_fill(mask[:, None, :], float("-inf"))
                return torch.einsum("rhk,rkd->rhd", torch.softmax(sc, -1), kg[..., :512])

            def rel(x, r):
                return round(((x.float() - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item(), 6)

            for dual in (False, True):
                tag = "dual" if dual else "single"
                r = ref(dual)
                o_s = stock(dual)
                o_b = BA.decode(qb, kv, idx, seq, sm_scale, kv_b=kvb if dual else None, idx_b=win if dual else None)
                torch.cuda.synchronize()
                rec[f"{tag}_rms_stock"] = rel(o_s, r)
                rec[f"{tag}_rms_back"] = rel(o_b, r)
                rec[f"{tag}_max_back_vs_stock"] = round((o_b.float() - o_s.float()).abs().max().item(), 5)
                if H != 8:
                    continue
                # fold + MXFP8 vs stock (sparse -> bmm_mxfp8)
                qx_s, sx_s = bf16_bmm_small_m_mxfp8(o_s, w_uvk)
                q_out = torch.zeros(rows, 2048, dtype=torch.float8_e4m3fn, device=dev)
                sf_out = torch.zeros(BA.scale_rows(rows), dtype=torch.uint8, device=dev)
                f_b = BA.decode(q_nope, kv, idx, seq, sm_scale, kv_b=kvb if dual else None,
                                idx_b=win if dual else None, vb_proj=vb_proj, mx_out=(q_out, sf_out),
                                q_rope=q_rope)
                torch.cuda.synchronize()
                d_s = deq_mx(qx_s, sx_s, rows)
                d_b = deq_mx(q_out, sf_out, rows)
                f_ref = torch.einsum("rhd,hdv->rhv", r, w_uv.float()).reshape(rows, -1)
                rec[f"{tag}_fold_rms_stock_vs_ref"] = rel(d_s, f_ref)
                rec[f"{tag}_fold_rms_back_vs_ref"] = rel(d_b, f_ref)
                rec[f"{tag}_fold_bf16_vs_ref"] = rel(f_b, f_ref)
                rec[f"{tag}_sf_equal_frac"] = round((sx_s[:8192].view(torch.uint8) == sf_out[:8192]).float().mean().item(), 4)
                rec[f"{tag}_fp8_equal_frac"] = round((qx_s.view(torch.uint8) == q_out.view(torch.uint8)).float().mean().item(), 4)

            qo = torch.zeros(rows, 2048, dtype=torch.float8_e4m3fn, device=dev)
            so = torch.zeros(BA.scale_rows(rows), dtype=torch.uint8, device=dev)

            def back(dual, fold, gemm=False):
                def f():
                    BA.decode(qb, kv, idx, seq, sm_scale, kv_b=kvb if dual else None, idx_b=win if dual else None,
                              vb_proj=vb_proj if fold else None, mx_out=(qo, so) if fold else None, bf16_out=False)
                    if gemm:
                        mxfp8_small_m_gemm_sm100(qo, so, w_o, w_os, tok=8, stages=8, split_k=2)
                return f

            def stock_chain(dual, gemm=True):
                def f():
                    o = stock(dual)
                    qx, sx = bf16_bmm_small_m_mxfp8(o, w_uvk)
                    if gemm:
                        mxfp8_small_m_gemm_sm100(qx, sx, w_o, w_os, tok=8, stages=8, split_k=2)
                return f

            if H != 8:
                # 16 heads as 2R rows of 8 heads (each head half its own cluster); in-kernel this is row >> 1 for
                # the index lists, here the lists are pre-duplicated outside the timed call.
                q8 = qb.view(rows * 2, 8, 576)
                idx2 = idx.repeat_interleave(2, 0).contiguous()
                win2 = win.repeat_interleave(2, 0).contiguous()
                seq2 = seq.repeat_interleave(2, 0).contiguous()

                def split8(dual):
                    def f():
                        return BA.decode(q8, kv, idx2, seq2, sm_scale, kv_b=kvb if dual else None,
                                         idx_b=win2 if dual else None)
                    return f

                o8 = split8(True)().view(rows, H, 512)
                torch.cuda.synchronize()
                rec["split8_dual_rms"] = rel(o8, ref(True))
                rec["us_cold"] = {
                    "stock_attn": timed(lambda: stock(False), flush, a.iters),
                    "stock_attn_dual": timed(lambda: stock(True), flush, a.iters),
                    "back_attn": timed(back(False, False), flush, a.iters),
                    "back_attn_dual": timed(back(True, False), flush, a.iters),
                    "back_split8": timed(split8(False), flush, a.iters),
                    "back_split8_dual": timed(split8(True), flush, a.iters),
                }
                print(json.dumps(rec), flush=True)
                results.append(rec)
                continue
            for fn in (back(False, False), back(True, True, True), stock_chain(True)):
                fn()
            torch.cuda.synchronize()
            rec["us_cold"] = {
                "stock_attn": timed(lambda: stock(False), flush, a.iters),
                "stock_attn_dual": timed(lambda: stock(True), flush, a.iters),
                "back_attn": timed(back(False, False), flush, a.iters),
                "back_attn_dual": timed(back(True, False), flush, a.iters),
                "stock_attn_uvq": timed(stock_chain(False, False), flush, a.iters),
                "back_fold_mx": timed(back(False, True), flush, a.iters),
                "stock_attn_dual_uvq": timed(stock_chain(True, False), flush, a.iters),
                "back_fold_mx_dual": timed(back(True, True), flush, a.iters),
                "stock_chain_oproj": timed(stock_chain(False), flush, a.iters),
                "back_chain_oproj": timed(back(False, True, True), flush, a.iters),
                "stock_chain_dual_oproj": timed(stock_chain(True), flush, a.iters),
                "back_chain_dual_oproj": timed(back(True, True, True), flush, a.iters),
            }
            rec["us_warm"] = {
                "stock_attn_dual_uvq": timed(stock_chain(True, False), flush, a.iters, cold=False),
                "back_fold_mx_dual": timed(back(True, True), flush, a.iters, cold=False),
            }
        except Exception as ex:
            import traceback

            traceback.print_exc()
            rec["error"] = repr(ex)[:800]
        print(json.dumps(rec), flush=True)
        results.append(rec)
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
