# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Probe for the heads-64 / rows-32 generalization: 16-CTA cluster residency of the one-tile kernels, and stock GLM-5.4
sparse decode at 64 heads (attention-TP1, the DEP layout) over 1-36 rows, single and dual bank, critical-path us
(spin stand-in -> call -> stamp, L2-cold), plus stock W_UV bmm at 64 heads."""

import argparse
import json
import math
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 4, 12, 24, 32, 36])
    ap.add_argument("--slots", type=int, default=262144)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from bench_glm5_4_attn import Timer
    from sglang.kernels.ops.attention.glm_loop_fp8_sparse_decode import sparse_mla_decode_fp8

    from sgl_nvidia_mega.glm5_3.ll import sparse_mla as ll

    dev = torch.device("cuda")
    res = {"residency": {}}
    for kind, heads in (("one_tile", 8), ("one_tile", 16), ("fold", 8)):
        try:
            mod = ll.module(kind, heads)
            smem = int(mod.smem_bytes())
            res["residency"][f"{kind}_h{heads}"] = {"smem": smem,
                                                    "clusters": int(mod.max_active_clusters(smem))}
            for extra in (232448,):
                res["residency"][f"{kind}_h{heads}"][f"clusters_at_{extra}"] = int(mod.max_active_clusters(extra))
        except Exception as ex:
            res["residency"][f"{kind}_h{heads}"] = repr(ex)[:300]
    print(json.dumps(res), flush=True)
    flush = torch.ones(2 * torch.cuda.get_device_properties(dev).L2_cache_size // 8, dtype=torch.int64, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(7)
    kv = (torch.randn(a.slots, 576, generator=gen) * 1.4).to(torch.float8_e4m3fn).to(dev)
    kvb = (torch.randn(a.slots // 4, 576, generator=gen) * 1.4).to(torch.float8_e4m3fn).to(dev)
    w_uv = (torch.randn(64, 512, 256, generator=gen) * 0.03).to(torch.bfloat16).to(dev)
    T = Timer()
    out = []
    for rows in a.rows:
        rec = {"rows": rows, "heads": 64}
        try:
            idx = torch.stack([torch.randperm(a.slots, generator=gen)[:2048] for _ in range(rows)]).int().to(dev)
            win = torch.stack([torch.randperm(a.slots // 4, generator=gen)[:128] for _ in range(rows)]).int().to(dev)
            qb = torch.randn(rows, 64, 576, generator=gen).to(torch.bfloat16).to(dev)
            qn, qr = qb[..., :512].contiguous(), qb[..., 512:].contiguous()

            def st(dual):
                return lambda: sparse_mla_decode_fp8(q=qn, q_rope=qr, num_heads=64, kv_a=kv, idx_a=idx,
                                                     kv_b=kvb if dual else None, idx_b=win if dual else None,
                                                     sm_scale=1 / 16)
            from sglang.kernels.ops.attention.glm_loop_fp8_dual_bank_decode_h64 import (
                sparse_mla_dual_bank_decode_fp8_h64 as h64)

            qf = qb.to(torch.float8_e4m3fn)

            def sh(dual):
                return lambda: h64(q=qf, kv_a=kv, idx_a=idx, kv_b=kvb if dual else None,
                                   idx_b=win if dual else None, sm_scale=1 / 16)
            from sgl_nvidia_mega.glm5_4.sm103.attention import back_attn as BA

            seq = torch.full((rows,), 1 << 20, dtype=torch.int32, device=dev)

            def bk(dual):
                return lambda: BA.decode(qn, kv, idx, seq, 1 / 16, q_rope=qr, kv_b=kvb if dual else None,
                                         idx_b=win if dual else None)
            o = st(False)()
            if rows <= 12:
                kg = torch.cat([kv[idx.long()].float(), kvb[win.long()].float()], 1)
                sc = torch.einsum("rhd,rkd->rhk", qb.float(), kg) / 16
                ref = torch.einsum("rhk,rkd->rhd", torch.softmax(sc, -1), kg[..., :512])
                ob = bk(True)()
                os_ = st(True)()
                torch.cuda.synchronize()
                n = ref.pow(2).mean().sqrt()
                rec["dual_rms_back"] = round(((ob.float() - ref).pow(2).mean().sqrt() / n).item(), 6)
                rec["dual_rms_stock"] = round(((os_.float() - ref).pow(2).mean().sqrt() / n).item(), 6)
                if rows <= 8:
                    from sglang.kernels.ops.gemm.bf16_bmm_small_m import bf16_bmm_small_m_mxfp8

                    vbp = w_uv.transpose(1, 2).contiguous()
                    qx_s, sx_s = bf16_bmm_small_m_mxfp8(os_, vbp.transpose(1, 2))
                    q_out = torch.zeros(rows, 64 * 256, dtype=torch.float8_e4m3fn, device=dev)
                    sf_out = torch.zeros(BA.scale_rows(rows, 64 * 256), dtype=torch.uint8, device=dev)
                    BA.decode(qn, kv, idx, seq, 1 / 16, q_rope=qr, kv_b=kvb, idx_b=win, vb_proj=vbp,
                              mx_out=(q_out, sf_out), bf16_out=False)
                    torch.cuda.synchronize()
                    rec["fold64_sf_equal"] = round((sx_s.view(torch.uint8)[:sf_out.numel()] == sf_out).float().mean().item(), 4)
                    rec["fold64_fp8_equal"] = round((qx_s.view(torch.uint8) == q_out.view(torch.uint8)).float().mean().item(), 4)
            rec["us_cold"] = {"back_attn": T.run(bk(False), flush, a.iters),
                              "back_attn_dual": T.run(bk(True), flush, a.iters),"stock_attn": T.run(st(False), flush, a.iters),
                              "stock_attn_dual": T.run(st(True), flush, a.iters),
                              "h64_fp8q_attn": T.run(sh(False), flush, a.iters),
                              "h64_fp8q_attn_dual": T.run(sh(True), flush, a.iters),
                              "torch_bmm_w_uv": T.run(lambda: torch.bmm(o.transpose(0, 1), w_uv), flush, a.iters)}
        except Exception as ex:
            import traceback

            traceback.print_exc()
            rec["error"] = repr(ex)[:500]
        print(json.dumps(rec), flush=True)
        out.append(rec)
    if a.out:
        json.dump({"probe": res, "rows": out}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
