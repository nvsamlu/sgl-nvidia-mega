# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Back unit, step 1: the attention core at TP8 (8 heads) for GLM-5.4 shapes.

Compares, per call with the KV / weights L2-cold (read-only flush, host head start, CUDA events):
- stock: SGLang's GLM-loop FP8 sparse decode (``sparse_mla_decode_fp8``; bank A = top-2048, optional bank B = the
  128-token window of cycle-1 slots), then the W_UV BMM (torch.bmm here; stock in-server is bf16_bmm_small_m);
- ll: GLM-5.3's one-tile flash decode (``sgl_nvidia_mega.glm5_3.ll.sparse_mla.flash_decode``, 16-CTA clusters, one
  bank), plain and with the W_UV fold (8 heads: attention + v_b in one kernel, the o_proj input out).
Checks ll against stock on the same inputs (one bank). Prints one JSON line per (rows, arm).
"""

import argparse
import json
import math
import statistics
import sys

import torch


def build_stamp():
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_core as core
    from sgl_nvidia_mega.glm5_4.sm103.primitives import ptx_sys as sys_ops

    class Stamp:
        @cute.jit
        def __call__(self, stamps: Int64, stream: cuda.CUstream):
            self.kernel(stamps).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)

        @cute.kernel
        def kernel(self, stamps: Int64):
            t, _, _ = cute.arch.thread_idx()
            if Int32(t) == Int32(0):
                core.st_global_u64(stamps + Int64(48), sys_ops.globaltimer())

    return Stamp()


class Timer:
    """spin (stamps its end, triggers dependents) -> fn -> stamp kernel (plain launch: runs after fn completes).
    added = stamp - spin end - (same with no fn): the critical-path time fn adds in stream order."""

    def __init__(self, spin_us=300):
        import cuda.bindings.driver as cuda
        import cutlass.cute as cute
        from cutlass import Int64

        sys.path.insert(0, __file__.rsplit("/", 1)[0])
        from bench_glm5_4_front import build_spin

        self.st = torch.zeros(16, dtype=torch.int64, device="cuda")
        z = Int64(self.st.data_ptr())
        self.cs = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        self.spin = cute.compile(build_spin(), z, z, self.cs)
        self.stamp = cute.compile(build_stamp(), z, self.cs)
        self.ns = Int64(spin_us * 1000)
        self.z = z
        self.base = None
        self.base = self.run(lambda: None, None, 30)

    def run(self, fn, flush, iters, cold=True):
        vals = []
        for it in range(iters + 3):
            if cold and flush is not None:
                flush.sum()
            self.spin(self.ns, self.z, self.cs)
            fn()
            self.stamp(self.z, self.cs)
            torch.cuda.synchronize()
            v = self.st.tolist()
            if it >= 3:
                vals.append((v[6] - v[5]) / 1000.0)
        med = statistics.median(vals)
        return round(med - (self.base or 0.0), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 4, 6, 7])
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--slots", type=int, default=262144)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from sglang.kernels.ops.attention.glm_loop_fp8_sparse_decode import sparse_mla_decode_fp8

    from sgl_nvidia_mega.glm5_3.ll import sparse_mla as ll

    dev = torch.device("cuda")
    flush = torch.ones(2 * torch.cuda.get_device_properties(dev).L2_cache_size // 8, dtype=torch.int64, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(3)
    H = a.heads
    kv = (torch.randn(a.slots, 576, generator=gen) * 1.4).to(torch.float8_e4m3fn).to(dev)
    w_uv = (torch.randn(H, 512, 256, generator=gen) * 0.03).to(torch.bfloat16).to(dev)  # o = attn @ w_uv[h]
    vb_proj = w_uv.transpose(1, 2).contiguous()  # [H, 256, 512]
    w_uvk = vb_proj.transpose(1, 2)  # [H, 512, 256] with unit stride on 512 (stock bmm layout)
    sm_scale = 1.0 / math.sqrt(256)
    T = Timer()
    empty = torch.zeros(1, device=dev)
    print(json.dumps({"stamp_base_us": T.base, "torch_add_us": T.run(lambda: empty.add_(1), flush, a.iters)}),
          flush=True)
    timed = T.run
    results = []
    for rows in a.rows:
        rec = {"rows": rows, "heads": H}
        try:
            idx = torch.stack([torch.randperm(a.slots, generator=gen)[:2048] for _ in range(rows)]).int().to(dev)
            win = torch.stack([torch.randperm(a.slots, generator=gen)[:128] for _ in range(rows)]).int().to(dev)
            seq = torch.full((rows,), 1 << 20, dtype=torch.int32, device=dev)
            qf = (torch.randn(rows, H, 576, generator=gen)).to(torch.float8_e4m3fn).to(dev)
            qb = qf.to(torch.bfloat16)
            q_nope, q_rope = qb[..., :512].contiguous(), qb[..., 512:].contiguous()

            def stock(bank_b=False):
                o = sparse_mla_decode_fp8(q=q_nope, q_rope=q_rope, num_heads=H, kv_a=kv, idx_a=idx,
                                          kv_b=kv if bank_b else None, idx_b=win if bank_b else None,
                                          sm_scale=sm_scale)
                return o

            def stock_uv():
                o = stock()
                return torch.bmm(o.transpose(0, 1), w_uv).transpose(0, 1)

            scale_log2 = sm_scale * math.log2(math.e)

            def ll_plain():
                return ll.flash_decode(qf, kv, idx, seq, scale_log2)

            def ll_fold():
                return ll.flash_decode(qf, kv, idx, seq, scale_log2, vb_proj=vb_proj)

            o_s = stock()
            o_l = ll_plain()
            torch.cuda.synchronize()
            # fp32 reference over the gathered rows (bank A only)
            kg = kv[idx.long()].float()  # [R, 2048, 576]
            sc = torch.einsum("rhd,rkd->rhk", qb.float(), kg) * sm_scale
            ref = torch.einsum("rhk,rkd->rhd", torch.softmax(sc, -1), kg[..., :512])
            den = ref.abs().max().item()
            rec["stock_vs_ref_rel"] = round((o_s.float() - ref).abs().max().item() / den, 5)
            rec["ll_vs_ref_rel"] = round((o_l.float() - ref).abs().max().item() / den, 5)
            rec["stock_vs_ref_rms"] = round(((o_s.float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item(), 6)
            rec["ll_vs_ref_rms"] = round(((o_l.float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item(), 6)
            rec["ll_vs_stock_max_abs"] = round((o_s.float() - o_l.float()).abs().max().item(), 5)
            rec["out_max"] = round(o_s.float().abs().max().item(), 4)
            if H == 8:
                f_s = stock_uv().reshape(rows, H * 256)
                f_l = ll_fold()
                torch.cuda.synchronize()
                rec["fold_vs_stock_rel"] = round(
                    ((f_s.float() - f_l.float()).abs().max() / f_s.float().abs().max()).item(), 5)
            if H == 8:
                from sglang.kernels.ops.gemm.bf16_bmm_small_m import bf16_bmm_small_m_mxfp8
                from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_sm100 import mxfp8_small_m_gemm_sm100

                w_o = (torch.randn(6144, 2048, generator=gen)).to(torch.float8_e4m3fn).to(dev)
                w_os = torch.full((6144 * 64,), 120, dtype=torch.uint8, device=dev)

                def stock_chain():
                    o = stock()
                    qx, sx = bf16_bmm_small_m_mxfp8(o, w_uvk)
                    return mxfp8_small_m_gemm_sm100(qx, sx, w_o, w_os, tok=8, stages=8, split_k=2)

                def stock_bmm_gemm():
                    qx, sx = bf16_bmm_small_m_mxfp8(o_s, w_uvk)
                    return mxfp8_small_m_gemm_sm100(qx, sx, w_o, w_os, tok=8, stages=8, split_k=2)

                qx0, sx0 = bf16_bmm_small_m_mxfp8(o_s, w_uvk)

                def stock_gemm():
                    return mxfp8_small_m_gemm_sm100(qx0, sx0, w_o, w_os, tok=8, stages=8, split_k=2)

                stock_chain()
                torch.cuda.synchronize()
                rec["chain_cold"] = {"stock_attn_uvq_oproj": timed(stock_chain, flush, a.iters),
                                     "stock_uvq_oproj": timed(stock_bmm_gemm, flush, a.iters),
                                     "stock_oproj_only": timed(stock_gemm, flush, a.iters),
                                     "stock_uvq_only": timed(lambda: bf16_bmm_small_m_mxfp8(o_s, w_uvk), flush, a.iters)}
            rec["us_cold"] = {
                "stock": timed(stock, flush, a.iters),
                "stock_dual_bank": timed(lambda: stock(True), flush, a.iters),
                "stock_plus_bmm": timed(stock_uv, flush, a.iters),
                "ll_one_tile": timed(ll_plain, flush, a.iters),
            }
            if H == 8:
                rec["us_cold"]["ll_fold"] = timed(ll_fold, flush, a.iters)
            rec["us_warm"] = {"stock": timed(stock, flush, a.iters, cold=False),
                              "ll_one_tile": timed(ll_plain, flush, a.iters, cold=False),
                              "ll_fold": timed(ll_fold, flush, a.iters, cold=False) if H == 8 else None}
        except Exception as ex:
            import traceback

            traceback.print_exc()
            rec["error"] = repr(ex)[:500]
        print(json.dumps(rec), flush=True)
        results.append(rec)
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
