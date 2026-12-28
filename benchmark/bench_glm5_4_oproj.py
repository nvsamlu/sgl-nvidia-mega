# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Stage 3 piece 1: o_proj with SMEM-staged weights (sgl_nvidia_mega/glm5_4/sm103/attention/oproj.py).

Kill test mk-s3: done <= 2.5 us after the attention (stand-in) ends at TP8 R4. Stand-in: 24 CTAs that trigger their
dependents at once and spin --attn-us; the o_proj kernel follows with PDL. post = last CTA's end - stand-in end;
alone = the kernel without a stand-in (weight load exposed). Stock reference: o_proj 7.0 us at TP4 R4 (profile).
"""

import argparse
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-in", type=int, nargs="+", default=[2048, 4096])  # TP8, TP4
    ap.add_argument("--rows", type=int, nargs="+", default=[4, 16])
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--attn-us", type=float, default=8.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from bench_glm5_4_front import build_spin, deq
    from cutlass import Int32, Int64

    from sgl_nvidia_mega.glm5_4.sm103.attention import oproj as O

    dev = torch.device("cuda")
    flush = torch.ones(2 * torch.cuda.get_device_properties(dev).L2_cache_size // 8, dtype=torch.int64, device=dev)
    cs = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    z = Int64(0)
    spin = cute.compile(build_spin(), z, z, cuda.CUstream(0))
    gen = torch.Generator(device="cpu").manual_seed(1)
    results = []
    for k_in in a.k_in:
        for rows in a.rows:
            max_rows = 8 if rows <= 8 else 16
            rec = {"k_in": k_in, "tp": 8 if k_in == 2048 else 4, "rows": rows}
            try:
                kern = cute.compile(O.OProjStaged(k_in=k_in, max_rows=max_rows), *([z] * 5), Int32(1),
                                    cuda.CUstream(0))
                w = (torch.randn(O.N_OUT, k_in, generator=gen) * 2).to(torch.float8_e4m3fn).view(torch.uint8).to(dev)
                s = torch.randint(112, 117, (O.N_OUT, k_in // 32), generator=gen, dtype=torch.int32).to(torch.uint8).to(dev)
                x = (torch.randn(max_rows, k_in, generator=gen) * 2).to(torch.float8_e4m3fn).view(torch.uint8).to(dev)
                xs = torch.randint(122, 127, (max_rows, k_in // 32), generator=gen, dtype=torch.int32).to(torch.uint8).to(dev)
                sw = torch.zeros(k_in // 128, 32, 4, 4, dtype=torch.uint8, device=dev)
                for r in range(max_rows):
                    sw[:, r % 32, r // 32, :] = xs[r].view(k_in // 128, 4)
                blob = O.pack_oproj_weights(w, s)
                out = torch.zeros(max_rows, O.N_OUT, dtype=torch.bfloat16, device=dev)
                st = torch.zeros(O.N_STAMPS, dtype=torch.int64, device=dev)
                args = [Int64(t.data_ptr()) for t in (blob, x, sw, out, st)]

                def run():
                    kern(*args, Int32(rows), cs)

                run()
                torch.cuda.synchronize()
                ref = (deq(x[:rows], xs[:rows]).double() @ deq(w, s).double().t()).float().to(torch.bfloat16)
                diff = (out[:rows].float() - ref.float()).abs()
                rec["check"] = {
                    "max_rel": round(diff.max().item() / ref.float().abs().max().item(), 6),
                    "exact_frac": round((out[:rows].view(torch.int16) == ref.view(torch.int16)).float().mean().item(), 4),
                }
                ns = Int64(int(a.attn_us * 1000))
                for arm, cold in (("cold", True), ("warm", False)):
                    post, wait_r, landed, alone, spread = [], [], [], [], []
                    for it in range(a.iters + 3):
                        if cold:
                            flush.sum()
                            x.sum()
                            sw.sum()
                        torch.cuda._sleep(int(300 * 2070))
                        spin(ns, Int64(st.data_ptr()), cs)
                        run()
                        torch.cuda.synchronize()
                        v = st.tolist()
                        if it >= 3:
                            G = O.GRID
                            ends = v[16:16 + G]
                            wr = v[16 + G:16 + 2 * G]
                            wl = v[16 + 2 * G:16 + 3 * G]
                            spread.append([(min(wr) - v[5]) / 1000, (sorted(wr)[G // 2] - v[5]) / 1000,
                                           (max(wr) - v[5]) / 1000, (max(wl) - v[5]) / 1000,
                                           (min(ends) - v[5]) / 1000, (sorted(ends)[G // 2] - v[5]) / 1000,
                                           max(e - w for e, w in zip(ends, wr)) / 1000,
                                           statistics.median(e - w for e, w in zip(ends, wr)) / 1000,
                                           (v[0] - v[5]) / 1000])
                            end = max(ends)
                            post.append((end - v[5]) / 1000)
                            wait_r.append((v[1] - v[5]) / 1000)
                            landed.append((v[2] - v[5]) / 1000)
                        if cold:
                            flush.sum()
                            x.sum()
                            sw.sum()
                        torch.cuda._sleep(int(100 * 2070))
                        run()
                        torch.cuda.synchronize()
                        v = st.tolist()
                        if it >= 3:
                            alone.append((max(v[16:16 + O.GRID]) - v[0]) / 1000)
                    med = statistics.median
                    rec[arm] = {
                        "post_us": round(med(post), 2),
                        "post_p90": round(sorted(post)[int(0.9 * len(post))], 2),
                        "wait_ret_us": round(med(wait_r), 2),
                        "w_landed_us": round(med(landed), 2),
                        "alone_us": round(med(alone), 2),
                        # wait return min / median / max, weights landed max, end min / median, per-CTA
                        # (end - own wait return) max / median
                        "spread": [round(med(sp[k] for sp in spread), 2) for k in range(9)],  # 8: CTA0 entry
                    }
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
