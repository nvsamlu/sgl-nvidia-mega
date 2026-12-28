# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Front -> back flag handoff at TP8 (8 heads), two kernels.

Chains (critical path after a stand-in hop, ``bench_glm5_4_attn.Timer``: spin -> fn -> stamp, L2 flushed):
- ``front``: the front alone (PDL after the stand-in).
- ``pdl``: front -> back (fold + MXFP8 epilogue) with the PDL boundary: the back's CTAs wait in griddepcontrol.wait
  for the whole front grid (its tail, the grid drain and the dependency-resolution return).
- ``flag``: front(handoff) -> back(hand): the front counts each absorb tile and q_pe head (release) and its KV-row
  CTAs; the back's CTAs acquire-spin on their heads + the KV rows instead, and wait on the front grid only at their
  end (stream order stays transitive).
- ``back``: the back alone after the stand-in (no front).

Checks: the flag chain's MXFP8 outputs (bytes and scales) equal the PDL chain's, every iteration of a stress loop in
which q, q_pe and the new KV rows are zeroed before the front runs (a back that read them early would differ), and
all counters are zero afterwards. The new token's KV row is in every row's top-k (index 0).
"""

import argparse
import json
import math
import statistics
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 4, 6, 7])
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--stress", type=int, default=200)
    ap.add_argument("--slots", type=int, default=65536)
    ap.add_argument("--real-layer", type=int, default=None)
    ap.add_argument("--model", default="/model")
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from bench_glm5_4_attn import Timer
    from bench_glm5_4_front import deq, load_real, make_inputs
    from cutlass import Int32, Int64

    from sgl_nvidia_mega.glm5_4.sm103.attention import back_attn as BA
    from sgl_nvidia_mega.glm5_4.sm103.attention import front as F

    heads, max_rows = 8, 8
    dev = torch.device("cuda")
    flush = torch.ones(2 * torch.cuda.get_device_properties(dev).L2_cache_size // 8, dtype=torch.int64, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(11)
    z, one = Int64(0), Int32(1)
    kerns = {}
    for h in (False, True):
        kerns[h] = cute.compile(F.Front(heads=heads, max_rows=max_rows, eps=a.eps, handoff=h), *([z] * 9), one,
                                z, z, one, z, z, z, one, z, z, z, cuda.CUstream(0))
    T = Timer()
    d = make_inputs(heads, max_rows, dev)
    rec0 = {"stamp_base_us": T.base}
    if a.real_layer is not None:
        rec0["real"] = load_real(d, a.model, a.real_layer, heads, dev)
        import os

        from safetensors import safe_open

        wm = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
        pre = f"model.language_model.layers.{a.real_layer}.self_attn."

        def get(k):
            with safe_open(os.path.join(a.model, wm[pre + k]), "pt") as f:
                return f.get_tensor(pre + k).to(dev)

        kvb = deq(get("kv_b_proj.weight").view(torch.uint8), get("kv_b_proj.weight_scale_inv").view(torch.uint8))
        vb = kvb.view(64, F.NOPE + 256, F.KVL)[:heads, F.NOPE:].to(torch.bfloat16).contiguous()
    else:
        vb = (torch.randn(heads, 256, F.KVL, generator=gen) * 0.03).to(torch.bfloat16).to(dev)
    print(json.dumps(rec0), flush=True)

    # a full-size KV bank (random e4m3); the front writes its rows at loc
    kv = (torch.randn(a.slots, 576, generator=gen) * 1.4).to(torch.float8_e4m3fn).view(torch.uint8).to(dev)
    loc = torch.randperm(a.slots, generator=gen)[:max_rows].to(torch.int64).to(dev)
    blob = F.pack_front_weights(d["w1"], d["s1"], d["w3"], d["s3"], d["w_kc"])
    sw = torch.zeros(F.KB1 // 4, 32, 4, 4, dtype=torch.uint8, device=dev)
    for r in range(max_rows):
        sw[:, r % 32, r // 32, :] = d["x_sf"][r].view(F.KB1 // 4, 4)
    qa = torch.zeros(max_rows, F.NA, dtype=torch.bfloat16, device=dev)
    qb = torch.zeros(max_rows, heads * F.QKH, dtype=torch.bfloat16, device=dev)
    qo = torch.zeros(max_rows, heads, F.KVL, dtype=torch.bfloat16, device=dev)
    qr = torch.zeros(max_rows, heads, F.ROPE, dtype=torch.bfloat16, device=dev)
    cnt = torch.zeros(F.COUNTER_WORDS, dtype=torch.int32, device=dev)
    st = torch.zeros(F.N_STAMPS, dtype=torch.int64, device=dev)
    hand = cnt[F.HAND_OFF:]
    args = [Int64(t.data_ptr()) for t in (blob, d["x"], sw, d["gamma"], qa, qb, qo, cnt, st)]
    kv_args = [Int64(d["gamma_kv"].data_ptr()), Int64(kv.data_ptr()), Int32(576), Int64(loc.data_ptr()), Int64(-1),
               Int64(d["positions"].data_ptr()), Int32(d["positions"].stride(0)), Int64(d["cos_sin"].data_ptr()),
               Int64(d["axis_bits"]), Int64(qr.data_ptr())]
    kv8 = kv.view(torch.float8_e4m3fn)
    sm_scale = 1.0 / math.sqrt(256)
    results = []
    for rows in a.rows:
        rec = {"rows": rows, "heads": heads}
        try:
            idx = torch.stack([torch.randperm(a.slots, generator=gen)[:2048] for _ in range(rows)]).int().to(dev)
            idx[:, 0] = loc[:rows].int()
            seq = torch.full((rows,), 1 << 20, dtype=torch.int32, device=dev)
            q8 = torch.zeros(rows, heads * 256, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
            sf = torch.zeros(BA.scale_rows(rows), dtype=torch.uint8, device=dev)

            def front(h):
                # the stream current at the call: under graph capture that is torch's capture stream
                kerns[h](*args, Int32(rows), *kv_args, cuda.CUstream(torch.cuda.current_stream().cuda_stream))

            def back(flag):
                BA.decode(qo[:rows], kv8, idx, seq, sm_scale, vb_proj=vb, mx_out=(q8, sf), bf16_out=False,
                          q_rope=qr[:rows], hand=(hand, F.HAND_HEAD_TARGET, F.HAND_KV_TARGET) if flag else None)

            def chain(flag):
                front(flag)
                back(flag)

            def zero_inputs():
                qo.zero_()
                qr.zero_()
                kv[loc[:rows]] = 0
                q8.view(torch.uint8).zero_()
                sf.zero_()

            zero_inputs()
            chain(False)
            torch.cuda.synchronize()
            ref8, refsf = q8.clone(), sf.clone()
            rec["ref_nonzero"] = int((ref8.view(torch.uint8) != 0).sum().item())
            bad = 0
            for it in range(a.stress):
                zero_inputs()
                if it % 2:
                    flush.sum()
                chain(True)
                torch.cuda.synchronize()
                if not (torch.equal(q8.view(torch.uint8), ref8.view(torch.uint8)) and torch.equal(sf, refsf)):
                    bad += 1
            rec["stress_iters"] = a.stress
            rec["stress_mismatch"] = bad
            rec["counters_zero"] = bool((cnt == 0).all().item())
            for arm, fn in (("front", lambda: front(False)), ("pdl", lambda: chain(False)),
                            ("flag", lambda: chain(True)), ("back", lambda: back(False)),
                            ("pdl2", lambda: chain(False)), ("flag2", lambda: chain(True))):
                rec[arm] = T.run(fn, flush, a.iters)
            rec["saving_us"] = round((rec["pdl"] + rec["pdl2"] - rec["flag"] - rec["flag2"]) / 2, 2)
            # timelines (us after the stand-in's end, medians): front wait-return, q_a ready, head ready (CTA 12),
            # P2 CTA 0 end, front done (last CTA); back CTAs entry / released / body done / exit (min..max); stamp
            dbg = torch.zeros(16 * rows, 4, dtype=torch.int64, device=dev)
            for arm, flag in (("tl_pdl", False), ("tl_flag", True)):
                rowsv = []
                for it in range(a.iters + 3):
                    flush.sum()
                    T.spin(T.ns, T.z, T.cs)
                    front(flag)
                    BA.decode(qo[:rows], kv8, idx, seq, sm_scale, vb_proj=vb, mx_out=(q8, sf), bf16_out=False,
                              q_rope=qr[:rows], hand=(hand, F.HAND_HEAD_TARGET, F.HAND_KV_TARGET) if flag else None,
                              dbg=dbg)
                    T.stamp(T.z, T.cs)
                    torch.cuda.synchronize()
                    if it < 3:
                        continue
                    t0 = T.st[5].item()
                    fs = st.tolist()
                    db = ((dbg - t0).double() / 1000).tolist()
                    cols = list(zip(*db))
                    rowsv.append([(fs[k] - t0) / 1000 for k in (1, 2, 3, 15, 4)]
                                 + [f(c) for c in cols for f in (min, max)] + [(T.st[6].item() - t0) / 1000])
                med = [round(statistics.median(r[k] for r in rowsv), 2) for k in range(len(rowsv[0]))]
                rec[arm] = dict(zip(["f_wait", "f_qa", "f_head", "f_p2end", "f_done", "b_entry_min", "b_entry_max",
                                     "b_rel_min", "b_rel_max", "b_body_min", "b_body_max", "b_exit_min",
                                     "b_exit_max", "stamp"], med))
            rec["counters_zero_end"] = bool((cnt == 0).all().item())
            # graph capture of the flag chain (deployment pattern) and replay equality
            try:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    chain(True)
                gbad = 0
                for it in range(20):
                    zero_inputs()
                    g.replay()
                    torch.cuda.synchronize()
                    if not (torch.equal(q8.view(torch.uint8), ref8.view(torch.uint8)) and torch.equal(sf, refsf)):
                        gbad += 1
                rec["graph_mismatch"] = gbad
                rec["graph_counters_zero"] = bool((cnt == 0).all().item())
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
