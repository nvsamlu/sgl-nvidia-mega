# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-5.4 stage 2a kill test (one GPU): does an L2 prefetch of the routed experts, issued while a latency-bound
"attention chain" runs, make the MoE that follows faster?

Per-rank MXFP8 expert tensors at TP-MoE slice shapes (256 experts, inter 2048 / tp, hidden 6144; random e4m3 bytes,
unit ue8m0 scales). A step = [window: a filler reading ``--filler-mb`` of other weights on ``--filler-ctas`` CTAs,
the stand-in for the attention chain's own weight streams, with or without a prefetch beside it] then [consumer: the
MoE of ``--rows`` rows]. Timing hygiene (v2): every arm starts from a clean cold L2 (persisting lines reset, then a
read-only sweep of 2x L2, so no dirty lines are written back during the arm), and a GPU sleep gives the host a head
start so no host launch time is inside the timed spans.

Arms (``window`` = e0..e1, ``consumer`` = e1..e2):
* ``cold``: filler -> consumer;
* ``bulk``: ExpertL2Prefetch (cp.async.bulk.prefetch.L2, evict_last, ``--pf-slices`` CTAs per expert) on a side
  stream beside the filler -> consumer;
* ``load``: StreamReadExperts with evict_last loads (a load-based prefetch) on a side stream beside the filler ->
  consumer;
* ``bulk_alone`` / ``load_alone``: the prefetch alone on the main stream (its own duration) -> consumer;
* ``bulk_sleepX``: prefetch -> X us GPU sleep -> consumer, X in ``--land-us`` (when the prefetched lines land);
* ``pred_bulk`` (``--predict``): RouterPredict + bulk prefetch of its output beside the filler (predictor cost).

Consumers: ``stream`` (StreamReadExperts: reads exactly the routed experts' bytes: the bandwidth bound) and
``sglang`` (the image's ``fp8_block_decode_moe(..., mx=True)``, the stock decode MoE at TP). ``--hit``: fraction of
the true expert set in the predicted list (the rest are other experts). The prefetch covers the first
``budget / bytes_per_expert`` predicted experts.

Kill rule (DESIGN.md stage 2a (i)): with the best prefetch at hit 1.0 and a 40 MB filler, the consumer is not >= 15%
faster than ``cold``. ``--check-predict`` compares RouterPredict's scores and top-8 with a torch reference.

Run inside the SGLang image with this checkout first on PYTHONPATH, e.g.:
  PYTHONPATH=$MEGA python3 benchmark/bench_glm5_4_expert_prefetch.py --tp 8 4 --rows 4 16 --check-predict --predict
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import cuda.bindings.driver as cuda
import torch

H = 6144
E = 256
TOPK = 8
CYCLES_PER_US = 2070  # GB300 max SM clock (nvidia-smi), MHz
HEAD_START_US = 600


def cu_stream(s=None):
    s = s or torch.cuda.current_stream()
    return cuda.CUstream(s.cuda_stream)


def set_persisting_l2(nbytes: int) -> bool:
    from cuda.bindings import runtime as rt

    return int(rt.cudaDeviceSetLimit(rt.cudaLimit.cudaLimitPersistingL2CacheSize, nbytes)[0]) == 0


def reset_persisting_l2():
    from cuda.bindings import runtime as rt

    rt.cudaCtxResetPersistingL2Cache()


def gpu_sleep_us(us: float):
    if us > 0:
        torch.cuda._sleep(int(us * CYCLES_PER_US))


class Experts:
    """Per-rank MXFP8 experts of the TP-MoE slice (every expert local, inter 2048 / tp)."""

    def __init__(self, tp: int, dev):
        self.inter = I = 2048 // tp
        g = torch.Generator(device=dev).manual_seed(1234)
        self.w13 = torch.randint(0, 0x7E, (E, 2 * I, H), dtype=torch.uint8, device=dev, generator=g)
        self.w13_s = torch.full((E, 2 * I, H // 32), 127, dtype=torch.uint8, device=dev)
        self.w2 = torch.randint(0, 0x7E, (E, H, I), dtype=torch.uint8, device=dev, generator=g)
        self.w2_s = torch.full((E, H, I // 32), 127, dtype=torch.uint8, device=dev)
        self.regions = [self.w13, self.w13_s, self.w2, self.w2_s]
        self.region_bytes = tuple(t[0].numel() for t in self.regions)
        self.bytes_per_expert = sum(self.region_bytes)

    def args(self):
        from cutlass import Int64

        out = []
        for t in self.regions:
            out += [Int64(t.data_ptr()), Int64(t[0].numel())]
        return out


def compile_kernels(ex: Experts, filler_region: int, max_rows: int, evict_last: bool):
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    from sgl_nvidia_mega.glm5_4.sm103.moe.expert_prefetch import ExpertL2Prefetch, StreamReadExperts
    from sgl_nvidia_mega.glm5_4.sm103.moe.router_predict import RouterPredict

    z, one, s0 = Int64(0), Int32(1), cuda.CUstream(0)
    t0 = time.time()
    k = {
        "pf": cute.compile(ExpertL2Prefetch(ex.region_bytes, evict_last=evict_last), z, one, one, one, Int32(0),
                           one, *([z] * 8), s0),
        "rd": cute.compile(StreamReadExperts(ex.region_bytes), z, one, one, z, *([z] * 8), s0),
        "ld": cute.compile(StreamReadExperts(ex.region_bytes, evict_last=True), z, one, one, z, *([z] * 8), s0),
        "fl": cute.compile(StreamReadExperts((filler_region,)), z, one, one, z, *([z] * 8), s0),
        "pr": cute.compile(RouterPredict(max_rows=max_rows), z, z, z, z, z, z, z, z, one, s0),
    }
    print(f"compiled in {time.time() - t0:.1f} s", flush=True)
    return k


class Predictor:
    """Device buffers + launcher of RouterPredict for ``rows <= max_rows``."""

    def __init__(self, kern, max_rows: int, dev, seed: int = 3):
        g = torch.Generator(device=dev).manual_seed(seed)
        self.kern = kern
        self.w = (torch.randn(E, H, device=dev, generator=g) * 0.02).to(torch.bfloat16)
        self.gamma = (1 + 0.1 * torch.randn(H, device=dev, generator=g)).to(torch.bfloat16)
        self.bias = 0.01 * torch.randn(E, device=dev, generator=g)
        self.scores = torch.zeros(max_rows, E, dtype=torch.float32, device=dev)
        self.counter = torch.zeros(4, dtype=torch.int32, device=dev)
        self.out = torch.full((TOPK * max_rows,), -1, dtype=torch.int32, device=dev)

    def __call__(self, h: torch.Tensor, stream=None):
        from cutlass import Int32, Int64

        P = lambda t: Int64(t.data_ptr())  # noqa: E731
        self.kern(P(h), Int64(h.stride(0)), P(self.gamma), P(self.w), P(self.bias), P(self.scores),
                  P(self.counter), P(self.out), Int32(h.shape[0]), cu_stream(stream))
        return self.out[: TOPK * h.shape[0]]

    def reference(self, h: torch.Tensor):
        x = h.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.gamma.float()
        s = torch.sigmoid(x @ self.w.float().T) + self.bias
        return s, s.topk(TOPK, dim=-1).indices


def check_predict(pred: Predictor, dev, rows_list):
    ok = True
    for rows in rows_list:
        for trial in range(4):
            h = torch.randn(rows, H, device=dev).to(torch.bfloat16) * (1 + trial)
            ids = pred(h).clone().view(TOPK, rows).T  # rank-major -> [rows, k]
            torch.cuda.synchronize()
            s_ref, ids_ref = pred.reference(h)
            err = (pred.scores[:rows] - s_ref).abs().max().item()
            agree = sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(ids, ids_ref)) / (rows * TOPK)
            sk = pred.scores[:rows].gather(1, ids.long())
            ordered = bool((sk[:, :-1] >= sk[:, 1:]).all().item())
            counter_reset = int(pred.counter[0].item()) == 0
            print(json.dumps({"check": "router_predict", "rows": rows, "trial": trial, "max_abs_err": err,
                              "top8_agreement": agree, "rank_ordered": ordered, "counter_reset": counter_reset}))
            ok &= err < 1e-3 and agree >= 0.98 and ordered and counter_reset
    print(f"router_predict check: {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def routing(rows: int, gen: torch.Generator):
    return torch.stack([torch.randperm(E, generator=gen)[:TOPK] for _ in range(rows)]).to(torch.int32)


def predicted_list(union: list, hit: float, gen: torch.Generator) -> list:
    n = len(union)
    keep = round(hit * n)
    perm = torch.randperm(n, generator=gen).tolist()
    in_union = set(union)
    others = [e for e in torch.randperm(E, generator=gen).tolist() if e not in in_union]
    return [union[i] for i in perm[:keep]] + others[: n - keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, nargs="+", default=[8, 4])
    ap.add_argument("--rows", type=int, nargs="+", default=[4, 16])
    ap.add_argument("--filler-mb", type=float, nargs="+", default=[0, 40])
    ap.add_argument("--filler-ctas", type=int, default=152, help="CTAs of the filler (0: 4 per SM)")
    ap.add_argument("--hit", type=float, nargs="+", default=[1.0, 0.5])
    ap.add_argument("--budget-frac", type=float, nargs="+", default=[0.6], help="prefetch budget as a fraction of L2")
    ap.add_argument("--pf-slices", type=int, nargs="+", default=[8], help="CTAs per expert of the bulk prefetch")
    ap.add_argument("--land-us", type=float, nargs="+", default=[0, 10, 20, 40, 80])
    ap.add_argument("--persist-mb", type=float, default=-1, help="cudaLimitPersistingL2CacheSize (-1: leave)")
    ap.add_argument("--no-evict-last", action="store_true", help="bulk prefetch with the default L2 policy")
    ap.add_argument("--consumer", nargs="+", default=["stream", "sglang"])
    ap.add_argument("--predict", action="store_true", help="add the pred_bulk arm")
    ap.add_argument("--check-predict", action="store_true")
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from cutlass import Int32, Int64

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    prop = torch.cuda.get_device_properties(dev)
    l2 = int(prop.L2_cache_size)
    sms = prop.multi_processor_count
    print(f"{prop.name} SMs {sms} L2 {l2 / 2**20:.1f} MiB HBM {prop.total_memory / 2**30:.0f} GiB", flush=True)
    if args.persist_mb >= 0:
        ok = set_persisting_l2(int(args.persist_mb * 2**20))
        print(f"persisting L2 limit {args.persist_mb} MiB: {'ok' if ok else 'FAILED'}", flush=True)
    flush = torch.ones(2 * l2 // 8, dtype=torch.int64, device=dev)  # written once; swept read-only per arm
    torch.cuda.synchronize()

    def clean_cold():
        reset_persisting_l2()
        flush.sum()
        gpu_sleep_us(HEAD_START_US)

    gen = torch.Generator().manual_seed(7)
    side = torch.cuda.Stream(dev)
    max_rows = max(args.rows)
    results = []
    filler_region = 4 * 2**20  # bytes per filler "expert"
    filler = torch.randint(0, 255, (64, filler_region), dtype=torch.uint8, device=dev)
    fl_out = torch.empty(64 * 8 * sms * 8, dtype=torch.int32, device=dev)
    rd_out = torch.empty(E * 8 * sms * 8, dtype=torch.int32, device=dev)
    ld_out = torch.empty(E * 8 * sms * 8, dtype=torch.int32, device=dev)

    moe = None
    if "sglang" in args.consumer:
        try:
            from sglang.kernels.ops.moe.fp8_block_decode_moe import fp8_block_decode_moe as moe
        except Exception as e:  # noqa: BLE001
            print(f"sglang consumer unavailable: {type(e).__name__}: {e}", flush=True)

    for tp in args.tp:
        ex = Experts(tp, dev)
        k = compile_kernels(ex, filler_region, max_rows, not args.no_evict_last)
        pred = Predictor(k["pr"], max_rows, dev)
        if args.check_predict and tp == args.tp[0]:
            check_predict(pred, dev, args.rows)

        def read_experts(kern, out, ids_d, n, stream=None):
            slices = max(1, (4 * sms) // n)
            kern(Int64(ids_d.data_ptr()), Int32(n), Int32(slices), Int64(out.data_ptr()), *ex.args(),
                 cu_stream(stream))

        def bulk(ids_d, n, max_pos, slices, stream=None):
            k["pf"](Int64(ids_d.data_ptr()), Int32(n), Int32(slices), Int32(max_pos), Int32(0), Int32(E),
                    *ex.args(), cu_stream(stream))

        def run_filler(mb):
            n = min(filler.shape[0], int(mb * 2**20 // filler_region))
            if n == 0:
                return
            ctas = args.filler_ctas or 4 * sms
            ids = torch.arange(n, dtype=torch.int32, device=dev)
            k["fl"](Int64(ids.data_ptr()), Int32(n), Int32(max(1, ctas // n)), Int64(fl_out.data_ptr()),
                    Int64(filler.data_ptr()), Int64(filler_region), *([Int64(0)] * 6), cu_stream())

        # HBM read bandwidth of the reader over all 256 experts, clean cold
        all_ids = torch.arange(E, dtype=torch.int32, device=dev)
        bw = []
        for _ in range(5):
            clean_cold()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            read_experts(k["rd"], rd_out, all_ids, E)
            b.record()
            torch.cuda.synchronize()
            bw.append(E * ex.bytes_per_expert / (a.elapsed_time(b) * 1e-3) / 1e12)
        print(json.dumps({"tp": tp, "bw": "reader_all_experts", "tbps": round(statistics.median(bw), 3)}), flush=True)

        for rows in args.rows:
            for consumer in args.consumer:
                if consumer == "sglang" and moe is None:
                    continue
                for frac in args.budget_frac:
                    max_pos = max(1, int(frac * l2 // ex.bytes_per_expert))
                    for slices in args.pf_slices:
                        for mb in args.filler_mb:
                            for hit in args.hit:
                                arms = ["filler_only", "cold", "bulk", "load", "bulk_alone", "load_alone"]
                                arms += [f"bulk_sleep{int(x)}" for x in args.land_us]
                                arms += ["pred_bulk"] if args.predict else []
                                times = {a: [] for a in arms}
                                for it in range(args.iters + 2):
                                    topk = routing(rows, gen)
                                    union = sorted(set(topk.flatten().tolist()))
                                    plist = predicted_list(union, hit, gen)
                                    pred_ids = torch.tensor(plist, dtype=torch.int32, device=dev)
                                    load_ids = torch.tensor(plist[:max_pos], dtype=torch.int32, device=dev)
                                    topk_d = topk.to(dev)
                                    union_d = torch.tensor(union, dtype=torch.int32, device=dev)
                                    x = torch.randn(rows, H, device=dev).to(torch.bfloat16)
                                    for arm in arms:
                                        clean_cold()
                                        e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                                        main_s = torch.cuda.current_stream()
                                        e0.record()
                                        if arm in ("bulk", "load", "pred_bulk"):
                                            side.wait_stream(main_s)
                                            if arm == "bulk":
                                                bulk(pred_ids, pred_ids.numel(), max_pos, slices, side)
                                            elif arm == "load":
                                                read_experts(k["ld"], ld_out, load_ids, load_ids.numel(), side)
                                            else:
                                                p = pred(x, side)
                                                bulk(p, p.numel(), max_pos, slices, side)
                                            run_filler(mb)
                                            main_s.wait_stream(side)
                                        elif arm == "bulk_alone" or arm.startswith("bulk_sleep"):
                                            bulk(pred_ids, pred_ids.numel(), max_pos, slices)
                                            if arm.startswith("bulk_sleep"):
                                                gpu_sleep_us(float(arm[len("bulk_sleep"):]))
                                        elif arm == "load_alone":
                                            read_experts(k["ld"], ld_out, load_ids, load_ids.numel())
                                        else:  # cold, filler_only
                                            run_filler(mb)
                                        e1.record()
                                        if arm != "filler_only":
                                            if consumer == "stream":
                                                read_experts(k["rd"], rd_out, union_d, len(union))
                                            else:
                                                moe(x, topk_d, ex.w13.view(torch.float8_e4m3fn), ex.w13_s,
                                                    ex.w2.view(torch.float8_e4m3fn), ex.w2_s, mx=True)
                                        e2.record()
                                        torch.cuda.synchronize()
                                        if it >= 2:
                                            times[arm].append((e0.elapsed_time(e1), e1.elapsed_time(e2)))
                                bytes_u = len(union) * ex.bytes_per_expert
                                row = {"tp": tp, "rows": rows, "consumer": consumer, "budget_frac": frac,
                                       "max_pos": max_pos, "pf_slices": slices, "filler_mb": mb, "hit": hit,
                                       "evict_last": not args.no_evict_last, "union": len(union),
                                       "bytes_mb": bytes_u / 2**20}
                                for arm, v in times.items():
                                    if v:
                                        row[f"{arm}_win"] = statistics.median(a for a, _ in v) * 1e3
                                        row[f"{arm}_cons"] = statistics.median(b for _, b in v) * 1e3
                                c = row["cold_cons"]
                                row["cold_tbps"] = bytes_u / (c * 1e-6) / 1e12
                                for arm in ("bulk", "load"):
                                    row[f"{arm}_gain"] = 1 - row[f"{arm}_cons"] / c
                                    row[f"{arm}_step_gain"] = 1 - (row[f"{arm}_win"] + row[f"{arm}_cons"]) / (
                                        row["cold_win"] + c)
                                results.append(row)
                                print(json.dumps({k_: (round(v, 3) if isinstance(v, float) else v)
                                                  for k_, v in row.items()}), flush=True)
        del ex, pred
        torch.cuda.empty_cache()

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
