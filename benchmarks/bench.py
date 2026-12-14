"""Timing harness for the Frame Attention forward pass.

python -m benchmarks.bench                 default sweep
python -m benchmarks.bench --shape 32768   one length
python -m benchmarks.bench --stages        per-kernel breakdown

Reports medians of timed runs after warm-up, measured with CUDA events on an idle stream.
The default geometry follows the paper's operator benchmark: head dim 128, 12 heads, batch 1,
1024 tokens per frame, 64-token regions, and a 9.4% exact-attention budget.
"""

import argparse
import contextlib
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from frame_attention import frame_attention, prepare_pattern


def build_inputs(length=32768, heads=12, dim=128, spatial=1024, region_len=64, batch=1,
                 budget=0.09375, lora_rank=16, device="cuda", seed=0):
    assert length % spatial == 0, "sequence length must be a whole number of frames"
    assert spatial % region_len == 0, "frame must be a whole number of regions"
    frames = length // spatial
    regions = spatial // region_len
    g = torch.Generator(device=device).manual_seed(seed)
    shape = (batch, heads, length, dim)
    q, k, v = (torch.randn(shape, generator=g, device=device, dtype=torch.bfloat16) for _ in range(3))

    pattern = torch.rand((heads, regions, spatial, region_len), generator=g, device=device) + 0.05
    pattern /= pattern.sum(-1, keepdim=True)
    prior = torch.rand((heads, regions, spatial), generator=g, device=device) + 0.05
    prior /= prior.sum(1, keepdim=True)
    projection = (
        torch.randn((dim, dim), generator=g, device=device) * dim ** -0.5,
        torch.randn((dim,), generator=g, device=device) * 0.1,
        torch.randn((lora_rank, dim), generator=g, device=device) * dim ** -0.5,
        torch.randn((dim, lora_rank), generator=g, device=device) * dim ** -0.5,
        0.5,
    )
    sink_mask = torch.ones((heads,), device=device, dtype=torch.bool)
    topk = max(1, round(budget * frames * regions))
    return dict(q=q, k=k, v=v, pattern=prepare_pattern(pattern), prior=prior,
                projection=projection, num_frames=frames, topk=topk, sink_mask=sink_mask,
                sink_budget=1, _frames=frames, _regions=regions, _length=length)


def timed(fn, warmup=10, trials=40):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(trials):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    samples.sort()
    return statistics.median(samples), samples[len(samples) // 10], samples[-len(samples) // 10]


@contextlib.contextmanager
def inference_env():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def forward_once(c):
    return frame_attention(c["q"], c["k"], c["v"], c["pattern"], c["prior"], c["projection"],
                           num_frames=c["num_frames"], topk=c["topk"],
                           sink_mask=c["sink_mask"], sink_budget=c["sink_budget"])


def dense_reference(c):
    """FlashAttention-style dense attention on the same tensors, for context."""
    q, k, v = c["q"], c["k"], c["v"]
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)


def stage_breakdown(c, trials=30):
    """Mean time per forward for each kernel, measured with the CUDA profiler."""
    from torch.profiler import ProfilerActivity, profile
    with inference_env():
        for _ in range(10):
            forward_once(c)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
            for _ in range(trials):
                forward_once(c)
            torch.cuda.synchronize()
    totals = {}
    for e in prof.key_averages():
        if e.device_time_total > 0 and e.key not in ("cudaDeviceSynchronize",):
            totals[e.key] = e.device_time_total / 1000.0 / trials
    return dict(sorted(totals.items(), key=lambda kv: -kv[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", type=int, nargs="*", default=[8192, 16384, 32768, 65536, 131072])
    ap.add_argument("--spatial", type=int, default=1024)
    ap.add_argument("--region-len", type=int, default=64)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--budget", type=float, default=0.09375)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--stages", action="store_true")
    ap.add_argument("--dense", action="store_true")
    args = ap.parse_args()

    p = torch.cuda.get_device_properties(0)
    print(f"{p.name}  sm_{p.major}{p.minor}  {p.multi_processor_count} SMs   "
          f"torch {torch.__version__}")
    print(f"heads={args.heads} dim={args.dim} tokens/frame={args.spatial} "
          f"region={args.region_len} budget={args.budget:.3%}\n")

    if args.stages:
        for length in args.shape:
            c = build_inputs(length, heads=args.heads, dim=args.dim, spatial=args.spatial,
                             region_len=args.region_len, budget=args.budget)
            print(f"--- {length} tokens ({c['_frames']} frames x {args.spatial}) ---")
            total = 0.0
            for name, ms in stage_breakdown(c).items():
                short = name.split("(")[0][:56]
                print(f"  {short:<58}{ms:8.3f} ms")
                total += ms
            print(f"  {'sum of kernels':<58}{total:8.3f} ms\n")
        return

    header = f"{'tokens':>9}{'frames':>8}{'topk':>6}{'frame (ms)':>13}{'p10':>9}{'p90':>9}"
    if args.dense:
        header += f"{'dense (ms)':>13}{'speedup':>10}"
    print(header)
    print("-" * len(header))
    for length in args.shape:
        c = build_inputs(length, heads=args.heads, dim=args.dim, spatial=args.spatial,
                         region_len=args.region_len, budget=args.budget)
        with inference_env():
            med, lo, hi = timed(lambda: forward_once(c), trials=args.trials)
            line = (f"{length:>9}{c['_frames']:>8}{c['topk']:>6}{med:>13.3f}"
                    f"{lo:>9.3f}{hi:>9.3f}")
            if args.dense:
                dmed, _, _ = timed(lambda: dense_reference(c), trials=args.trials)
                line += f"{dmed:>13.3f}{dmed / med:>9.2f}x"
        print(line)


if __name__ == "__main__":
    main()
