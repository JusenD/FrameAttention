"""Correctness checks for the Frame Attention kernels against tests/reference.py.

python -m tests.test_forward        run every case and exit nonzero on failure
"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests import reference as ref

QUERY_BLOCK = 64
MAX_RELATIVE_L2 = 0.02


def make_case(seed=0, batch=1, heads=2, frames=3, regions=2, region_len=64, dim=128,
              topk=2, sink_budget=0, lora_rank=4, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    spatial = regions * region_len
    length = frames * spatial
    shape = (batch, heads, length, dim)
    q, k, v = (torch.randn(shape, generator=g, device=device, dtype=torch.bfloat16) for _ in range(3))

    pattern = torch.rand((heads, regions, spatial, region_len), generator=g, device=device) + 0.05
    pattern /= pattern.sum(-1, keepdim=True)
    prior = torch.rand((heads, regions, spatial), generator=g, device=device) + 0.05
    prior /= prior.sum(1, keepdim=True)

    weight = torch.randn((dim, dim), generator=g, device=device) * dim ** -0.5
    bias = torch.randn((dim,), generator=g, device=device) * 0.1
    down = torch.randn((lora_rank, dim), generator=g, device=device) * dim ** -0.5
    up = torch.randn((dim, lora_rank), generator=g, device=device) * dim ** -0.5
    sink_mask = torch.zeros((heads,), device=device, dtype=torch.bool)
    sink_mask[::2] = True

    return dict(q=q, k=k, v=v, pattern=pattern, prior=prior,
                projection=(weight, bias, down, up, 0.5), sink_mask=sink_mask,
                num_frames=frames, topk=topk, sink_budget=sink_budget,
                regions=regions, spatial=spatial, dim=dim)


def relative_error(got, want):
    got, want = got.float(), want.float()
    denom = want.abs().max().clamp_min(1e-6)
    return ((got - want).abs().max() / denom).item()


def relative_l2(got, want):
    got, want = got.float(), want.float()
    scale = torch.linalg.vector_norm(want).clamp_min(1e-12)
    return (torch.linalg.vector_norm(got - want) / scale).item()


def run_case(name, **kw):
    from frame_attention import frame_attention, prepare_pattern
    from frame_attention.routing import FrameRouting
    from frame_attention.selected import SelectedAttention
    from frame_attention.reconstruction import TailReconstruction

    c = make_case(**kw)
    q, k, v = c["q"], c["k"], c["v"]
    frames, spatial, regions = c["num_frames"], c["spatial"], c["regions"]
    groups = (spatial + QUERY_BLOCK - 1) // QUERY_BLOCK
    prepared = prepare_pattern(c["pattern"])

    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        index, mass = FrameRouting.apply(q, k, frames, spatial, regions, c["topk"],
                                         c["sink_mask"], c["sink_budget"])
        num, den = TailReconstruction.apply(mass, prepared[0], prepared[1], c["prior"], v,
                                            frames, spatial, regions)
        sel = SelectedAttention.apply(q, k, v, index, frames, spatial, regions)
        out = frame_attention(q, k, v, prepared, c["prior"], c["projection"],
                              num_frames=frames, topk=c["topk"],
                              sink_mask=c["sink_mask"], sink_budget=c["sink_budget"])

    # Compare whole selected sets per query block. Selection order is immaterial.
    logits_ref = ref.routing_logits(q, k, frames, spatial, regions).view(
        q.shape[0], q.shape[1], frames, groups, frames * regions)
    idx_ref, mass_ref, _ = ref.select_and_mass(logits_ref, frames, regions, c["topk"],
                                               c["sink_mask"], c["sink_budget"])
    actual = index.reshape_as(idx_ref).long()
    mismatched = (actual.sort(-1).values != idx_ref.sort(-1).values).any(dim=-1)
    bad_rows = mismatched.nonzero().flatten()
    route_note = ""
    if bad_rows.numel():
        row = bad_rows[0].item()
        scores = logits_ref.reshape(idx_ref.shape[0], -1)[row].tolist()
        got, want = set(actual[row].tolist()), set(idx_ref[row].tolist())
        route_note = (f"row {row}, differing regions and FP32 logits: "
                      f"kernel {[(i, scores[i]) for i in sorted(got - want)]}, "
                      f"reference {[(i, scores[i]) for i in sorted(want - got)]}")

    # both branches, given the kernel's own routing, so selection differences do not leak in
    num_ref, den_ref = ref.tail_branch(mass, c["pattern"], c["prior"], v, frames, spatial, regions)
    sel_ref = ref.selected_branch(q, k, v, index.long(), frames, spatial, regions)
    # Use independently selected regions and reference mass for the full output.
    out_ref = ref.frame_attention_reference(
        q, k, v, c["pattern"], c["prior"], c["projection"], num_frames=frames, topk=c["topk"],
        sink_mask=c["sink_mask"], sink_budget=c["sink_budget"], index=idx_ref, mass=mass_ref)

    row = dict(case=name, bad_rows=bad_rows.numel(), rows=idx_ref.shape[0], route_note=route_note,
               mass=relative_error(mass, mass_ref.view(mass.shape)),
               num=relative_error(num, num_ref), den=relative_error(den, den_ref),
               selected=relative_error(sel, sel_ref), out=relative_error(out, out_ref),
               out_l2=relative_l2(out, out_ref))
    return row


CASES = [
    ("tiny", dict()),
    ("more heads", dict(heads=4, seed=1)),
    ("more frames", dict(frames=6, topk=3, seed=2)),
    ("more regions", dict(regions=4, topk=5, seed=3)),
    ("region 96", dict(region_len=96, seed=4)),
    ("region 65 (ragged)", dict(region_len=65, seed=5)),
    ("region 127 (ragged)", dict(region_len=127, regions=3, topk=4, seed=6)),
    ("region 66 (ragged)", dict(region_len=66, seed=20)),
    ("region 67 (ragged)", dict(region_len=67, seed=21)),
    ("region 68 (ragged)", dict(region_len=68, seed=22)),
    ("region 70 (ragged)", dict(region_len=70, seed=23)),
    # The suite used to stop at spatial 512 against CHUNK = 640, so the chunk loop never ran.
    ("two chunks (spatial 768)", dict(regions=12, region_len=64, topk=8, seed=24)),
    ("two chunks, ragged (spatial 975)", dict(regions=15, region_len=65, topk=9, seed=25)),
    # And it stopped at 6 frames, so build_shared_values never had more than one key-frame
    # block. 9 is the first count that has two; 21 is Wan2.1.
    ("9 frames (2 key-frame blocks)", dict(frames=9, topk=4, seed=26)),
    ("17 frames (3 blocks, ragged)", dict(frames=17, topk=7, seed=27)),
    ("21 frames (Wan2.1)", dict(frames=21, topk=8, seed=28)),
    ("21 frames, region 65", dict(frames=21, regions=3, region_len=65, topk=9, seed=29)),
    ("32 frames", dict(frames=32, topk=12, seed=30)),
    ("64 frames", dict(frames=64, topk=24, seed=31)),
    ("sink budget 1", dict(sink_budget=1, seed=7)),
    ("sink budget 2", dict(regions=4, topk=4, sink_budget=2, seed=8)),
    ("batch 2", dict(batch=2, seed=9)),
    ("wide", dict(frames=4, regions=6, region_len=64, topk=8, seed=10)),
    ("region 128", dict(region_len=128, seed=11)),
    ("region 192", dict(region_len=192, seed=12)),
    ("region 256", dict(region_len=256, seed=13)),
    ("region 160 (ragged)", dict(region_len=160, seed=14)),
    ("head dim 64", dict(dim=64, seed=15)),
    ("head dim 256", dict(dim=256, seed=16)),
    ("head dim 96", dict(dim=96, seed=17)),
    ("head dim 80 (ragged)", dict(dim=80, seed=18)),
    ("head dim 40 (ragged)", dict(dim=40, seed=19)),
]


def main():
    print(f"Routing must match every query block. Full-output relative L2 limit: {MAX_RELATIVE_L2:g}.")
    print("Mass, numerator, denominator, selected and output errors are max-absolute / reference max-absolute.")
    header = f"{'case':<34}{'bad/routes':>12}{'mass':>11}{'num':>11}{'den':>11}{'selected':>11}{'out':>11}{'out L2':>11}  result"
    print(header)
    print("-" * len(header))
    failures = 0
    for name, kw in CASES:
        r = run_case(name, **kw)
        finite = all(math.isfinite(r[k]) for k in ("mass", "num", "den", "selected", "out", "out_l2"))
        ok = finite and r["bad_rows"] == 0 and r["out_l2"] <= MAX_RELATIVE_L2
        failures += int(not ok)
        routes = f"{r['bad_rows']}/{r['rows']}"
        print(f"{name:<34}{routes:>12}{r['mass']:>11.2e}{r['num']:>11.2e}"
              f"{r['den']:>11.2e}{r['selected']:>11.2e}{r['out']:>11.2e}"
              f"{r['out_l2']:>11.2e}  {'PASS' if ok else 'FAIL'}", flush=True)
        if r["route_note"]:
            print(f"  {r['route_note']}")
    print("-" * len(header))
    print(f"{len(CASES) - failures}/{len(CASES)} forward cases passed.")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
