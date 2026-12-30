"""Check training outputs and gradients against FP32 PyTorch autograd.

python -m tests.test_backward
python -m tests.test_backward --one-case spatial-715
"""

import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests import reference as ref
from tests.test_forward import MAX_RELATIVE_L2, make_case


NAMES = ("out", "dq", "dk", "dv", "dW", "db", "dDown", "dUp")
CASES = {
    "tiny": {},
    "more frames": dict(frames=6, topk=3, seed=2),
    "region 65 (ragged)": dict(region_len=65, seed=5),
    "sink budget 1": dict(sink_budget=1, seed=7),
    "head dim 64": dict(dim=64, seed=3),
    "head dim 256": dict(dim=256, seed=4),
    "head dim 40 (ragged)": dict(dim=40, seed=6),
    "head dim 80, region 65": dict(dim=80, region_len=65, seed=8),
    "small-8": dict(dim=8, sink_budget=1, seed=101),
    "small-80": dict(dim=80, region_len=65, sink_budget=1, seed=102),
    "small-256": dict(dim=256, batch=2, sink_budget=1, seed=103),
    "spatial-650": dict(dim=80, regions=10, region_len=65, topk=6, sink_budget=2, seed=104),
    "spatial-715": dict(dim=128, regions=11, region_len=65, topk=7, sink_budget=2, seed=105),
    "region-96": dict(dim=80, region_len=96, sink_budget=1, seed=106),
    "region-192": dict(dim=64, region_len=192, sink_budget=1, seed=107),
}


@torch.no_grad()
def check_routes(c):
    from frame_attention.routing import FrameRouting

    q, k = c["q"], c["k"]
    frames, spatial, regions = c["num_frames"], c["spatial"], c["regions"]
    topk, sink, reserve = c["topk"], c["sink_mask"], c["sink_budget"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual, _ = FrameRouting.apply(q, k, frames, spatial, regions, topk, sink, reserve)
    groups = (spatial + ref.QUERY_BLOCK - 1) // ref.QUERY_BLOCK
    with torch.autocast("cuda", enabled=False):
        logits = ref.routing_logits(q.float(), k.float(), frames, spatial, regions)
        logits = logits.view(*q.shape[:2], frames, groups, frames * regions)
        expected, _, _ = ref.select_and_mass(logits, frames, regions, topk, sink, reserve)
    actual = actual.reshape_as(expected).long().sort(-1).values
    expected = expected.sort(-1).values
    bad_rows = (actual != expected).any(-1).nonzero().flatten()
    if bad_rows.numel():
        row = bad_rows[0].item()
        raise AssertionError(f"routing differs on {bad_rows.numel()}/{len(expected)} rows; "
                             f"row {row}: kernel {actual[row].tolist()}, FP32 {expected[row].tolist()}")


def evaluate(c, grad_out, use_reference):
    inputs = (c["q"], c["k"], c["v"], *c["projection"][:4])
    # FP32 leaves preserve the exact BF16 input values while accumulating reference gradients in FP32.
    leaves = [(x.float() if use_reference else x).detach().requires_grad_(True) for x in inputs]
    q, k, v, weight, bias, down, up = leaves
    projection = (weight, bias, down, up, c["projection"][4])
    if use_reference:
        operator, pattern = ref.frame_attention_reference, c["pattern"]
    else:
        from frame_attention import frame_attention, prepare_pattern
        operator, pattern = frame_attention, prepare_pattern(c["pattern"], c["prior"])
    with torch.autocast(q.device.type, dtype=torch.bfloat16, enabled=not use_reference):
        out = operator(q, k, v, pattern, c["prior"], projection, num_frames=c["num_frames"],
                       topk=c["topk"], sink_mask=c["sink_mask"], sink_budget=c["sink_budget"])
    with torch.autocast(q.device.type, enabled=False):
        grads = torch.autograd.grad(out, leaves, grad_outputs=grad_out.to(out.dtype))
    return (out.detach(), *grads)


def check_relative_l2(name, got, want):
    if want.dtype != torch.float32:
        raise AssertionError(f"{name}: expected FP32 reference, got {want.dtype}")
    want = want.double()
    scale = torch.linalg.vector_norm(want).item()
    if not math.isfinite(scale) or scale == 0:
        raise AssertionError(f"{name}: invalid reference L2 norm {scale:g}")
    relative = torch.linalg.vector_norm(got.double() - want).item() / scale
    if not relative <= MAX_RELATIVE_L2:
        raise AssertionError(f"{name}: relative L2 {relative:g} exceeds limit {MAX_RELATIVE_L2:g} "
                             "or is non-finite")
    return relative


def run_case(name):
    kw = CASES[name]
    c = make_case(**kw)
    check_routes(c)
    q = c["q"]
    generator = torch.Generator(device=q.device).manual_seed(10000 + kw.get("seed", 0))
    grad_out = torch.randn(q.shape, device=q.device, dtype=torch.bfloat16, generator=generator)
    got = evaluate(c, grad_out, use_reference=False)
    want = evaluate(c, grad_out, use_reference=True)
    return [check_relative_l2(label, a, b) for label, a, b in zip(NAMES, got, want)]


def run_cases(cases):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"{'case':<22} " + " ".join(f"{label:>9}" for label in NAMES))
    failures = []
    for name in cases:
        try:
            errors = run_case(name)
        except AssertionError as error:
            print(f"FAIL {name}: {error}", flush=True)
            failures.append(name)
        else:
            print(f"{name:<22} " + " ".join(f"{value:9.2e}" for value in errors), flush=True)
    if failures:
        raise AssertionError(f"Backward checks failed: {', '.join(failures)}")
    print(f"Passed all {len(cases)} backward cases (relative L2 limit {MAX_RELATIVE_L2:.0%}).")


def test_backward():
    run_cases(CASES)


def test_sigmoid():
    from frame_attention import frame_attention, prepare_pattern

    torch.backends.cuda.matmul.allow_tf32 = False
    c = make_case(batch=2, region_len=65, sink_budget=1, seed=7)
    check_routes(c)
    q, k, v = c["q"], c["k"], c["v"]
    b, h, n, d = q.shape
    rng = torch.Generator(device=q.device).manual_seed(19)
    hidden = torch.randn(b, n, 96, device=q.device, generator=rng, dtype=q.dtype)
    weight = torch.randn(h, 96, device=q.device, generator=rng) / 96**0.5
    bias = torch.randn(h, device=q.device, generator=rng)
    grad = torch.randn(b, n, h, d, device=q.device, generator=rng, dtype=q.dtype).transpose(1, 2)
    options = dict(num_frames=c["num_frames"], topk=c["topk"], sink_mask=c["sink_mask"],
                   sink_budget=c["sink_budget"], gate_type="sigmoid")
    inputs = (q, k, v, hidden, weight, bias)
    for x in inputs:
        x.requires_grad_()
    pattern = prepare_pattern(c["pattern"], c["prior"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = frame_attention(q, k, v, pattern, c["prior"], (weight, bias),
                              hidden_states=hidden, **options)
    assert out.dtype == q.dtype
    got = torch.autograd.grad(out, inputs, grad)

    leaves = [x.detach().float().requires_grad_() for x in inputs]
    expected = ref.frame_attention_reference(*leaves[:3], c["pattern"], c["prior"], leaves[4:],
                                            hidden_states=leaves[3], **options)
    want = torch.autograd.grad(expected, leaves, grad.float())
    check_relative_l2("sigmoid output", out, expected)
    for name, actual, target in zip(("dq", "dk", "dv", "dh", "dW", "db"), got, want):
        check_relative_l2(f"sigmoid {name}", actual, target)
    print("Passed sigmoid output and gradient checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one-case", choices=CASES)
    args = parser.parse_args()
    run_cases([args.one_case] if args.one_case else CASES)
    if args.one_case is None:
        test_sigmoid()
