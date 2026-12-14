"""CUDA regressions for the public operator.

python -m tests.test_release_edges
python -m tests.test_release_edges --large-offset
PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck --error-exitcode 1 python -m tests.test_release_edges --bias-only
"""

import argparse

import torch

from frame_attention import frame_attention, merge_projection, prepare_pattern
from frame_attention.attention import TailProjection
from frame_attention.reconstruction import backward_frame_weights
from tests.reference import frame_attention_reference
from tests.test_backward import NAMES, check_relative_l2, evaluate
from tests.test_forward import make_case


def test_bias_boundary():
    dim = 80
    bias = torch.arange(dim, device="cuda", dtype=torch.float32)
    zero = torch.zeros(32, dim, device="cuda")
    with torch.no_grad():
        out = TailProjection.apply(zero, torch.ones_like(zero[:, 0]),
                                   torch.eye(dim, device="cuda"), bias, zero, False)
    torch.testing.assert_close(out, bias.to(out.dtype).expand_as(out), rtol=0, atol=0)


def test_pattern_split():
    c = make_case(region_len=65)
    normal, edge = prepare_pattern(c["pattern"], c["prior"])
    for tail in (edge[..., :0], edge[:1], edge.transpose(0, 1)):
        try:
            frame_attention(c["q"], c["k"], c["v"], (normal, tail), c["prior"], c["projection"],
                            num_frames=c["num_frames"], topk=c["topk"], sink_mask=c["sink_mask"])
        except ValueError as exc:
            assert "invalid pattern split" in str(exc)
        else:
            raise AssertionError("Invalid pattern split was accepted")


def test_small_dim_and_strides():
    c = make_case(dim=8, sink_budget=1)
    c["q"][..., 0] = 2
    c["q"] = c["q"][:, :1].expand_as(c["q"])
    regions = torch.arange(c["num_frames"] * c["regions"], device="cuda")
    c["k"][..., 0] = regions.repeat_interleave(c["spatial"] // c["regions"])
    w, b = c["projection"][:2]
    w = w.T
    b = torch.stack((b, -b), dim=1)[:, 0]
    sink = torch.tensor([True, False], device="cuda")[:1].expand(2)

    def evaluate(operator, pattern, weight, bias, mask):
        inputs = [tensor.detach().requires_grad_(True) for tensor in
                  (c["q"], c["k"], c["v"], weight, bias)]
        q, k, v, weight, bias = inputs
        out = operator(q, k, v, pattern, c["prior"], (weight, bias),
                       num_frames=c["num_frames"], topk=c["topk"], sink_mask=mask, sink_budget=1)
        grads = torch.autograd.grad(out, inputs, grad_outputs=c["v"].to(out.dtype))
        return (out.detach(), *grads)

    pattern = prepare_pattern(c["pattern"], c["prior"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        strided = evaluate(frame_attention, pattern, w, b, sink)
        contiguous = evaluate(frame_attention, pattern, w.contiguous(), b.contiguous(), sink.contiguous())
    reference = evaluate(frame_attention_reference, c["pattern"], w, b, sink)
    for name, got, same, exact in zip(("out", "dq", "dk", "dv", "dW", "db"), strided, contiguous, reference):
        for expected, limit in ((same, 0.001), (exact, 0.02)):
            error = torch.linalg.vector_norm(got.float() - expected.float())
            scale = torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)
            relative = (error / scale).item()
            if not relative <= limit:
                raise AssertionError(f"{name}: relative L2 {relative:g} exceeds {limit:g}")


def test_concentrated_attention():
    q = torch.ones((1, 1, 128, 64), device="cuda", dtype=torch.bfloat16)
    pattern = torch.full((1, 1, 64, 64), 1 / 64, device="cuda")
    prior = torch.ones((1, 1, 64), device="cuda")
    prepared = prepare_pattern(pattern, prior)
    projection = (torch.eye(64, device="cuda"), torch.zeros(64, device="cuda"))
    args = dict(num_frames=2, topk=1, sink_mask=torch.zeros(1, device="cuda", dtype=torch.bool))
    k = torch.zeros_like(q)
    v = torch.ones_like(q)

    # A logit gap of 18 leaves ~1.5e-8 on the tail. Zero the selected values to isolate it.
    k[:, :, :64] = 2.25
    v[:, :, :64] = 0
    expected = frame_attention_reference(q, k, v.float(), pattern, prior, projection, **args)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = frame_attention(q, k, v, prepared, prior, projection, **args)
    torch.testing.assert_close(out.float(), expected, rtol=0.02, atol=0)

    # At a gap of 12 the inverse tail mass exceeds 160,000. The final V gradient is finite.
    k[:, :, :64] = 1.5
    v.fill_(1).requires_grad_()
    v_ref = v.detach().float().requires_grad_()
    expected = frame_attention_reference(q, k, v_ref, pattern, prior, projection, **args)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = frame_attention(q, k, v, prepared, prior, projection, **args)
    dv, = torch.autograd.grad(out[0, 0, 0, 0], v)
    dv_ref, = torch.autograd.grad(expected[0, 0, 0, 0], v_ref)
    torch.testing.assert_close(dv.float(), dv_ref, rtol=0.02, atol=0)


def test_projection_precision():
    c = make_case(dim=64)
    w, b, down, up, scale = c["projection"]
    for unsupported in ((w.half(), b), (w, b, down.half(), up, scale)):
        try:
            merge_projection(unsupported)
        except ValueError as exc:
            assert "BF16 or FP32" in str(exc)
        else:
            raise AssertionError("FP16 projection tensor was accepted")

    down, up = down.bfloat16().requires_grad_(), up.bfloat16().requires_grad_()
    projection = (w, b, down, up, scale)
    expected_weight = w + (up.float() @ down.float()) * scale
    inputs = (c["q"], c["k"], c["v"], prepare_pattern(c["pattern"], c["prior"]), c["prior"], projection)
    args = dict(num_frames=c["num_frames"], topk=c["topk"], sink_mask=c["sink_mask"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        merged_weight, _ = merge_projection(projection)
        default = frame_attention(*inputs, **args)
        training = frame_attention(*inputs, **args, split_precision=True)
    torch.testing.assert_close(merged_weight, expected_weight, rtol=0, atol=0)
    torch.testing.assert_close(default, training, rtol=0, atol=0)


def check_large_offset():
    # Each batch contributes 2**25 shared elements. Batch 64 starts exactly at 2**31.
    batch, frames, regions, positions, dim = 65, 4, 64, 512, 256
    spatial = regions * 64
    shared = torch.ones((batch, positions, frames * regions, dim), device="cuda", dtype=torch.bfloat16)
    shared[-1].fill_(2)
    prior = torch.full((1, regions, spatial), 1 / regions, device="cuda")
    dnum = torch.ones((batch, frames, spatial, dim), device="cuda")
    dden = torch.zeros(dnum.shape[:-1], device="cuda")
    result = torch.empty((batch, frames, positions, frames * regions), device="cuda")
    backward_frame_weights[(batch * positions, 1)](
        shared, prior, dnum, dden, result, prior.stride(),
        H=1, F=frames, A=regions, HW=spatial, P=positions, D=dim, DP=dim, num_warps=2,
    )
    torch.testing.assert_close(result[0], torch.full_like(result[0], dim), rtol=0, atol=0)
    torch.testing.assert_close(result[-1], torch.full_like(result[-1], 2 * dim), rtol=0, atol=0)


def check_large_token_offsets():
    c = make_case(heads=1, frames=2, regions=2, region_len=65, dim=64, topk=1)
    # Route to the last region so selected K/V cross the boundary in both full and ragged tiles.
    c["q"][..., 0] = 4
    c["k"][..., -65:, 0] = 4
    grad_out = c["v"]
    expected = evaluate(c, grad_out, use_reference=True)

    # Interleave Q/K/V in one ~4.05 GiB allocation. Token 256 starts at 2**31 elements.
    length, dim = c["q"].shape[-2:]
    packed = torch.empty_strided((1, 1, length, 3 * dim), (0, 0, 1 << 23, 1),
                                 device="cuda", dtype=torch.bfloat16)
    for name, view in zip(("q", "k", "v"), packed.split(dim, dim=-1)):
        c[name] = view.copy_(c[name])
    actual = evaluate(c, grad_out, use_reference=False)
    for name, got, want in zip(NAMES, actual, expected):
        check_relative_l2(name, got, want)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bias-only", action="store_true")
    mode.add_argument("--large-offset", action="store_true", help="exercise the 32-bit boundary (~5.2 GiB)")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.large_offset:
        check_large_offset()
        check_large_token_offsets()
    elif args.bias_only:
        test_bias_boundary()
    else:
        test_bias_boundary()
        test_pattern_split()
        test_small_dim_and_strides()
        test_concentrated_attention()
        test_projection_precision()
    print("Release edge checks passed.")
