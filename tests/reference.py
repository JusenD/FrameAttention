"""Readable PyTorch reference for Frame Attention.

This module exists to pin down what the Triton kernels are supposed to compute. It is written
from the equations, runs in FP32, and materializes intermediates that the kernels deliberately
avoid, so it is far slower and far more memory hungry than the real implementation. Use it on
small shapes only.

Geometry, matching the kernels:

    frames F, regions per frame A, tokens per region L, head dim D
    spatial M = A * L tokens per frame, sequence length N = F * M
    q, k, v are [B, H, N, D], ordered by frame, then region, then token within the region
    a region is the pair r = (g, a): spatial block a of key frame g, so there are F * A regions
    queries are routed in blocks of QUERY_BLOCK tokens, which do not have to align with regions

Calibration (frozen):

    pattern S[h, a, x, l]  spatial template: weight of query position x on token l of region a,
                           normalized over l
    prior[h, a, x]         c_a(x), share of frame mass that region a takes for query x,
                           normalized over a
"""

import torch
import torch.nn.functional as F_

QUERY_BLOCK = 64


def pool_queries(q, frames, spatial, block=QUERY_BLOCK):
    """Mean-pool queries over blocks of `block` tokens, within each frame."""
    b, h, n, d = q.shape
    groups = (spatial + block - 1) // block
    out = q.new_zeros((b, h, frames * groups, d), dtype=torch.float32)
    x = q.float().view(b, h, frames, spatial, d)
    for g in range(groups):
        lo, hi = g * block, min((g + 1) * block, spatial)
        out[:, :, g::groups] = x[:, :, :, lo:hi].mean(dim=3)
    return out.view(b * h, frames * groups, d)


def pool_keys(k, frames, spatial, regions):
    """Mean-pool keys over regions."""
    b, h, n, d = k.shape
    x = k.float().view(b, h, frames * regions, spatial // regions, d).mean(dim=3)
    return x.view(b * h, frames * regions, d)


def routing_logits(q, k, frames, spatial, regions):
    qm = pool_queries(q, frames, spatial)
    km = pool_keys(k, frames, spatial, regions)
    return torch.bmm(qm, km.transpose(1, 2)) * q.shape[-1] ** -0.5


def select_and_mass(logits, frames, regions, topk, sink_mask, sink_budget):
    """Top-k region selection per query block, plus the mass left on unselected regions.

    `logits` is [B, H, F, groups, F*A]; the result is flattened to rows = B*H*F*groups, which is
    the order the kernels use. For heads whose sink flag is set, the first `sink_budget` slots are
    reserved for regions of the first key frame; every other slot is a plain top-k. Frame mass is
    a softmax over all regions summed within each key frame, assigned to the frame's unselected
    regions.
    """
    b, h, f, g, units = logits.shape
    rows = b * h * f * g
    z = logits.reshape(rows, units).float()
    frame_mass = torch.softmax(z, dim=-1).view(rows, frames, regions).sum(-1)
    sink = sink_mask.view(1, h, 1, 1).expand(b, h, f, g).reshape(rows, 1)
    first_frame = torch.arange(units, device=z.device).view(1, -1) < regions

    index = torch.empty((rows, topk), dtype=torch.int64, device=z.device)
    taken = torch.zeros((rows, units), dtype=torch.bool, device=z.device)
    work = z.clone()
    for j in range(sink_budget):
        pick = torch.where(sink & ~first_frame, torch.full_like(work, -float("inf")), work)
        pick = pick.argmax(dim=-1, keepdim=True)
        index[:, j:j + 1] = pick
        taken.scatter_(1, pick, True)
        work.scatter_(1, pick, -float("inf"))
    if topk > sink_budget:
        # Equal routing scores select the lower region index.
        rest = work.argsort(dim=-1, descending=True, stable=True)[:, :topk - sink_budget]
        index[:, sink_budget:] = rest
        taken.scatter_(1, rest, True)

    keep = ~taken
    mass = torch.where(keep, frame_mass.repeat_interleave(regions, dim=-1), torch.zeros_like(z))
    return index, mass, keep


def shared_values(pattern, prior, v, frames, spatial, regions):
    """B[b, h, x, (g, a), :] = c_a(x) * sum_l S[h, a, x, l] * v[b, h, g, a, l, :]."""
    b, h, n, d = v.shape
    L = spatial // regions
    vv = v.float().view(b, h, frames, regions, L, d)
    # [h, a, x, l] x [b, h, g, a, l, d] -> [b, h, x, g, a, d]
    out = torch.einsum("haxl,bhgald->bhxgad", pattern.float(), vv)
    out = out * prior.float().permute(0, 2, 1)[None, :, :, None, :, None]
    return out.reshape(b, h, spatial, frames * regions, d)


def tail_branch(mass, pattern, prior, v, frames, spatial, regions):
    """Numerator and denominator of the template branch, before normalization."""
    b, h, n, d = v.shape
    groups = (spatial + QUERY_BLOCK - 1) // QUERY_BLOCK
    shared = shared_values(pattern, prior, v, frames, spatial, regions)
    m = mass.view(b, h, frames, groups, frames * regions).float()
    block_of = torch.arange(spatial, device=v.device) // QUERY_BLOCK
    mm = m[:, :, :, block_of, :]                                   # [b, h, fq, x, u]
    numerator = torch.einsum("bhqxu,bhxud->bhqxd", mm, shared)
    frame_sum = m.view(b, h, frames, groups, frames, regions).sum(4)
    denominator = torch.einsum("bhqxa,hax->bhqx",
                               frame_sum[:, :, :, block_of, :], prior.float())
    return numerator.reshape(b, h, n, d), denominator.reshape(b, h, n)


def selected_branch(q, k, v, index, frames, spatial, regions):
    """Exact softmax attention over the union of the selected regions of each query block."""
    b, h, n, d = q.shape
    L = spatial // regions
    groups = (spatial + QUERY_BLOCK - 1) // QUERY_BLOCK
    topk = index.shape[-1]
    idx = index.view(b, h, frames, groups, topk)
    out = torch.zeros((b, h, n, d), dtype=torch.float32, device=q.device)
    qf = q.float()
    kf = k.float().view(b, h, frames * regions, L, d)
    vf = v.float().view(b, h, frames * regions, L, d)
    for fq in range(frames):
        for g in range(groups):
            lo = g * QUERY_BLOCK
            hi = min(lo + QUERY_BLOCK, spatial)
            qq = qf[:, :, fq * spatial + lo:fq * spatial + hi]      # [b, h, t, d]
            sel = idx[:, :, fq, g]                                  # [b, h, topk]
            kk = torch.gather(kf, 2, sel[..., None, None].expand(-1, -1, -1, L, d))
            vv = torch.gather(vf, 2, sel[..., None, None].expand(-1, -1, -1, L, d))
            kk = kk.reshape(b, h, topk * L, d)
            vv = vv.reshape(b, h, topk * L, d)
            scores = torch.einsum("bhtd,bhsd->bhts", qq, kk) * d ** -0.5
            out[:, :, fq * spatial + lo:fq * spatial + hi] = torch.einsum(
                "bhts,bhsd->bhtd", torch.softmax(scores, dim=-1), vv)
    return out


def frame_attention_reference(q, k, v, pattern, prior, projection, *, num_frames, topk,
                              sink_mask, sink_budget=0, index=None, mass=None,
                              gate_type="projection", hidden_states=None):
    """Full forward pass. Pass `index`/`mass` to bypass routing and isolate the two branches."""
    b, h, n, d = q.shape
    frames = num_frames
    spatial = n // frames
    regions = pattern.shape[1]
    weight, bias = projection[:2]

    if index is None or mass is None:
        groups = (spatial + QUERY_BLOCK - 1) // QUERY_BLOCK
        logits = routing_logits(q, k, frames, spatial, regions)
        logits = logits.view(b, h, frames, groups, frames * regions)
        index, mass, _ = select_and_mass(logits, frames, regions, topk, sink_mask, sink_budget)

    num, den = tail_branch(mass, pattern, prior, v, frames, spatial, regions)
    sel = selected_branch(q, k, v, index, frames, spatial, regions)
    effective = weight.float()
    if len(projection) == 5:
        down, up, scaling = projection[2:]
        effective = effective + (up.float() @ down.float()) * scaling
    tail = num / den.clamp_min(1e-6).unsqueeze(-1)
    if gate_type == "sigmoid":
        logits = torch.einsum("bnc,hc->bhn", hidden_states.float(), effective)
        gate = (logits + bias.float()[None, :, None]).sigmoid().unsqueeze(-1)
        return gate * sel + (1 - gate) * tail
    if gate_type != "projection":
        raise ValueError(f"unknown gate type {gate_type!r}")
    return sel + (tail @ effective.T + bias.float())
