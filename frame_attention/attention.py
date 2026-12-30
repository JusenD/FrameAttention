import torch
import triton
import triton.language as tl

from .routing import FrameRouting
from .selected import SelectedAttention
from .reconstruction import TailReconstruction

HEAD_DIM_LIMIT = 256
REGION_LIMIT = 256
FRAME_LIMIT = 128


@triton.autotune(
    configs=[triton.Config({"BLOCK": blk}, num_warps=w) for blk in (32, 64, 128) for w in (4, 8)],
    key=["N", "D", "BK", "SPLIT"], warmup=5, rep=10,
)
@triton.jit
def project_tail(
    NUM, DEN, W, BIAS, SELECTED, OUT, N: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
    DP: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, DP)
    live = row < N
    den = tl.load(DEN + row, live, 1)
    inverse = tl.div_rn(1., tl.maximum(den, 1e-6))
    y = tl.zeros((BLOCK, DP), tl.float32)
    for start in range(0, D, BK):
        k = start + tl.arange(0, BK)
        num = tl.load(NUM + row[:, None] * D + k[None, :], live[:, None] & (k[None, :] < D), 0)
        x = num * inverse[:, None]
        w = tl.load(W + d[None, :] * D + k[:, None], (k[:, None] < D) & (d[None, :] < D), 0)
        xh, wh = x.to(tl.bfloat16), w.to(tl.bfloat16)
        y = tl.dot(xh, wh, y)
        if SPLIT:
            # Two first-order correction passes recover roughly FP32 accuracy. The second-order
            # term is below the output's own bf16 rounding and is never worth a pass.
            y = tl.dot(xh, (w - wh.to(tl.float32)).to(tl.bfloat16), y)
            y = tl.dot((x - xh.to(tl.float32)).to(tl.bfloat16), wh, y)
    bias = tl.load(BIAS + d, d < D, 0)
    selected = tl.load(SELECTED + row[:, None] * D + d[None, :], live[:, None] & (d[None, :] < D), 0)
    tl.store(OUT + row[:, None] * D + d[None, :], selected + y + bias[None, :],
             live[:, None] & (d[None, :] < D))


@triton.jit
def backward_project_input(
    NUM, DEN, W, G, DNUM, DDEN, N: tl.constexpr, BLOCK: tl.constexpr, D: tl.constexpr,
    DP: tl.constexpr, BK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, DP)
    live = row < N
    dx = tl.zeros((BLOCK, DP), tl.float32)
    for start in range(0, D, BK):
        k = start + tl.arange(0, BK)
        g = tl.load(G + row[:, None] * D + k[None, :], live[:, None] & (k[None, :] < D), 0)
        w = tl.load(W + k[:, None] * D + d[None, :], (k[:, None] < D) & (d[None, :] < D), 0)
        wh = w.to(tl.bfloat16)
        wl = (w - wh.to(tl.float32)).to(tl.bfloat16)
        dx = tl.dot(g, wl, tl.dot(g, wh, dx))
    num = tl.load(NUM + row[:, None] * D + d[None, :], live[:, None] & (d[None, :] < D), 0)
    den = tl.load(DEN + row, live, 1)
    safe = tl.maximum(den, 1e-6)
    inverse = tl.div_rn(1., safe)
    x = num * inverse[:, None]
    dn = dx * inverse[:, None]
    dd = tl.sum(-dx * x, axis=1) * inverse
    tl.store(DNUM + row[:, None] * D + d[None, :], dn, live[:, None] & (d[None, :] < D))
    tl.store(DDEN + row, tl.where(den >= 1e-6, dd, 0.), live)


@triton.jit
def backward_project_weight(
    NUM, DEN, G, PARTIAL, N: tl.constexpr, SPLITS: tl.constexpr, D: tl.constexpr,
    BD: tl.constexpr, BLOCK: tl.constexpr,
):
    output = tl.program_id(0) * BD + tl.arange(0, BD)
    input = tl.program_id(1) * BD + tl.arange(0, BD)
    split = tl.program_id(2).to(tl.int64)
    acc = tl.zeros((BD, BD), tl.float32)
    for start in range(split * BLOCK, N, SPLITS * BLOCK):
        row = start + tl.arange(0, BLOCK)
        live = row < N
        num = tl.load(NUM + row[:, None] * D + input[None, :], live[:, None] & (input[None, :] < D), 0)
        den = tl.load(DEN + row, live, 1)
        inverse = tl.div_rn(1., tl.maximum(den, 1e-6))
        x = num * inverse[:, None]
        g = tl.load(G + row[None, :] * D + output[:, None], live[None, :] & (output[:, None] < D), 0)
        high = x.to(tl.bfloat16)
        low = (x - high.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(g, low, tl.dot(g, high, acc))
    tl.store(PARTIAL + (split * D + output[:, None]) * D + input[None, :], acc,
             (output[:, None] < D) & (input[None, :] < D))


class TailProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, num, den, weight, bias, selected, split):
        dim = num.shape[-1]
        rows = den.numel()
        # Grad mode is off inside Function.forward, so ask autograd what it will need.
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(num, den, weight)
        out = torch.empty(num.shape, device=num.device, dtype=torch.bfloat16)
        padded_dim = max(16, triton.next_power_of_2(dim))
        project_tail[lambda meta: (triton.cdiv(rows, meta["BLOCK"]),)](
            num, den, weight, bias, selected, out, N=rows, D=dim,
            DP=padded_dim, BK=min(64, padded_dim), SPLIT=split)
        return out

    @staticmethod
    def backward(ctx, grad):
        num, den, weight = ctx.saved_tensors
        dim = num.shape[-1]
        rows = den.numel()
        splits = 256
        grad = grad.contiguous()
        dnum, dden = torch.empty_like(num), torch.empty_like(den)
        partial = torch.empty((splits, dim, dim), device=num.device, dtype=torch.float32)
        padded_dim = max(16, triton.next_power_of_2(dim))
        block = min(64, padded_dim)
        backward_project_input[(triton.cdiv(rows, 64),)](
            num, den, weight, grad, dnum, dden, N=rows, BLOCK=64, D=dim,
            DP=padded_dim, BK=block, num_warps=4)
        backward_project_weight[(triton.cdiv(dim, block), triton.cdiv(dim, block), splits)](
            num, den, grad, partial, N=rows, SPLITS=splits, D=dim, BD=block, BLOCK=64, num_warps=4)
        dw = partial.sum(0)
        db = grad.reshape(-1, dim).sum(0, dtype=torch.float32)
        return dnum, dden, dw, db, grad.float(), None


def prepare_pattern(pattern, prior=None):
    """Validate and split a frozen spatial template for `frame_attention`.

    Call this once per calibration. The pattern is [heads, regions, regions * region_len,
    region_len] and normalized over its last axis; `prior` is the matching [heads, regions,
    regions * region_len] and normalized over regions. Returns the pair that `frame_attention`
    expects as its `pattern` argument. The split is into a part whose region length is a whole
    number of 64-token tiles and the remainder, which the kernels handle on a separate path.
    """
    if pattern.ndim != 4:
        raise ValueError(f"pattern must be 4-D [heads, regions, spatial, region_len], "
                         f"got shape {tuple(pattern.shape)}")
    heads, regions, spatial, region_len = pattern.shape
    if not 64 <= region_len <= REGION_LIMIT:
        raise ValueError(f"region_len must be in [64, {REGION_LIMIT}], got {region_len}")
    if spatial != regions * region_len:
        raise ValueError(f"spatial must equal regions * region_len = {regions * region_len}, "
                         f"got {spatial}")
    if pattern.dtype != torch.float32 or not pattern.is_cuda or pattern.requires_grad:
        raise ValueError("pattern must be a frozen FP32 CUDA tensor "
                         f"(got {pattern.dtype}, cuda={pattern.is_cuda}, "
                         f"requires_grad={pattern.requires_grad})")
    if prior is not None:
        if prior.shape != (heads, regions, spatial):
            raise ValueError(f"prior must have shape {(heads, regions, spatial)}, "
                             f"got {tuple(prior.shape)}")
        if prior.dtype != torch.float32 or prior.device != pattern.device or prior.requires_grad:
            raise ValueError("prior must be a frozen FP32 tensor on the pattern's device")
    full = region_len // 64 * 64
    return pattern[..., :full].contiguous(), pattern[..., full:].contiguous()


def merge_projection(projection):
    """Fold a LoRA update into the tail projection weight.

    `frame_attention` does this per call when handed the five-tuple, which is a small matmul and
    a few launches on every layer of every step. Call this once after loading and pass the
    resulting pair instead.
    """
    if len(projection) not in (2, 5):
        raise ValueError("projection must be (weight, bias) or (weight, bias, down, up, scale)")
    weight, bias, *adapter = projection
    for x in (weight, bias, *adapter):
        if isinstance(x, torch.Tensor) and x.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("projection tensors must be BF16 or FP32")
    if adapter:
        down, up, scaling = adapter
        with torch.autocast("cuda", enabled=False):
            weight = weight + (up.float() @ down.float()) * scaling
    return weight.contiguous(), bias.contiguous()


def frame_attention(q, k, v, pattern, prior, projection, *, num_frames, topk, sink_mask,
                    sink_budget=0, split_precision=None, gate_type="projection", hidden_states=None):
    """Frame Attention over q, k, v laid out as [batch, heads, frames * regions * region_len, dim].

    `pattern` comes from `prepare_pattern`, `prior` is the region prior, and `projection` is
    either (weight, bias) or (weight, bias, lora_down, lora_up, lora_scale); see
    `merge_projection`. `topk` counts selected regions per query block and `sink_budget` reserves
    slots in the first key frame for heads flagged in `sink_mask`.

    By default, add the projected tail to the selected output. With `gate_type="sigmoid"`,
    project `hidden_states` [batch, tokens, hidden_dim] to one logit per head and token.
    Its sigmoid weights the selected output, and the complement weights the normalized tail.

    `split_precision` controls the two matmuls that consume a normalized probability or an
    already-approximate tail: the exact branch's probability-value product and the tail
    projection. The default follows autograd, emulating FP32 while gradients are needed and
    otherwise matching the bf16 inputs that dense attention kernels use.
    """
    normal, edge = pattern
    if edge.ndim == 3:
        edge = edge.unsqueeze(-1)
    heads, regions, spatial, full = normal.shape
    region_len = full + edge.shape[-1]
    if (edge.shape[:-1] != normal.shape[:-1] or not edge.is_contiguous()
            or full % 64 or edge.shape[-1] >= 64
            or not 64 <= region_len <= REGION_LIMIT or spatial != regions * region_len):
        raise ValueError("invalid pattern split. Pass both tensors returned by prepare_pattern")
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f"q, k and v must share one [batch, heads, sequence, dim] shape; got "
                         f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    batch, q_heads, length, dim = q.shape
    if any(x.dtype != torch.bfloat16 or not x.is_cuda or x.device != q.device for x in (q, k, v)):
        raise ValueError("q, k and v must be BF16 CUDA tensors on one device")
    if not 1 <= dim <= HEAD_DIM_LIMIT:
        raise ValueError(f"head dim must be in [1, {HEAD_DIM_LIMIT}], got {dim}")
    if not 1 <= num_frames <= FRAME_LIMIT:
        raise ValueError(f"num_frames must be in [1, {FRAME_LIMIT}], got {num_frames}")
    if length != num_frames * spatial:
        raise ValueError(f"sequence length must be num_frames * regions * region_len = "
                         f"{num_frames * spatial} for this calibration, got {length}")
    if q_heads != heads:
        raise ValueError(f"calibration is for {heads} heads, q has {q_heads}")
    if not 1 <= topk < num_frames * regions:
        raise ValueError(f"topk must be in [1, {num_frames * regions}), got {topk}")
    if not 0 <= sink_budget <= min(topk, regions):
        raise ValueError(f"sink_budget must be in [0, {min(topk, regions)}], got {sink_budget}")
    if sink_mask.shape != (heads,) or sink_mask.dtype != torch.bool or sink_mask.device != q.device:
        raise ValueError(f"sink_mask must be a CUDA bool vector of length {heads}")
    if prior.shape != (heads, regions, spatial):
        raise ValueError(f"prior must have shape {(heads, regions, spatial)}")
    if any(x.dtype != torch.float32 or x.device != q.device or x.requires_grad
           for x in (normal, edge, prior)):
        raise ValueError("prepared pattern and prior must be frozen FP32 tensors on q's device")

    if gate_type == "projection":
        if hidden_states is not None:
            raise ValueError("hidden_states requires gate_type='sigmoid'")
        shape = (dim, dim)
    elif gate_type == "sigmoid":
        if (hidden_states is None or hidden_states.ndim != 3
                or hidden_states.shape[:2] != (batch, length) or hidden_states.size(-1) == 0):
            raise ValueError(f"hidden_states must have shape [{batch}, {length}, hidden_dim]")
        if hidden_states.device != q.device or hidden_states.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("hidden_states must be BF16 or FP32 on q's device")
        shape = (heads, hidden_states.size(-1))
    else:
        raise ValueError("gate_type must be 'projection' or 'sigmoid'")

    weight, bias = merge_projection(projection)
    if weight.shape != shape or bias.shape != shape[:1]:
        raise ValueError(f"projection must have weight shape {shape} and bias shape {shape[:1]}")
    if weight.device != q.device or bias.device != q.device:
        raise ValueError("projection weight and bias must be on the same device as q")
    if split_precision is None:
        split_precision = torch.is_grad_enabled() and any(
            x is not None and x.requires_grad for x in (q, k, v, weight, bias, hidden_states))

    indices, mass = FrameRouting.apply(q, k, num_frames, spatial, regions, topk, sink_mask,
                                       sink_budget)
    numerator, denominator = TailReconstruction.apply(mass, normal, edge, prior, v, num_frames,
                                                      spatial, regions)
    selected = SelectedAttention.apply(q, k, v, indices, num_frames, spatial, regions,
                                       split_precision)
    if gate_type == "sigmoid":
        with torch.autocast("cuda", enabled=False):
            logits = torch.nn.functional.linear(hidden_states.float(), weight.float(), bias.float())
            gate = logits.sigmoid().transpose(1, 2).unsqueeze(-1)
            tail = numerator / denominator.clamp_min(1e-6).unsqueeze(-1)
            return torch.lerp(tail, selected, gate).to(q.dtype)
    return TailProjection.apply(numerator, denominator, weight, bias, selected, split_precision)
