import torch
import triton
import triton.language as tl


@triton.jit
def pool_blocks(
    X, OUT, stride: tl.constexpr, H: tl.constexpr, F: tl.constexpr, HW: tl.constexpr,
    GROUPS: tl.constexpr, BLOCK: tl.constexpr, D: tl.constexpr, DP: tl.constexpr,
):
    group = tl.program_id(0).to(tl.int64)
    g = group % GROUPS
    frame = group // GROUPS % F
    head = group // (GROUPS * F) % H
    batch = group // (GROUPS * F * H)
    channel = tl.arange(0, DP).to(tl.int64)
    width = tl.minimum(BLOCK, HW - g * BLOCK)
    base = X + batch * stride[0] + head * stride[1] + channel * stride[3]
    inside = channel < D
    total = tl.zeros((DP,), tl.float32)
    for i in range(BLOCK):
        pos = frame * HW + g * BLOCK + i
        total += tl.load(base + pos * stride[2], inside & (i < width), 0.0).to(tl.float32)
    tl.store(OUT + group * D + channel, total / width, inside)


@triton.jit
def backward_pool(
    GRAD, DX, stride: tl.constexpr, H: tl.constexpr, F: tl.constexpr, HW: tl.constexpr,
    GROUPS: tl.constexpr, BLOCK: tl.constexpr, D: tl.constexpr, DP: tl.constexpr,
):
    group = tl.program_id(0).to(tl.int64)
    g = group % GROUPS
    frame = group // GROUPS % F
    head = group // (GROUPS * F) % H
    batch = group // (GROUPS * F * H)
    channel = tl.arange(0, DP).to(tl.int64)
    width = tl.minimum(BLOCK, HW - g * BLOCK)
    inside = channel < D
    grad = tl.load(GRAD + group * D + channel, inside, 0.0) / width
    base = DX + batch * stride[0] + head * stride[1] + channel * stride[3]
    for i in range(BLOCK):
        pos = frame * HW + g * BLOCK + i
        tl.store(base + pos * stride[2], grad, inside & (i < width))


@triton.jit
def split_matmul_kernel(
    A, B, C, sa: tl.constexpr, sb: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SCALE: tl.constexpr,
):
    """FP32 matmul, split into bf16 high and low halves so the tensor cores carry roughly
    sixteen mantissa bits. Well above what the routing scores and their softmax need."""
    batch = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64) * BM + tl.arange(0, BM)
    col = tl.program_id(2).to(tl.int64) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK).to(tl.int64)
    result = tl.zeros((BM, BN), tl.float32)
    for start in tl.range(0, K, BK):
        index = start + inner
        a = tl.load(A + batch * sa[0] + row[:, None] * sa[1] + index[None, :] * sa[2],
                    (row[:, None] < M) & (index[None, :] < K), 0)
        b = tl.load(B + batch * sb[0] + index[:, None] * sb[1] + col[None, :] * sb[2],
                    (index[:, None] < K) & (col[None, :] < N), 0)
        ah = a.to(tl.bfloat16)
        al = (a - ah.to(tl.float32)).to(tl.bfloat16)
        bh = b.to(tl.bfloat16)
        bl = (b - bh.to(tl.float32)).to(tl.bfloat16)
        result = tl.dot(ah, bh, result)
        result = tl.dot(ah, bl, result)
        result = tl.dot(al, bh, result)
    tl.store(C + batch * M * N + row[:, None] * N + col[None, :], result * SCALE,
             (row[:, None] < M) & (col[None, :] < N))


def split_matmul(a, b, output_scale=1.0):
    batch, rows, inner = a.shape
    cols = b.shape[-1]
    out = torch.empty((batch, rows, cols), device=a.device, dtype=torch.float32)
    bm = max(16, min(64, triton.next_power_of_2(rows)))
    bn = max(16, min(128, triton.next_power_of_2(cols)))
    bk = max(16, min(64, triton.next_power_of_2(inner)))
    split_matmul_kernel[(batch, triton.cdiv(rows, bm), triton.cdiv(cols, bn))](
        a, b, out, a.stride(), b.stride(),
        M=rows, N=cols, K=inner, BM=bm, BN=bn, BK=bk, SCALE=output_scale,
        num_warps=4, num_stages=3 if inner >= 768 or rows >= 500 else 1)
    return out


@triton.autotune(
    configs=[triton.Config({}, num_warps=w) for w in (2, 4, 8, 16)],
    key=["H", "F", "QB", "A", "TOPK", "RESERVE", "BU"],
    warmup=5, rep=10,
)
@triton.jit
def select_regions(
    LOGITS, SINK, INDEX, MASS, KEEP, H: tl.constexpr, F: tl.constexpr, QB: tl.constexpr,
    A: tl.constexpr, TOPK: tl.constexpr, RESERVE: tl.constexpr, BU: tl.constexpr,
    BF: tl.constexpr, BA: tl.constexpr, KPAD: tl.constexpr, SINK_STRIDE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    sink = tl.load(SINK + (row // (F * QB) % H) * SINK_STRIDE)
    f, a = tl.arange(0, BF), tl.arange(0, BA)
    unit = f[:, None] * A + a[None, :]
    valid = (f[:, None] < F) & (a[None, :] < A)
    z = tl.load(LOGITS + row * F * A + unit, valid, -float("inf")).to(tl.float32)
    exp = tl.where(valid, tl.exp(z - tl.max(z)), 0.0)
    frame_mass = tl.sum(exp / tl.sum(exp), axis=1)

    u = tl.arange(0, BU)
    ranks = tl.arange(0, KPAD)
    scores = tl.load(LOGITS + row * F * A + u, u < F * A, -float('inf')).to(tl.float32)
    # Reinterpret float32 as an unsigned integer that compares in the same order, so that the
    # selection below is integer work. Zero is left free to mark "out of the running".
    bits = tl.where(scores == 0., 0., scores).to(tl.uint32, bitcast=True)
    ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
    ordered = tl.where(u < F * A, ordered, 0)
    selected = tl.zeros((KPAD,), tl.int32)
    reserved = tl.full((BU,), False, tl.int1)
    for j in range(RESERVE):
        best = tl.max(tl.where((u < A) | (sink == 0), ordered, 0))
        index = tl.min(tl.where((ordered == best) & ((u < A) | (sink == 0)), u, BU - 1))
        selected = tl.where(ranks == j, index.to(tl.int32), selected)
        reserved |= u == index
        ordered = tl.where(u == index, 0, ordered)
    if TOPK > RESERVE:
        # Binary search for the (TOPK - RESERVE)-th largest score, one bit at a time. This is
        # O(BU) per bit with no permutation to materialize, where a full sort of the row would
        # be O(BU log^2 BU) and dominates once the sequence is long.
        want: tl.constexpr = TOPK - RESERVE
        threshold = tl.zeros((), tl.uint32)
        for bit in tl.static_range(31, -1, -1):
            candidate = threshold | (tl.full((), 1, tl.uint32) << bit)
            if tl.sum(tl.where(ordered >= candidate, 1, 0)) >= want:
                threshold = candidate
        # Scores may tie on the threshold; break towards the lower region index, as a sort on
        # (score, -index) would. A prefix sum ranks the tied group and turns the winners into
        # output slots, which are scattered straight into INDEX.
        clear = ordered > threshold
        tied = ordered == threshold
        short = want - tl.sum(tl.where(clear, 1, 0))
        above = clear | (tied & (tl.cumsum(tied.to(tl.int32), 0) - 1 < short))
        reserved |= above
        slot = tl.cumsum(above.to(tl.int32), 0) - 1
        tl.store(INDEX + row * TOPK + RESERVE + slot, u.to(tl.int32), above)
    tl.store(INDEX + row * TOPK + ranks, selected, ranks < RESERVE)
    keep = ~reserved
    mass = tl.gather(frame_mass, tl.minimum(u // A, BF - 1), 0)
    tl.store(MASS + row * F * A + u, tl.where(keep, mass, 0.), u < F * A)
    tl.store(KEEP + row * F * A + u, keep, u < F * A)


@triton.jit
def backward_frame_mass(
    LOGITS, KEEP, DMASS, DLOGITS, F: tl.constexpr, A: tl.constexpr, U: tl.constexpr, BF: tl.constexpr,
    BA: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    f, a = (tl.arange(0, BF), tl.arange(0, BA))
    u = f[:, None] * A + a[None, :]
    valid = (f[:, None] < F) & (a[None, :] < A)
    z = tl.load(LOGITS + row * U + u, valid, other=-float('inf')).to(tl.float32)
    e = tl.exp(z - tl.max(z))
    e = tl.where(valid, e, 0.0)
    prob = e / tl.sum(e)
    keep = tl.load(KEEP + row * U + u, valid, other=0)
    dm = tl.load(DMASS + row * U + u, valid, other=0.0).to(tl.float32)
    df = tl.sum(tl.where(keep, dm, 0.0), axis=1)[:, None]
    dot = tl.sum(prob * df)
    tl.store(DLOGITS + row * U + u, prob * (df - dot), valid)


def _pool(x, out, frames, heads, spatial, block, count, dim):
    pool_blocks[(out.shape[0] * frames * count,)](
        x, out, x.stride(), H=heads, F=frames, HW=spatial, GROUPS=count, BLOCK=block,
        D=dim,
        DP=triton.next_power_of_2(dim), num_warps=4)


class FrameRouting(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, frames, spatial, regions, topk, sink, reserve):
        batch, heads, _, width = q.shape
        groups = triton.cdiv(spatial, 64)
        qm = torch.empty((batch * heads, frames * groups, width), device=q.device, dtype=torch.float32)
        km = torch.empty((batch * heads, frames * regions, width), device=q.device, dtype=torch.float32)
        _pool(q, qm, frames, heads, spatial, 64, groups, width)
        _pool(k, km, frames, heads, spatial, spatial // regions, regions, width)
        logits = split_matmul(qm, km.transpose(1, 2), width ** -0.5).reshape(
            batch, heads, frames, groups, frames * regions)
        index = torch.empty((*logits.shape[:-1], topk), device=q.device, dtype=torch.int32)
        mass = torch.empty_like(logits)
        keep = torch.empty_like(logits, dtype=torch.bool)
        bu = triton.next_power_of_2(frames * regions)
        select_regions[(batch * heads * frames * groups,)](
            logits, sink, index, mass, keep, H=heads, F=frames, QB=groups, A=regions, TOPK=topk,
            RESERVE=reserve, BU=bu, BF=triton.next_power_of_2(frames),
            BA=triton.next_power_of_2(regions), KPAD=triton.next_power_of_2(topk),
            SINK_STRIDE=sink.stride(0))
        ctx.save_for_backward(qm, km, logits, keep)
        ctx.inputs = [(x.shape, x.dtype) for x in (q, k)]
        ctx.geometry = batch, heads, frames, spatial, regions, groups
        ctx.mark_non_differentiable(index)
        return index, mass

    @staticmethod
    def backward(ctx, _, dmass):
        qm, km, logits, keep = ctx.saved_tensors
        batch, heads, frames, spatial, regions, groups = ctx.geometry
        width = qm.shape[-1]
        dz = torch.empty_like(logits)
        backward_frame_mass[(batch * heads * frames * groups,)](
            logits, keep, dmass.contiguous(), dz, F=frames, A=regions, U=frames * regions,
            BF=triton.next_power_of_2(frames), BA=triton.next_power_of_2(regions), num_warps=4)
        dz = dz.reshape(batch * heads, frames * groups, frames * regions) * (width ** -0.5)
        dq = split_matmul(dz, km)
        dk = split_matmul(qm.transpose(1, 2), dz).transpose(1, 2).contiguous()
        grads = []
        for grad, meta, block, count in zip((dq, dk), ctx.inputs, (64, spatial // regions),
                                            (groups, regions)):
            shape, dtype = meta
            dx = torch.empty(shape, device=grad.device, dtype=dtype)
            backward_pool[(batch * heads * frames * count,)](
                grad, dx, dx.stride(), H=heads, F=frames, HW=spatial, GROUPS=count, BLOCK=block,
                D=width,
                DP=triton.next_power_of_2(width), num_warps=4)
            grads.append(dx)
        return grads[0], grads[1], None, None, None, None, None, None
