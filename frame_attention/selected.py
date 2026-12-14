import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[triton.Config({}, num_warps=w, num_stages=st) for w in (4, 8) for st in (2, 3, 4, 5, 6)],
    key=["H", "HW", "KSEL", "L", "D", "SPLIT_PV"],
    warmup=5, rep=10,
)
@triton.jit
def selected_attention(
    Q, K, V, INDEX, OUT, LSE, scale, groups, sq: tl.constexpr, sk: tl.constexpr, sv: tl.constexpr,
    si: tl.constexpr, so: tl.constexpr, sl: tl.constexpr, H: tl.constexpr, HW: tl.constexpr,
    KSEL: tl.constexpr, L: tl.constexpr, SPLIT_PV: tl.constexpr, STORE_LSE: tl.constexpr,
    D: tl.constexpr, DP: tl.constexpr, KPAD: tl.constexpr,
):
    tile, bh = tl.program_id(0), tl.program_id(1).to(tl.int64)
    b, h = bh // H, bh % H
    frame, group = (tile // groups).to(tl.int64), (tile % groups).to(tl.int64)
    p = group * 64 + tl.arange(0, 64)
    token = frame * HW + p
    d, l = tl.arange(0, DP).to(tl.int64), tl.arange(0, 64)
    channel = d < D
    q = tl.load(Q + b * sq[0] + h * sq[1] + token[:, None] * sq[2] + d[None, :] * sq[3],
                (p[:, None] < HW) & channel[None, :], 0)
    # The whole row of selected regions is read once, before the loop. Reading one entry per
    # iteration instead makes the next key address depend on a load that Triton gives a single
    # staging slot, which pins the asynchronous copies of K and V two iterations deep whatever
    # num_stages asks for; from registers they run as deep as the configuration allows.
    slot = tl.arange(0, KPAD)
    units = tl.load(INDEX + b * si[0] + h * si[1] + frame * si[2] + group * si[3] + slot * si[4],
                    slot < KSEL, 0)
    maximum = tl.full((64,), -float("inf"), tl.float32)
    normalizer = tl.zeros((64,), tl.float32)
    output = tl.zeros((64, DP), tl.float32)
    for j in range(KSEL * (L // 64)):
        # The selected region is a scalar per iteration, so the 64 keys it contributes are
        # contiguous and load as wide vectors. Gathering per token instead costs more than the
        # wider tensor-core tile it would buy.
        unit = tl.sum(tl.where(slot == j // (L // 64), units, 0))
        base = unit.to(tl.int64) * L + j % (L // 64) * 64
        k = tl.load(K + b * sk[0] + h * sk[1] + (base + l)[None, :] * sk[2] + d[:, None] * sk[3],
                    channel[:, None], 0)
        score = tl.dot(q, k) * (scale * 1.4426950408889634)
        new_max = tl.maximum(maximum, tl.max(score, axis=1))
        correction = tl.exp2(maximum - new_max)
        probability = tl.exp2(score - new_max[:, None])
        v = tl.load(V + b * sv[0] + h * sv[1] + (base + l)[:, None] * sv[2] + d[None, :] * sv[3],
                    channel[None, :], 0)
        high = probability.to(tl.bfloat16)
        output *= correction[:, None]
        output = tl.dot(high, v, output)
        if SPLIT_PV:
            output = tl.dot((probability - high.to(tl.float32)).to(tl.bfloat16), v, output)
        normalizer = normalizer * correction + tl.sum(probability, axis=1)
        maximum = new_max
    if L % 64:
        for start in range(0, KSEL * (L % 64), 64):
            slots = start + l
            unit = tl.load(INDEX + b * si[0] + h * si[1] + frame * si[2] + group * si[3] + (slots // (L % 64)) * si[4], slots < KSEL * (L % 64), 0)
            key = unit.to(tl.int64) * L + L // 64 * 64 + slots % (L % 64)
            k = tl.load(K + b * sk[0] + h * sk[1] + key[None, :] * sk[2] + d[:, None] * sk[3],
                        (slots[None, :] < KSEL * (L % 64)) & channel[:, None], 0)
            score = tl.dot(q, k) * (scale * 1.4426950408889634)
            score = tl.where(slots[None, :] < KSEL * (L % 64), score, -float('inf'))
            new_max = tl.maximum(maximum, tl.max(score, axis=1))
            correction = tl.exp2(maximum - new_max)
            probability = tl.exp2(score - new_max[:, None])
            v = tl.load(V + b * sv[0] + h * sv[1] + key[:, None] * sv[2] + d[None, :] * sv[3],
                        (slots[:, None] < KSEL * (L % 64)) & channel[None, :], 0)
            high = probability.to(tl.bfloat16)
            output *= correction[:, None]
            output = tl.dot(high, v, output)
            if SPLIT_PV:
                output = tl.dot((probability - high.to(tl.float32)).to(tl.bfloat16), v, output)
            normalizer = normalizer * correction + tl.sum(probability, axis=1)
            maximum = new_max
    tl.store(OUT + b * so[0] + h * so[1] + token[:, None] * so[2] + d[None, :] * so[3],
             output / normalizer[:, None], (p[:, None] < HW) & channel[None, :])
    if STORE_LSE:
        tl.store(LSE + b * sl[0] + h * sl[1] + token * sl[2],
                 (maximum + tl.log2(normalizer)) * 0.6931471805599453, p < HW)


@triton.jit
def softmax_delta(
    OUT, DOUT, DELTA, so: tl.constexpr, sd: tl.constexpr, sx: tl.constexpr, S: tl.constexpr, H: tl.constexpr,
    D: tl.constexpr, DP: tl.constexpr,
):
    bh = tl.program_id(1).to(tl.int64)
    b, h = bh // H, bh % H
    s = tl.program_id(0).to(tl.int64) * 64 + tl.arange(0, 64)
    d = tl.arange(0, DP).to(tl.int64)
    channel = d < D
    keep = (s[:, None] < S) & channel[None, :]
    out = tl.load(OUT + b * so[0] + h * so[1] + s[:, None] * so[2] + d[None, :] * so[3], keep, 0)
    grad = tl.load(DOUT + b * sd[0] + h * sd[1] + s[:, None] * sd[2] + d[None, :] * sd[3], keep, 0)
    tl.store(DELTA + b * sx[0] + h * sx[1] + s * sx[2], tl.sum(out * grad, axis=1), s < S)


@triton.jit
def invert_routes(
    INDEX, LIST, COUNTS, N: tl.constexpr, U: tl.constexpr, GROUPS: tl.constexpr, KSEL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    bh = tl.program_id(1).to(tl.int64)
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    u = tl.load(INDEX + bh * N + i, i < N, 0)
    slot = tl.atomic_add(COUNTS + bh * U + u, 1, i < N, sem="relaxed")
    tl.store(LIST + (bh * U + u) * GROUPS + slot, i // KSEL, i < N)


@triton.jit
def backward_queries(
    Q, K, V, INDEX, LSE, DELTA, DOUT, DQ, scale, groups, sq: tl.constexpr, sk: tl.constexpr, sv: tl.constexpr,
    si: tl.constexpr, sl: tl.constexpr, sx: tl.constexpr, so: tl.constexpr, sd: tl.constexpr, H: tl.constexpr,
    HW: tl.constexpr, KSEL: tl.constexpr, L: tl.constexpr, D: tl.constexpr,
    DP: tl.constexpr,
):
    tile, bh = tl.program_id(0), tl.program_id(1).to(tl.int64)
    b, h = bh // H, bh % H
    frame, group = (tile // groups).to(tl.int64), (tile % groups).to(tl.int64)
    p, d, l = group * 64 + tl.arange(0, 64), tl.arange(0, DP).to(tl.int64), tl.arange(0, 64)
    channel = d < D
    token = frame * HW + p
    rows = (p[:, None] < HW) & channel[None, :]
    q = tl.load(Q + b * sq[0] + h * sq[1] + token[:, None] * sq[2] + d[None, :] * sq[3], rows, 0)
    dout = tl.load(DOUT + b * so[0] + h * so[1] + token[:, None] * so[2] + d[None, :] * so[3],
                   rows, 0).to(tl.bfloat16)
    lse = tl.load(LSE + b * sl[0] + h * sl[1] + token * sl[2], p < HW, float("inf"))
    delta = tl.load(DELTA + b * sx[0] + h * sx[1] + token * sx[2], p < HW, 0)
    grad = tl.zeros((64, DP), tl.float32)
    for j in range(KSEL * (L // 64)):
        unit = tl.load(INDEX + b * si[0] + h * si[1] + frame * si[2] + group * si[3] + (j // (L // 64)) * si[4])
        base = unit.to(tl.int64) * L + j % (L // 64) * 64
        k = tl.load(K + b * sk[0] + h * sk[1] + (base + l)[None, :] * sk[2] + d[:, None] * sk[3],
                    channel[:, None], 0)
        v = tl.load(V + b * sv[0] + h * sv[1] + (base + l)[:, None] * sv[2] + d[None, :] * sv[3],
                    channel[None, :], 0)
        probability = tl.exp(tl.dot(q, k) * scale - lse[:, None])
        probability = tl.where(p[:, None] < HW, probability, 0.)
        dp = tl.dot(dout, tl.trans(v))
        ds = (probability * (dp - delta[:, None]) * scale).to(tl.bfloat16)
        grad += tl.dot(ds, tl.trans(k))
    tl.store(DQ + b * sd[0] + h * sd[1] + token[:, None] * sd[2] + d[None, :] * sd[3], grad, rows)


@triton.jit
def backward_keys_values(
    Q, K, V, LIST, COUNTS, LSE, DELTA, DOUT, DK, DV, scale, sq: tl.constexpr, sk: tl.constexpr,
    sv: tl.constexpr, si: tl.constexpr, sl: tl.constexpr, sx: tl.constexpr, so: tl.constexpr,
    sdk: tl.constexpr, sdv: tl.constexpr, H: tl.constexpr, F: tl.constexpr, QB: tl.constexpr, A: tl.constexpr,
    HW: tl.constexpr, L: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, QT: tl.constexpr,
):
    tile, bh = tl.program_id(0), tl.program_id(1).to(tl.int64)
    unit = tile // (L // 64)
    b, h = bh // H, bh % H
    count = tl.load(COUNTS + bh * F * A + unit)
    base = unit.to(tl.int64) * L + tile % (L // 64) * 64
    d, l, m = tl.arange(0, DP).to(tl.int64), tl.arange(0, 64), tl.arange(0, QT * 64)
    channel = d < D
    k = tl.load(K + b * sk[0] + h * sk[1] + (base + l)[None, :] * sk[2] + d[:, None] * sk[3],
                channel[:, None], 0)
    v = tl.load(V + b * sv[0] + h * sv[1] + (base + l)[:, None] * sv[2] + d[None, :] * sv[3],
                channel[None, :], 0)
    dk, dv = tl.zeros((64, DP), tl.float32), tl.zeros((64, DP), tl.float32)
    for start in range(0, count, QT):
        entry = start + m // 64
        group = tl.load(LIST + (bh * F * A + unit) * F * QB + entry, entry < count, 0)
        p = group % QB * 64 + m % 64
        token = (group // QB).to(tl.int64) * HW + p
        valid = (entry < count) & (p < HW)
        rows = valid[:, None] & channel[None, :]
        q = tl.load(Q + b * sq[0] + h * sq[1] + token[:, None] * sq[2] + d[None, :] * sq[3], rows, 0)
        dout = tl.load(DOUT + b * so[0] + h * so[1] + token[:, None] * so[2] + d[None, :] * so[3],
                       rows, 0).to(tl.bfloat16)
        lse = tl.load(LSE + b * sl[0] + h * sl[1] + token * sl[2], valid, float("inf"))
        delta = tl.load(DELTA + b * sx[0] + h * sx[1] + token * sx[2], valid, 0)
        probability = tl.where(valid[:, None], tl.exp(tl.dot(q, k) * scale - lse[:, None]), 0.)
        dv += tl.dot(tl.trans(probability.to(tl.bfloat16)), dout)
        dp = tl.dot(dout, tl.trans(v))
        ds = (probability * (dp - delta[:, None]) * scale).to(tl.bfloat16)
        dk += tl.dot(tl.trans(ds), q)
    tl.store(DK + b * sdk[0] + h * sdk[1] + (base + l)[:, None] * sdk[2] + d[None, :] * sdk[3], dk,
             channel[None, :])
    tl.store(DV + b * sdv[0] + h * sdv[1] + (base + l)[:, None] * sdv[2] + d[None, :] * sdv[3], dv,
             channel[None, :])


@triton.jit
def backward_remainder(
    Q, K, V, DO, IDX, LSE, DELTA, DQ, DK, DV, scale,
    sq: tl.constexpr, sk: tl.constexpr, sv: tl.constexpr, so: tl.constexpr,
    si: tl.constexpr, sl: tl.constexpr, sx: tl.constexpr,
    sdq: tl.constexpr, sdk: tl.constexpr, sdv: tl.constexpr,
    H: tl.constexpr, F: tl.constexpr, HW: tl.constexpr,
    QB: tl.constexpr, N: tl.constexpr, L: tl.constexpr, D: tl.constexpr, DP: tl.constexpr,
):
    tile, bh = tl.program_id(0), tl.program_id(1).to(tl.int64)
    b, h = bh // H, bh % H
    frame, group = (tile // QB).to(tl.int64), (tile % QB).to(tl.int64)
    m, d = tl.arange(0, 64), tl.arange(0, DP).to(tl.int64)
    channel = d < D
    p = group * 64 + m
    token = frame * HW + p
    rows = (p[:, None] < HW) & channel[None, :]
    q = tl.load(Q + b * sq[0] + h * sq[1] + token[:, None] * sq[2] + d[None, :] * sq[3], rows, 0)
    g = tl.load(DO + b * so[0] + h * so[1] + token[:, None] * so[2] + d[None, :] * so[3], rows, 0).to(tl.float32)
    lse = tl.load(LSE + b * sl[0] + h * sl[1] + token * sl[2], p < HW, float('inf'))
    delta = tl.load(DELTA + b * sx[0] + h * sx[1] + token * sx[2], p < HW, 0)
    gh = g.to(tl.bfloat16)
    gl = (g - gh.to(tl.float32)).to(tl.bfloat16)
    qp = DQ + b * sdq[0] + h * sdq[1] + token[:, None] * sdq[2] + d[None, :] * sdq[3]
    dq = tl.load(qp, rows, 0)
    for start in range(0, N * (L % 64), 64):
        j = start + tl.arange(0, 64)
        unit = tl.load(IDX + b * si[0] + h * si[1] + frame * si[2] + group * si[3] + (j // (L % 64)) * si[4], j < N * (L % 64), 0)
        key = unit.to(tl.int64) * L + L // 64 * 64 + j % (L % 64)
        keys = (j[:, None] < N * (L % 64)) & channel[None, :]
        k = tl.load(K + b * sk[0] + h * sk[1] + key[:, None] * sk[2] + d[None, :] * sk[3], keys, 0)
        v = tl.load(V + b * sv[0] + h * sv[1] + key[:, None] * sv[2] + d[None, :] * sv[3], keys, 0)
        prob = tl.exp(tl.dot(q, tl.trans(k)) * scale - lse[:, None])
        prob = tl.where((p[:, None] < HW) & (j[None, :] < N * (L % 64)), prob, 0.)
        dp = tl.dot(gh, tl.trans(v)) + tl.dot(gl, tl.trans(v))
        ds = prob * (dp - delta[:, None]) * scale
        sh = ds.to(tl.bfloat16)
        low = (ds - sh.to(tl.float32)).to(tl.bfloat16)
        dq += tl.dot(sh, k) + tl.dot(low, k)
        dk = tl.dot(tl.trans(sh), q) + tl.dot(tl.trans(low), q)
        tl.atomic_add(DK + b * sdk[0] + h * sdk[1] + key[:, None] * sdk[2] + d[None, :] * sdk[3], dk, keys, sem='relaxed')
        ph = prob.to(tl.bfloat16)
        pl = (prob - ph.to(tl.float32)).to(tl.bfloat16)
        dv = tl.dot(tl.trans(ph), gh) + tl.dot(tl.trans(ph), gl)
        dv += tl.dot(tl.trans(pl), gh) + tl.dot(tl.trans(pl), gl)
        tl.atomic_add(DV + b * sdv[0] + h * sdv[1] + key[:, None] * sdv[2] + d[None, :] * sdv[3], dv, keys, sem='relaxed')
    tl.store(qp, dq, rows)



class SelectedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, index, frames, spatial, regions, split_pv=None):
        batch, heads, length, width = q.shape
        groups = triton.cdiv(spatial, 64)
        topk = index.shape[-1]
        training = any(ctx.needs_input_grad[:3])
        if split_pv is None:
            split_pv = training
        # Kept in FP32: rounding here and again in the projection that consumes it would put
        # the output further from exact attention than a dense bf16 kernel is, for about 1% of
        # the runtime.
        out = torch.empty(q.shape, device=q.device, dtype=torch.float32)
        lse = (torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32) if training
               else torch.empty((0,), device=q.device, dtype=torch.float32))
        selected_attention[(frames * groups, batch * heads)](
            q, k, v, index, out, lse, width ** -0.5, groups,
            q.stride(), k.stride(), v.stride(), index.stride(), out.stride(),
            lse.stride() if training else (0, 0, 0),
            H=heads, HW=spatial, KSEL=topk, L=spatial // regions,
            SPLIT_PV=split_pv, STORE_LSE=training, D=width,
            DP=max(16, triton.next_power_of_2(width)), KPAD=triton.next_power_of_2(topk))
        if training:
            ctx.save_for_backward(q, k, v, index, out, lse)
            ctx.geometry = frames, spatial, regions
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, index, out, lse = ctx.saved_tensors
        frames, spatial, regions = ctx.geometry
        batch, heads, length, width = q.shape
        groups, topk = index.shape[3:]
        scale = width ** -0.5
        channels = dict(D=width, DP=max(16, triton.next_power_of_2(width)))
        delta = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
        softmax_delta[(triton.cdiv(length, 64), batch * heads)](
            out, dout, delta, out.stride(), dout.stride(), delta.stride(), S=length, H=heads,
            num_warps=4, **channels)
        dq = torch.empty(q.shape, device=q.device, dtype=torch.float32)
        backward_queries[(frames * groups, batch * heads)](
            q, k, v, index, lse, delta, dout, dq, scale, groups,
            q.stride(), k.stride(), v.stride(), index.stride(),
            lse.stride(), delta.stride(), dout.stride(), dq.stride(),
            H=heads, HW=spatial, KSEL=topk, L=spatial // regions, num_warps=4,
            num_stages=2, **channels)
        dk = torch.zeros_like(dq)
        dv = torch.zeros_like(dq)
        adjacency = torch.empty((batch * heads, frames * regions, frames * groups), device=q.device, dtype=torch.int32)
        counts = torch.zeros((batch * heads, frames * regions), device=q.device, dtype=torch.int32)
        invert_routes[(triton.cdiv(frames * groups * topk, 256), batch * heads)](
            index.contiguous(), adjacency, counts, N=frames * groups * topk, U=frames * regions,
            GROUPS=frames * groups, KSEL=topk, BLOCK=256)
        backward_keys_values[(frames * regions * (spatial // regions // 64), batch * heads)](
            q, k, v, adjacency, counts, lse, delta, dout, dk, dv, scale,
            q.stride(), k.stride(), v.stride(), index.stride(), lse.stride(), delta.stride(),
            dout.stride(), dk.stride(), dv.stride(), H=heads, F=frames, QB=groups,
            A=regions, HW=spatial, L=spatial // regions, num_warps=8, num_stages=1,
            # Query blocks staged per pass. Each one costs a query tile and a gradient tile, so
            # the staging grows with the head dimension: at 256 two blocks ask for 262144 B of
            # shared memory against sm_90's 232448 B and the launch is refused, while one fits.
            # Measured rather than derived -- the compiler's allocation is not a plain function
            # of the tile sizes, and a model of it would be a worse guide than the number.
            QT=1 if width > 128 else 2, **channels)
        if spatial // regions % 64:
            backward_remainder[(frames * groups, batch * heads)](
                q, k, v, dout, index, lse, delta, dq, dk, dv, scale,
                q.stride(), k.stride(), v.stride(), dout.stride(), index.stride(),
                lse.stride(), delta.stride(), dq.stride(), dk.stride(), dv.stride(),
                H=heads, F=frames, HW=spatial, QB=groups, N=topk,
                L=spatial // regions, num_warps=4, num_stages=1, **channels)
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None, None, None, None
