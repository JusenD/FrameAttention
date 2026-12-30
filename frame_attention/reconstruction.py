import torch
import triton
import triton.language as tl

# Query positions handled per launch of the summary pipeline. Bounds the shared-summary buffer,
# which is the largest intermediate in the template branch.
CHUNK = 640


def build_config(region_len, frames):
    """Launch shape for build_shared_values.

    The template slice is held in registers across the key-frame loop, so the query tile shrinks
    as the region grows to keep that slice around 32 KiB. FT is how many key frames reuse one
    load of the template; past eight the reuse has paid for itself and larger values only cost
    parallelism. Warp count and pipeline depth are left to autotuning: the best pair moves with
    the region length, and would otherwise be a constant fitted to one GPU.
    """
    padded = triton.next_power_of_2(max(64, region_len // 64 * 64))
    tile = max(32, min(128, 8192 // padded))
    return dict(BP=tile, LP=padded, RP=max(16, triton.next_power_of_2(region_len % 64)),
                FT=max(1, min(8, frames)))


@triton.autotune(
    configs=[triton.Config({}, num_warps=w, num_stages=st) for w in (4, 8) for st in (2, 3, 4)],
    key=["F", "A", "P", "L", "D", "BP", "FT"],
    warmup=5, rep=10,
)
@triton.jit
def build_shared_values(
    S, EDGE, PRIOR, V, G, sv: tl.constexpr, sp: tl.constexpr, ss: tl.constexpr, H: tl.constexpr,
    F: tl.constexpr, A: tl.constexpr, HW: tl.constexpr, P: tl.constexpr, L: tl.constexpr,
    BP: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, LP: tl.constexpr, RP: tl.constexpr,
    FT: tl.constexpr, SPLIT: tl.constexpr,
):
    """One summary per (key frame, region, query position): c_a(x) * sum_l S[a, x, l] V[g, a, l].

    The template slice and the region prior do not depend on the key frame, so they are loaded
    once and reused over FT frames. Without that, the template is re-read once per key frame and
    the kernel spends as long reading it as it does writing its output.

    Every query tile of one region reads the same values, so the query tile is the fastest-moving
    part of the flattened grid: the tiles that share a block of values run together and all but
    the first of them find it in cache. With the key frame moving fastest instead, consecutive
    programs each want a different block and the kernel goes back to memory for every one.
    """
    tiles: tl.constexpr = tl.cdiv(P, BP)
    blocks: tl.constexpr = tl.cdiv(F, FT)
    pid, bha = tl.program_id(0), tl.program_id(1)
    b = (pid // (tiles * blocks)).to(tl.int64)
    f0 = pid // tiles % blocks * FT
    p = (pid % tiles * BP + tl.arange(0, BP)).to(tl.int64)
    h, a = (bha // A).to(tl.int64), (bha % A).to(tl.int64)
    l, d = tl.arange(0, LP).to(tl.int64), tl.arange(0, DP).to(tl.int64)
    inside = p < P
    channel = d < D
    full: tl.constexpr = L // 64 * 64
    remainder: tl.constexpr = L % 64

    s = tl.load(S + h * ss[0] + a * ss[1] + p[:, None] * ss[2] + l[None, :] * ss[3],
                inside[:, None] & (l[None, :] < full), 0)
    high = s.to(tl.bfloat16)
    low = (s - high.to(tl.float32)).to(tl.bfloat16)
    prior = tl.load(PRIOR + h * sp[0] + a * sp[1] + p * sp[2], inside, 0)
    tail = tl.arange(0, RP)
    edges = tl.load(EDGE + ((h * A + a) * HW + p[:, None]) * remainder + tail[None, :],
                    inside[:, None] & (tail[None, :] < remainder), 0)
    edge_high = edges.to(tl.bfloat16)
    edge_low = (edges - edge_high.to(tl.float32)).to(tl.bfloat16)

    for step in range(FT):
        f = f0 + step
        v = tl.load(V + b * sv[0] + h * sv[1] + (f * HW + a * L + l[:, None]) * sv[2]
                    + d[None, :] * sv[3],
                    (f < F) & (l[:, None] < full) & channel[None, :], 0)
        value = tl.dot(high, v)
        if SPLIT:
            value = tl.dot(low, v, value)
        if remainder:
            # The ragged end of the region is another matmul, not a stack of rank-one updates.
            vt = tl.load(V + b * sv[0] + h * sv[1]
                         + (f * HW + a * L + full + tail[:, None]) * sv[2] + d[None, :] * sv[3],
                         (f < F) & (tail[:, None] < remainder) & channel[None, :], 0)
            value = tl.dot(edge_high, vt, value)
            if SPLIT:
                value = tl.dot(edge_low, vt, value)
        value *= prior[:, None]
        # Shared summaries can exceed 2**31 elements, including one slab at 128K tokens.
        offset = (((b * H + h) * P + p[:, None]) * F * A + f * A + a) * D \
            + d[None, :]
        tl.store(G + offset, value, inside[:, None] & (f < F) & channel[None, :])


@triton.autotune(
    configs=[triton.Config({}, num_warps=w, num_stages=st) for w in (4, 8) for st in (2, 3, 4)],
    key=["F", "A", "HW", "P", "D", "NT", "BN", "BF"],
    warmup=5, rep=10,
)
@triton.jit
def reconstruct_tail(M, G, OUT, F: tl.constexpr, A: tl.constexpr, HW: tl.constexpr,
                     P: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, NT: tl.constexpr,
                     BN: tl.constexpr, BF: tl.constexpr):
    """Weight the shared summaries by the per-frame mass. One flat axis carries both the query
    position and the channel, so the weighting is a single matmul over regions."""
    tile = tl.program_id(0)
    q = tile // NT % tl.cdiv(P, 64)
    bh = (tile // (NT * tl.cdiv(P, 64))).to(tl.int64)
    n = tile % NT * BN + tl.arange(0, BN)
    p, d = q * 64 + n // DP, n % DP
    f = tl.program_id(1) * BF + tl.arange(0, BF)
    acc = tl.zeros((BF, BN), tl.float32)
    for start in range(0, F * A, 64):
        u = start + tl.arange(0, 64)
        mass = tl.load(M + ((bh * F + f[:, None]) * tl.cdiv(HW, 64) + q) * F * A + u[None, :],
                       (f[:, None] < F) & (u[None, :] < F * A), 0)
        value = tl.load(G + ((bh * P + p[None, :]) * F * A + u[:, None]) * D
                        + d[None, :],
                        (u[:, None] < F * A) & (p[None, :] < P) & (d[None, :] < D), 0)
        acc += tl.dot(mass.to(tl.bfloat16), value)
    tl.store(OUT + ((bh * F + f[:, None]) * HW + p[None, :]) * D + d[None, :],
             acc, (f[:, None] < F) & (p[None, :] < P) & (d[None, :] < D))


@triton.jit
def tail_normalizer(
    M, PRIOR, OUT, sp: tl.constexpr, H: tl.constexpr, F: tl.constexpr, A: tl.constexpr, HW: tl.constexpr,
    P: tl.constexpr, BF: tl.constexpr, BA: tl.constexpr,
):
    row = tl.program_id(0)
    q, fq = row % tl.cdiv(P, 64), row // tl.cdiv(P, 64) % F
    bh = (row // (F * tl.cdiv(P, 64))).to(tl.int64)
    f, a = tl.arange(0, BF), tl.arange(0, BA).to(tl.int64)
    p = (q * 64 + tl.arange(0, 64)).to(tl.int64)
    mass = tl.load(M + ((bh * F + fq) * tl.cdiv(HW, 64) + q) * F * A + f[:, None] * A + a[None, :],
                   (f[:, None] < F) & (a[None, :] < A), 0)
    prior = tl.load(PRIOR + (bh % H) * sp[0] + a[:, None] * sp[1] + p[None, :] * sp[2],
                    (a[:, None] < A) & (p[None, :] < P), 0)
    row_mass = tl.sum(tl.sum(mass, axis=0)[:, None] * prior, axis=0)
    tl.store(OUT + (bh * F + fq) * HW + p, row_mass, p < P)


@triton.jit
def backward_frame_weights(
    G, PRIOR, DN, DD, TEMP, sp: tl.constexpr, H: tl.constexpr, F: tl.constexpr, A: tl.constexpr,
    HW: tl.constexpr, P: tl.constexpr, D: tl.constexpr, DP: tl.constexpr,
):
    bh, p = (tl.program_id(0) // P).to(tl.int64), (tl.program_id(0) % P).to(tl.int64)
    f, d = tl.program_id(1) * 32 + tl.arange(0, 32), tl.arange(0, DP)
    channel = d < D
    dout = tl.load(DN + ((bh * F + f[:, None]) * HW + p) * D + d[None, :],
                   (f[:, None] < F) & channel[None, :], 0)
    dden = tl.load(DD + (bh * F + f) * HW + p, f < F, 0)
    oh = dout.to(tl.bfloat16)
    ol = (dout - oh.to(tl.float32)).to(tl.bfloat16)
    for start in range(0, F * A, 64):
        u = start + tl.arange(0, 64)
        value = tl.load(G + ((bh * P + p) * F * A + u[None, :]) * D + d[:, None],
                        (u[None, :] < F * A) & channel[:, None], 0).to(tl.float32)
        gh = value.to(tl.bfloat16)
        gl = (value - gh.to(tl.float32)).to(tl.bfloat16)
        grad = tl.dot(ol, gh, tl.dot(oh, gl, tl.dot(oh, gh)))
        prior = tl.load(PRIOR + (bh % H) * sp[0] + (u % A).to(tl.int64) * sp[1] + p * sp[2], u < F * A, 0)
        grad += dden[:, None] * prior[None, :]
        tl.store(TEMP + ((bh * F + f[:, None]) * P + p) * F * A + u[None, :],
                 grad, (f[:, None] < F) & (u[None, :] < F * A))


@triton.jit
def reduce_frame_gradients(TEMP, DM, F: tl.constexpr, A: tl.constexpr, HW: tl.constexpr, P: tl.constexpr):
    row = tl.program_id(0)
    q, bf = row % tl.cdiv(P, 64), (row // tl.cdiv(P, 64)).to(tl.int64)
    u = tl.program_id(1) * 64 + tl.arange(0, 64)
    grad = tl.zeros((64,), tl.float32)
    for start in range(0, 64, 32):
        p = q * 64 + start + tl.arange(0, 32)
        values = tl.load(TEMP + (bf * P + p[:, None]) * F * A + u[None, :],
                         (p[:, None] < P) & (u[None, :] < F * A), 0)
        grad += tl.sum(values, axis=0)
    tl.store(DM + (bf * tl.cdiv(HW, 64) + q) * F * A + u, grad, u < F * A)


@triton.jit
def backward_shared_values(
     M, O, G, sm: tl.constexpr, so: tl.constexpr, H: tl.constexpr, F: tl.constexpr,
    HW: tl.constexpr, FULL_HW: tl.constexpr, U: tl.constexpr, D: tl.constexpr,
    QB: tl.constexpr, QBS: tl.constexpr, BU: tl.constexpr, BN: tl.constexpr, BF: tl.constexpr,
    NN: tl.constexpr,
):
    pid = tl.program_id(0)
    pn = pid % NN
    qg = pid // NN % QB
    bh = (pid // (NN * QB)).to(tl.int64)
    b, h = (bh // H, bh % H)
    u = tl.program_id(1) * BU + tl.arange(0, BU)
    f = tl.arange(0, BF).to(tl.int64)
    n = pn * BN + tl.arange(0, BN)
    p = qg * QBS + n // D
    d = n % D
    g = tl.zeros((BU, BN), tl.float32)
    for frame_start in range(0, F, BF):
        ff = f + frame_start
        m = tl.load(M + b * sm[0] + h * sm[1] + ff[None, :] * sm[2] + qg * sm[3] + u[:, None]
                    * sm[4], (u[:, None] < U) & (ff[None, :] < F), other=0).to(tl.bfloat16)
        o = tl.load(O + b * so[0] + h * so[1] + (ff[:, None] * FULL_HW + p[None, :]) * so[2] + d[None, :]
                    * so[3], (ff[:, None] < F) & (p[None, :] < HW) & (n[None, :] // D < QBS), other=0).to(tl.bfloat16)
        g += tl.dot(m, o)
    offset = ((bh * U + u[:, None]) * HW + p[None, :]) * D + d[None, :]
    tl.store(G + offset, g, (u[:, None] < U) & (p[None, :] < HW) & (n[None, :] // D < QBS))


@triton.jit
def backward_values(
     Sb, Edge, Prior, dG, dV, F: tl.constexpr, H: tl.constexpr, A: tl.constexpr, HW: tl.constexpr,
    L: tl.constexpr, D: tl.constexpr, ss: tl.constexpr, se: tl.constexpr, sp: tl.constexpr, sg: tl.constexpr,
    sv: tl.constexpr, BP: tl.constexpr, BD: tl.constexpr, LFULL: tl.constexpr, TAIL: tl.constexpr,
    NFULL: tl.constexpr, USE_PRIOR: tl.constexpr,
):
    pbf = tl.program_id(0)
    pha = tl.program_id(1)
    pc = tl.program_id(2)
    b = (pbf // F).to(tl.int64)
    f = (pbf % F).to(tl.int64)
    h = (pha // A).to(tl.int64)
    a = (pha % A).to(tl.int64)
    rp0 = tl.arange(0, BP).to(tl.int64)
    rd = tl.arange(0, BD)
    l0 = pc * 64
    rl = l0 + tl.arange(0, 64).to(tl.int64)
    acc = tl.zeros((64, BD), tl.float32)
    acc_t = tl.zeros((BD, triton.next_power_of_2(max(1, TAIL))), tl.float32)
    remainder = tl.arange(0, triton.next_power_of_2(max(1, TAIL)))
    p0 = 0
    while p0 < HW:
        rp = p0 + rp0
        sb = tl.load(Sb + h * ss[0] + a * ss[1] + rp[:, None] * ss[2] + rl[None, :]
                     * ss[3], mask=rp[:, None] < HW, other=0.0).to(tl.float32)
        dg = tl.load(dG + b * sg[0] + h * sg[1] + f * sg[2] + a * sg[3] + rp[:, None] * sg[4] +
                     rd[None, :] * sg[5], mask=(rp[:, None] < HW) & (rd[None, :] < D), other=0.0).to(tl.float32)
        if USE_PRIOR:
            prior = tl.load(Prior + h * sp[0] + a * sp[1] + rp * sp[2], mask=rp < HW, other=0.0).to(tl.float32)
            dg = dg * prior[:, None]
        dg_b = dg.to(tl.bfloat16)
        sh = sb.to(tl.bfloat16)
        sl = (sb - sh.to(tl.float32)).to(tl.bfloat16)
        dl = (dg - dg_b.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(tl.trans(sl), dg_b, tl.dot(tl.trans(sh), dg_b, acc))
        acc = tl.dot(tl.trans(sl), dl, tl.dot(tl.trans(sh), dl, acc))
        if TAIL and pc == NFULL - 1:
            st = tl.load(Edge + h * se[0] + a * se[1] + rp[:, None] * se[2] + remainder[None, :],
                         (rp[:, None] < HW) & (remainder[None, :] < TAIL), other=0).to(tl.float32)
            for r in range(TAIL):
                column = tl.sum(tl.where(remainder[None, :] == r, st, 0.), axis=1)
                acc_t += tl.sum(column[:, None] * dg, axis=0)[:, None] * (remainder[None, :] == r)
        p0 += BP
    tl.store(
        dV + b * sv[0] + h * sv[1] + f * sv[2] + a * sv[3] + rl[:, None] * sv[4] + rd[None, :] * sv[5],
        tl.load(
            dV + b * sv[0] + h * sv[1] + f * sv[2] + a * sv[3] + rl[:, None] * sv[4] + rd[None, :] * sv[5],
            mask=rd[None, :] < D, other=0.0,
        ) + acc,
        mask=rd[None, :] < D,
    )
    if TAIL and pc == NFULL - 1:
        ptr = dV + b * sv[0] + h * sv[1] + f * sv[2] + a * sv[3] + (LFULL + remainder[None, :]) * sv[4] + rd[:, None] * sv[5]
        valid = (rd[:, None] < D) & (remainder[None, :] < TAIL)
        tl.store(ptr, tl.load(ptr, valid, other=0) + acc_t, valid)


class TailReconstruction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mass, pattern, edge, prior, values, frames, spatial, regions):
        batch, heads, _, width = values.shape
        numerator = torch.empty(values.shape, device=values.device, dtype=torch.float32)
        denominator = torch.empty(values.shape[:-1], device=values.device, dtype=torch.float32)
        for start in range(0, spatial, CHUNK):
            size = min(CHUNK, spatial - start)
            groups = triton.cdiv(size, 64)
            m = mass[..., start // 64:start // 64 + groups, :]
            p, e, prior_part = pattern[:, :, start:], edge[:, :, start:], prior[:, :, start:]
            shared = torch.empty((batch, heads, size, frames * regions, width),
                                 device=values.device, dtype=torch.bfloat16)
            cfg = build_config(spatial // regions, frames)
            build_shared_values[(batch * triton.cdiv(frames, cfg["FT"])
                                 * triton.cdiv(size, cfg["BP"]), heads * regions)](
                p, e, prior_part, values, shared, values.stride(), prior.stride(), p.stride(),
                H=heads, F=frames, A=regions, HW=spatial, P=size, L=spatial // regions,
                D=width, DP=triton.next_power_of_2(width), SPLIT=True, **cfg)
            # The frame tile spans every query frame, so the summaries are read once. The
            # channel tile is what bounds how often the mass is re-read; 256 keeps that well
            # under the summary traffic, and 512 spills the accumulator.
            padded = triton.next_power_of_2(width)
            frame_tile = min(triton.next_power_of_2(frames), 128)
            chan_tile = max(64, min(256, 64 * padded))
            tiles = max(1, 64 * padded // chan_tile)
            reconstruct_tail[(batch * heads * groups * tiles, triton.cdiv(frames, frame_tile))](
                m, shared, numerator[:, :, start:], F=frames, A=regions, HW=spatial,
                P=size, D=width, DP=padded, NT=tiles, BN=chan_tile, BF=frame_tile)
            tail_normalizer[(batch * heads * frames * groups,)](
                m, prior_part, denominator[:, :, start:], prior.stride(), H=heads, F=frames,
                A=regions, HW=spatial, P=size, BF=triton.next_power_of_2(frames),
                BA=triton.next_power_of_2(regions), num_warps=4)
            del shared
        ctx.save_for_backward(mass, pattern, edge, prior, values)
        ctx.geometry = frames, spatial, regions
        return numerator, denominator

    @staticmethod
    def backward(ctx, dnum, dden):
        mass, pattern, edge, prior, values = ctx.saved_tensors
        dnum, dden = dnum.contiguous(), dden.contiguous()
        frames, spatial, regions = ctx.geometry
        batch, heads, _, width = values.shape
        dmass = torch.empty_like(mass)
        dv = torch.zeros(values.shape, device=values.device, dtype=torch.float32)
        for start in range(0, spatial, CHUNK):
            size = min(CHUNK, spatial - start)
            groups = triton.cdiv(size, 64)
            group_slice = slice(start // 64, start // 64 + groups)
            m, dm = mass[..., group_slice, :], dmass[..., group_slice, :]
            p, e, prior_part = pattern[:, :, start:], edge[:, :, start:], prior[:, :, start:]
            shared = torch.empty((batch, heads, size, frames * regions, width),
                                 device=values.device, dtype=torch.bfloat16)
            cfg = build_config(spatial // regions, frames)
            build_shared_values[(batch * triton.cdiv(frames, cfg["FT"])
                                 * triton.cdiv(size, cfg["BP"]), heads * regions)](
                p, e, prior_part, values, shared, values.stride(), prior.stride(), p.stride(),
                H=heads, F=frames, A=regions, HW=spatial, P=size, L=spatial // regions,
                D=width, DP=triton.next_power_of_2(width), SPLIT=True, **cfg)
            temp = torch.empty((batch, heads, frames, size, frames * regions),
                               device=values.device, dtype=torch.float32)
            backward_frame_weights[(batch * heads * size, triton.cdiv(frames, 32))](
                shared, prior_part, dnum[:, :, start:], dden[:, :, start:], temp, prior.stride(),
                H=heads, F=frames, A=regions, HW=spatial, P=size, D=width,
                DP=max(16, triton.next_power_of_2(width)), num_warps=2)
            reduce_frame_gradients[(batch * heads * frames * groups, triton.cdiv(frames * regions, 64))](
                temp, dm, F=frames, A=regions, HW=spatial, P=size, num_warps=2)
            del shared, temp
            dg = torch.empty((batch, heads, frames, regions, size, width),
                             device=values.device, dtype=torch.bfloat16)
            dn = dnum[:, :, start:]
            # One flat axis carries the query position and the channel, so the mass weighting
            # is a single matmul; it takes ceil(64 * width / 256) tiles to cover.
            flat_tiles = triton.cdiv(64 * width, 256)
            backward_shared_values[(batch * heads * groups * flat_tiles,
                                    triton.cdiv(frames * regions, 128))](
                m, dn, dg, m.stride(), dn.stride(),
                H=heads, F=frames, HW=size, FULL_HW=spatial, U=frames * regions,
                D=width, QB=groups, QBS=64, BU=128, BN=256, BF=32, NN=flat_tiles, num_warps=4)
            dv_blocks = dv.view(batch, heads, frames, regions, spatial // regions, width)
            backward_values[(batch * frames, heads * regions, spatial // regions // 64)](
                p, e, prior_part, dg, dv_blocks, frames, heads, regions, size,
                spatial // regions, width,
                p.stride(), e.stride(), prior_part.stride(), dg.stride(), dv_blocks.stride(),
                BP=64, BD=triton.next_power_of_2(width), LFULL=spatial // regions // 64 * 64, TAIL=spatial // regions % 64, NFULL=spatial // regions // 64, USE_PRIOR=True, num_warps=4, num_stages=2)
            del dg
        return dmass, None, None, None, dv.to(values.dtype), None, None, None
