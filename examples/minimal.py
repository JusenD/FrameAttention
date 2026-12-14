import torch


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Frame Attention requires a CUDA GPU with BF16 support.")

    from frame_attention import frame_attention, prepare_pattern

    heads, frames, regions, region_len, dim = 2, 3, 2, 64, 128
    spatial = regions * region_len
    shape = (1, heads, frames * spatial, dim)
    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(0)
    q, k, v = (
        torch.randn(shape, device=device, dtype=torch.bfloat16, generator=generator)
        for _ in range(3)
    )
    pattern = torch.full((heads, regions, spatial, region_len), 1.0 / region_len,
                         device=device, dtype=torch.float32)
    prior = torch.full((heads, regions, spatial), 1.0 / regions,
                       device=device, dtype=torch.float32)
    projection = (
        torch.eye(dim, device=device, dtype=torch.float32),
        torch.zeros(dim, device=device, dtype=torch.float32),
    )
    sink_mask = torch.zeros(heads, device=device, dtype=torch.bool)

    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = frame_attention(
            q, k, v, prepare_pattern(pattern, prior), prior, projection,
            num_frames=frames, topk=2, sink_mask=sink_mask,
        )

    if out.shape != q.shape or not torch.isfinite(out).all().item():
        raise RuntimeError("Frame Attention returned an invalid output.")
    print(f"Output: shape={tuple(out.shape)}, dtype={out.dtype}")


if __name__ == "__main__":
    main()
