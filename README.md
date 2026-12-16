<h1 align="center">Frame Attention</h1>
<p align="center"><strong>Frame-Aware Sparse Attention for Efficient Video Diffusion</strong></p>
<p align="center">
  <a href="https://jusend.github.io/frame-attention/"><img src="assets/project-website.svg" alt="Project Website"></a><br>
  <a href="https://arxiv.org/abs/2612.16349"><img src="https://img.shields.io/badge/Arxiv-2612.16349-b31b1b.svg?logo=arXiv" height="18" alt="arXiv:2612.16349"></a>
  <a href="https://huggingface.co/papers/2612.16349"><img src="https://img.shields.io/badge/Hugging%20Face-Papers-FFD21E.svg?logo=huggingface" height="18" alt="Hugging Face Papers"></a>
  <a href="https://github.com/JusenD/FrameAttention/stargazers"><img src="https://img.shields.io/github/stars/JusenD/FrameAttention" height="18" alt="GitHub stars"></a>
</p>
<p align="center">
  <a href="#video-comparisons">🎬 Videos</a> ·
  <a href="#method-overview">💡 Method</a> ·
  <a href="#quick-start">🚀 Quick start</a> ·
  <a href="#repository">🛠️ Code</a> ·
  <a href="#performance">⚡ Benchmarks</a> ·
  <a href="#citation">📜 Citation</a>
</p>

Frame Attention computes exact attention on selected video blocks and uses shared spatial templates to reconstruct the rest. This repository provides the PyTorch/Triton forward and backward kernels.

> 🌐 On our project website, you can **step through the method** and **compare videos side by side**.

<a name="video-comparisons"></a>

## 🎬 Video comparisons

Dense attention on the **left**, Frame Attention on the **right**. Each pair uses the same prompt and seed.

**MiniMax-H3 · Aquarium**

![Tropical fish swimming past coral, with Dense on the left and Frame Attention on the right](assets/h3-aquarium.webp)

**Wan2.1-1.3B · Brass key**

![Dense and Frame Attention generating a brass key on a woven pouch](assets/wan-keys.webp)

<details>
<summary>Four-way comparison with SLA and VMoBA</summary>

![Dense, Frame Attention, SLA and VMoBA on four scenes, with detail crops](assets/qualitative.jpg)

</details>

<a name="method-overview"></a>

## 💡 Method Overview

Each head has its own spatial template. It is calibrated offline and reused across frames.

![Frame Attention routing and template reconstruction](assets/overview.png)

<a name="quick-start"></a>

## 🚀 Quick start

On Linux with Python 3.10+ and a BF16-capable CUDA GPU, run these commands from the repository root:

```bash
pip install -e .
python examples/minimal.py
```

The [minimal example](examples/minimal.py) runs a forward pass with synthetic inputs and a uniform template. It needs no model weights.

### Use the operator in a model

Pack Q, K and V as BF16 CUDA tensors of shape `[batch, heads, tokens, head_dim]`, with tokens ordered by frame, then spatial block, then position within the block. The output has the same shape and ordering.

Each frame contains the same number of equal-length key blocks. Key blocks can contain 64–256 tokens, including lengths such as 65 or 96. Queries are routed in groups of 64 within each frame, with a shorter final group when needed. The operator accepts up to 128 frames and head dimensions from 1 to 256.

Load the layer’s calibrated `spatial_pattern`, region `prior` and tail projection `(weight, bias)`, with shapes `[head_dim, head_dim]` and `[head_dim]` for the weight and bias. Prepare the template once and reuse it for calls with the same calibration.

```python
import torch
from frame_attention import frame_attention, prepare_pattern

pattern = prepare_pattern(spatial_pattern, prior)
sink_mask = torch.zeros(q.size(1), dtype=torch.bool, device=q.device)

with torch.autocast("cuda", dtype=torch.bfloat16):
    out = frame_attention(
        q, k, v, pattern, prior, (weight, bias),
        num_frames=num_frames, topk=topk, sink_mask=sink_mask,
    )
```

- **Calibration.** For `H` heads, `R` blocks per frame and `L` tokens per block, the template has shape `[H, R, R*L, L]` and sums to one along its last axis. The prior has shape `[H, R, R*L]` and sums to one over blocks. Both are frozen FP32 tensors on the same GPU as Q.
- **Routing.** `topk` counts exact key blocks per 64-token query block. For example, 50 out of 504 blocks gives a 9.9% exact budget. To reserve slots for the first frame, flag the relevant heads in `sink_mask` and pass `sink_budget`.
- **Training and inference.** Autograd supports Q, K, V and the projection. For LoRA, pass `(weight, bias, down, up, scale)` during training. For inference, wrap the call in `torch.no_grad()` and optionally fold the LoRA weights once with `merge_projection`.
- **Precision.** The kernels use BF16 matrix products with FP32 accumulation. Routing probabilities and the tail normalizer are stored in FP32, while shared value summaries and the output are BF16. Projection tensors may be BF16 or FP32. LoRA factors are folded using a PyTorch FP32 matrix multiply, which respects the caller's TF32 setting.

<a name="repository"></a>

## 🛠️ Repository guide

| Path | What to look for |
| --- | --- |
| [attention.py](frame_attention/attention.py) | Public API, template preparation and tail projection |
| [routing.py](frame_attention/routing.py) · [selected.py](frame_attention/selected.py) | Block selection and exact attention on the selected blocks |
| [reconstruction.py](frame_attention/reconstruction.py) | Template-weighted value summaries for the remaining blocks |
| [tests/](tests/) | FP32 [PyTorch reference](tests/reference.py) and numerical comparisons |
| [bench.py](benchmarks/bench.py) | Forward latency and per-stage profiling |

Run both numerical checks on a CUDA GPU:

```bash
python -m tests.test_forward
python -m tests.test_backward
```

Both commands compare against an independent FP32 PyTorch reference and exit with a nonzero status on failure. The relative L2 error limit is 2% for the output and for each gradient (Q, K, V, projection weight and bias, and both LoRA matrices). The tests also check that routing selects the same regions.

<a name="performance"></a>

## ⚡ Performance

| Benchmark | Dense | Frame Attention | Speedup |
| --- | ---: | ---: | ---: |
| Attention forward · H100 · 32,768 tokens · 9.375% exact budget | 18.34 ms | 3.49 ms | **5.3×** |
| Wan2.1-1.3B · 81 frames · 480p · prompt to MP4 | 98.8 s | 56.7 s | **1.74×** |

To compare forward latency with PyTorch’s dense Flash Attention backend on your GPU:

```bash
python -m benchmarks.bench --shape 32768 --dense
```

Use `--shape 8192 16384 32768` for a length sweep or `--stages` for a kernel breakdown.

<a name="citation"></a>

## 📜 Citation

If you find Frame Attention helpful for your research, please consider citing [our paper](https://arxiv.org/abs/2612.16349).

```bibtex
@article{du2026frame,
  title={Frame Attention: Frame-Aware Sparse Attention for Efficient Video Diffusion},
  author={Du, Jusen and Zhao, Yuyang and Cheng, Yu and Han, Song and Cai, Han},
  journal={arXiv preprint arXiv:2612.16349},
  year={2026}
}
```
