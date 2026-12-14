"""How much precision does the exact branch actually need?

python -m tests.test_precision

The exact branch of Frame Attention is softmax attention over a gathered support, so the right
yardstick is a dense attention kernel on the same data: FlashAttention-2 through PyTorch's SDPA,
measured against an FP32 reference. A sparse kernel that lands in the same error band as the
dense kernel everyone compares against is not losing anything meaningful.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from frame_attention.selected import SelectedAttention
from frame_attention.routing import FrameRouting
from tests import reference as ref
from tests.test_forward import make_case, relative_error


def dense_error(q, k, v):
    """FlashAttention-2 (bf16) against the same attention computed in FP32."""
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        fast = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    exact = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
    return relative_error(fast, exact)


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    print(f"{'case':<26}{'dense FA2':>12}{'bf16 P':>12}{'split P':>12}")
    print("-" * 62)
    for name, kw in [("tiny", dict()), ("more heads", dict(heads=4, seed=1)),
                     ("more frames", dict(frames=6, topk=3, seed=2)),
                     ("more regions", dict(regions=4, topk=5, seed=3)),
                     ("region 65 (ragged)", dict(region_len=65, seed=5)),
                     ("wide", dict(frames=4, regions=6, topk=8, seed=10))]:
        c = make_case(**kw)
        q, k, v = c["q"], c["k"], c["v"]
        frames, spatial, regions = c["num_frames"], c["spatial"], c["regions"]
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
            index, _ = FrameRouting.apply(q, k, frames, spatial, regions, c["topk"],
                                          c["sink_mask"], c["sink_budget"])
            fast = SelectedAttention.apply(q, k, v, index, frames, spatial, regions, False)
            split = SelectedAttention.apply(q, k, v, index, frames, spatial, regions, True)
        exact = ref.selected_branch(q, k, v, index.long(), frames, spatial, regions)
        print(f"{name:<26}{dense_error(q, k, v):>12.2e}"
              f"{relative_error(fast, exact):>12.2e}{relative_error(split, exact):>12.2e}")
    print("-" * 62)
    print("'bf16 P' matches what FlashAttention-2, SLA and VMoBA do: the probabilities enter the")
    print("value matmul in bf16. 'split P' emulates FP32 with two bf16 passes, at 1.5x the work.")


if __name__ == "__main__":
    main()
