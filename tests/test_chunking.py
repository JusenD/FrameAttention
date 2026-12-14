"""A query position's result must not depend on how the positions are chunked.

python -m tests.test_chunking

The template branch walks the sequence in slabs of reconstruction.CHUNK query positions to bound
its largest intermediate, the shared-summary buffer. A slab changes what is grouped into one
launch and never what a position computes, so every CHUNK has to give the same bits. Two scales:

  small  a ragged geometry that crosses several chunk boundaries. A slice that does not match
         the layout the kernels assume reads the wrong memory, which shows up as garbage here.
  large  the long-sequence geometry with a wide head, where one slab at the default CHUNK holds
         more than 2**31 elements, so every offset into it has to be computed in 64 bits. Before
         it was, this geometry faulted with an illegal memory access.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.bench import build_inputs, forward_once, inference_env
from frame_attention import reconstruction

CASES = [
    # name, inputs, a CHUNK that is a multiple of 64 and splits the sequence differently
    ("small, ragged", dict(length=2925, spatial=975, region_len=65), 64),
    ("long, head dim 256", dict(length=131072, dim=256), 128),
]


def slab_elements(case, chunk):
    frames = case["length"] // case.get("spatial", 1024)
    regions = case.get("spatial", 1024) // case.get("region_len", 64)
    return case.get("heads", 12) * chunk * frames * regions * case.get("dim", 128)


def run(case, chunk):
    reconstruction.CHUNK = chunk
    with inference_env():
        out = forward_once(build_inputs(**case)).float()
    torch.cuda.empty_cache()
    return out


def main():
    default = reconstruction.CHUNK
    failed = False
    print(f"{'case':<22}{'slab @ default':>18}{'slab @ other':>16}{'identical':>11}")
    print("-" * 67)
    for name, case, other in CASES:
        a = run(case, default)
        b = run(case, other)
        same = torch.equal(a, b)
        failed |= not same
        print(f"{name:<22}{slab_elements(case, default) / 2 ** 31:>15.2f} x2^31"
              f"{slab_elements(case, other) / 2 ** 31:>11.2f} x2^31{str(same):>9}")
        if not same:
            print(f"    max abs difference {(a - b).abs().max().item():.3e}")
        del a, b
    reconstruction.CHUNK = default
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
