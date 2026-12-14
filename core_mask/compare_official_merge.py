"""Side-by-side: our merge_masked vs official SCIGEN formula on random tensors."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core_mask.merge import merge_masked


def official_merge(known, unk, mask):
    mask_inv = 1 - mask
    return mask * known + mask_inv * unk


def main():
    torch.manual_seed(0)
    for shape in [(8, 3), (3, 3), (12, 100)]:
        known = torch.randn(*shape)
        unk = torch.randn(*shape)
        mask = (torch.rand(*shape) > 0.4).float()
        a = merge_masked(known, unk, mask)
        b = official_merge(known, unk, mask)
        assert torch.equal(a, b), shape
        print(f"OK shape={shape} max|diff|={(a - b).abs().max().item():.3e}")
    print("Official mask formula and core_mask.merge_masked are identical.")


if __name__ == "__main__":
    main()
