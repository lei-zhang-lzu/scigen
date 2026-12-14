"""Unit tests for from-scratch SCIGEN mask core (no official decoder required)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core_mask.merge import merge_masked
from core_mask.lattices import build_constraint
from core_mask.schedulers import BetaScheduler, SigmaScheduler
from core_mask.sampler import make_toy_decoder, scigen_sample_diffcsp


def test_merge_masked_selects_constrained():
    c = torch.ones(4, 3)
    u = torch.zeros(4, 3)
    m = torch.tensor([[1, 1, 1], [1, 0, 0], [0, 0, 0], [1, 1, 0]], dtype=torch.float32)
    out = merge_masked(c, u, m)
    expected = torch.tensor(
        [[1, 1, 1], [1, 0, 0], [0, 0, 0], [1, 1, 0]], dtype=torch.float32
    )
    assert torch.allclose(out, expected)


def test_kagome_vertices_and_masks():
    st = build_constraint(
        "kag", bond_len=2.5, num_atoms=8, type_known_z=26, frac_z=0.25
    )
    assert st.num_known == 3
    assert st.mask_x[:3].sum() == 9  # 3 atoms × 3 coords
    assert st.mask_x[3:].sum() == 0
    assert st.mask_t[:3].sum() == 3
    assert torch.allclose(
        st.frac_coords[:3, :2],
        torch.tensor([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]]),
    )
    # c-axis row of lattice mask unconstrained
    assert st.mask_l[2].sum() == 0


def test_diffcsp_sampler_pins_constrained_sites():
    torch.manual_seed(0)
    st = build_constraint(
        "kag", bond_len=2.8, num_atoms=6, type_known_z=26, frac_z=0.1
    )
    # Short schedule for a fast unit test
    T = 20
    beta = BetaScheduler(timesteps=T)
    sigma = SigmaScheduler(timesteps=T, sigma_begin=0.01, sigma_end=0.5)
    decoder = make_toy_decoder(noise_scale=0.2)

    m0 = {
        "lattice": st.lattice,
        "frac_coords": st.frac_coords.clone(),
        "atom_types": st.atom_types,
    }
    masks = {"mask_l": st.mask_l, "mask_x": st.mask_x, "mask_t": st.mask_t}
    out = scigen_sample_diffcsp(m0, masks, decoder, beta, sigma, step_lr=1e-5)

    # Constrained fractional coords must match Mc_0 (mask forces known path at t=0)
    assert torch.allclose(
        out["frac_coords"][: st.num_known],
        st.frac_coords[: st.num_known],
        atol=1e-5,
    )
    assert torch.equal(
        out["atom_types"][: st.num_known], st.atom_types[: st.num_known]
    )
    # a,b lattice rows constrained; c free — check first two rows ≈ Mc_0
    assert torch.allclose(out["lattice"][:2], st.lattice[:2], atol=1e-5)


def test_compare_merge_with_official_formula():
    """Byte-identical to official: m*known + (1-m)*unk."""
    torch.manual_seed(1)
    known = torch.randn(5, 3)
    unk = torch.randn(5, 3)
    mask = (torch.rand(5, 3) > 0.5).float()
    ours = merge_masked(known, unk, mask)
    official = mask * known + (1 - mask) * unk
    assert torch.equal(ours, official)


if __name__ == "__main__":
    test_merge_masked_selects_constrained()
    test_kagome_vertices_and_masks()
    test_compare_merge_with_official_formula()
    test_diffcsp_sampler_pins_constrained_sites()
    print("All core_mask tests passed.")
