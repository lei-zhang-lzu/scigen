"""Demo: run from-scratch DiffCSP-style SCIGEN sampling on a Kagome cell."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core_mask.lattices import build_constraint
from core_mask.schedulers import BetaScheduler, SigmaScheduler
from core_mask.sampler import make_toy_decoder, scigen_sample_diffcsp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sc", default="kag", choices=["tri", "hon", "kag", "square", "lieb"])
    p.add_argument("--natoms", type=int, default=8)
    p.add_argument("--bond-len", type=float, default=2.6)
    p.add_argument("--z", type=int, default=26, help="atomic number of AL vertices")
    p.add_argument("--timesteps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    st = build_constraint(
        args.sc,
        bond_len=args.bond_len,
        num_atoms=args.natoms,
        type_known_z=args.z,
        frac_z=0.0,
        device=device,
    )
    print(f"constraint={st.name}  N={args.natoms}  Nc={st.num_known}  device={device}")
    print("Mc_0 frac (known):")
    print(st.frac_coords[: st.num_known].cpu())

    beta = BetaScheduler(timesteps=args.timesteps).to(device)
    sigma = SigmaScheduler(timesteps=args.timesteps).to(device)
    decoder = make_toy_decoder(0.1)

    m0 = {
        "lattice": st.lattice,
        "frac_coords": st.frac_coords,
        "atom_types": st.atom_types,
    }
    masks = {"mask_l": st.mask_l, "mask_x": st.mask_x, "mask_t": st.mask_t}

    out = scigen_sample_diffcsp(m0, masks, decoder, beta, sigma)
    print("M0 frac (known pinned?):")
    print(out["frac_coords"][: st.num_known].cpu())
    print("atom types:", out["atom_types"].cpu().tolist())
    err = (out["frac_coords"][: st.num_known] - st.frac_coords[: st.num_known]).abs().max()
    print(f"max |ΔF| on constrained sites: {err.item():.3e}")


if __name__ == "__main__":
    main()
