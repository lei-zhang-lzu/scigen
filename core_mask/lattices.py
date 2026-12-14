"""Archimedean / Lieb lattice constraints used to build Mc_0 and masks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Type

import math
import torch


def lattice_params_to_matrix(
    lengths: torch.Tensor, angles_deg: torch.Tensor
) -> torch.Tensor:
    """Convert (a,b,c) and (alpha,beta,gamma) degrees to a 3x3 lattice matrix."""
    if lengths.dim() != 1:
        raise NotImplementedError("batched lattice conversion not needed for core demos")
    a, b, c = (float(x) for x in lengths.tolist())
    alpha, beta, gamma = (math.radians(float(x)) for x in angles_deg.tolist())
    cos_a, cos_b, cos_g = math.cos(alpha), math.cos(beta), math.cos(gamma)
    sin_g = math.sin(gamma)
    val = (cos_a * cos_g - cos_b) / (sin_g * math.sin(alpha) + 1e-12)
    val = max(min(val, 1.0), -1.0)
    gamma_star = math.acos(val)
    vector_a = torch.tensor([a, 0.0, 0.0], dtype=lengths.dtype)
    vector_b = torch.tensor(
        [b * math.cos(gamma), b * math.sin(gamma), 0.0], dtype=lengths.dtype
    )
    vector_c = torch.tensor(
        [
            c * math.cos(beta),
            -c * math.sin(beta) * math.cos(gamma_star),
            c * math.sin(beta) * math.sin(gamma_star),
        ],
        dtype=lengths.dtype,
    )
    return torch.stack([vector_a, vector_b, vector_c], dim=0)


@dataclass
class ConstraintState:
    """Initialized constrained crystal Mc_0 plus masks (paper Methods)."""

    lattice: torch.Tensor  # (3, 3)
    frac_coords: torch.Tensor  # (N, 3)
    atom_types: torch.Tensor  # (N,) long, Z numbers
    mask_l: torch.Tensor  # (3, 3)
    mask_x: torch.Tensor  # (N, 3)
    mask_t: torch.Tensor  # (N,)
    num_known: int
    name: str


class LatticeConstraint:
    """Base: set a_scale/b_scale, gamma, and frac_known vertices."""

    a_scale: float = 1.0
    b_scale: float = 1.0
    gamma: float = 90.0
    frac_known_xy: torch.Tensor  # (Nc, 2)

    def build(
        self,
        bond_len: float,
        num_atoms: int,
        type_known_z: int,
        frac_z: float = 0.0,
        c_scale: float | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> ConstraintState:
        device = torch.device(device)
        nc = int(self.frac_known_xy.shape[0])
        if num_atoms < nc:
            raise ValueError(f"num_atoms={num_atoms} < num_known={nc}")

        c_s = float(c_scale) if c_scale is not None else (self.a_scale + self.b_scale) / 2
        lengths = torch.tensor(
            [self.a_scale * bond_len, self.b_scale * bond_len, c_s * bond_len],
            dtype=dtype,
            device=device,
        )
        angles = torch.tensor([90.0, 90.0, self.gamma], dtype=dtype, device=device)
        lattice = lattice_params_to_matrix(lengths.cpu(), angles.cpu()).to(
            device=device, dtype=dtype
        )

        # Default AL mask: constrain a,b plane vectors fully; leave c free
        # (matches official mask_l_default intent for l1,l2).
        mask_l = torch.tensor(
            [[1, 1, 1], [1, 1, 1], [0, 0, 0]], dtype=dtype, device=device
        )

        frac = torch.zeros(num_atoms, 3, dtype=dtype, device=device)
        known = torch.zeros(nc, 3, dtype=dtype, device=device)
        known[:, :2] = self.frac_known_xy.to(device=device, dtype=dtype)
        known[:, 2] = frac_z
        frac[:nc] = known % 1.0

        mask_x = torch.zeros(num_atoms, 3, dtype=dtype, device=device)
        mask_x[:nc] = 1.0

        atom_types = torch.ones(num_atoms, dtype=torch.long, device=device)
        atom_types[:nc] = int(type_known_z)
        # unconstrained sites: placeholder Z=1 (H); real SCIGEN samples randomly
        mask_t = torch.zeros(num_atoms, dtype=dtype, device=device)
        mask_t[:nc] = 1.0

        return ConstraintState(
            lattice=lattice,
            frac_coords=frac,
            atom_types=atom_types,
            mask_l=mask_l,
            mask_x=mask_x,
            mask_t=mask_t,
            num_known=nc,
            name=self.__class__.__name__,
        )


class TriangularConstraint(LatticeConstraint):
    a_scale, b_scale, gamma = 1.0, 1.0, 120.0
    frac_known_xy = torch.tensor([[0.0, 0.0]])


class HoneycombConstraint(LatticeConstraint):
    a_scale, b_scale, gamma = math.sqrt(3), math.sqrt(3), 120.0
    frac_known_xy = torch.tensor([[1 / 3, 2 / 3], [2 / 3, 1 / 3]])


class KagomeConstraint(LatticeConstraint):
    a_scale, b_scale, gamma = 2.0, 2.0, 120.0
    frac_known_xy = torch.tensor([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]])


class SquareConstraint(LatticeConstraint):
    a_scale, b_scale, gamma = 1.0, 1.0, 90.0
    frac_known_xy = torch.tensor([[0.0, 0.0]])


class LiebConstraint(LatticeConstraint):
    """Lieb: square corners + edge midpoints (3 sites / cell)."""

    a_scale, b_scale, gamma = 1.0, 1.0, 90.0
    frac_known_xy = torch.tensor([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]])


_REGISTRY: Dict[str, Type[LatticeConstraint]] = {
    "tri": TriangularConstraint,
    "hon": HoneycombConstraint,
    "kag": KagomeConstraint,
    "square": SquareConstraint,
    "lieb": LiebConstraint,
}


def build_constraint(name: str, **kwargs) -> ConstraintState:
    key = name.lower()
    if key not in _REGISTRY:
        raise KeyError(f"unknown constraint {name!r}; choose from {list(_REGISTRY)}")
    return _REGISTRY[key]().build(**kwargs)
