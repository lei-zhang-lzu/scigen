"""SCIGEN sampling loops: Algorithm 1 (generic) and Algorithm 2 (DiffCSP-style)."""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .merge import merge_masked
from .schedulers import BetaScheduler, SigmaScheduler

DecoderFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]
# decoder(time_t, atom_types_logits, frac_coords, lattice) -> (pred_l, pred_x, pred_t)


def _forward_diffuse_gaussian(
    x0: torch.Tensor, t: int, beta: BetaScheduler, noise: torch.Tensor
) -> torch.Tensor:
    """q(x_t | x_0) = sqrt(abar_t) x0 + sqrt(1-abar_t) eps  (L / A)."""
    c0 = torch.sqrt(beta.alphas_cumprod[t])
    c1 = torch.sqrt(1.0 - beta.alphas_cumprod[t])
    return c0 * x0 + c1 * noise


def _forward_diffuse_wrapped(
    x0: torch.Tensor, t: int, sigma: SigmaScheduler, noise: torch.Tensor
) -> torch.Tensor:
    """Wrapped-normal forward for fractional coords: (x0 + sigma_t * eps) mod 1."""
    return (x0 + sigma.sigmas[t] * noise) % 1.0


@torch.no_grad()
def scigen_sample(
    m0_c: Dict[str, torch.Tensor],
    masks: Dict[str, torch.Tensor],
    decoder: DecoderFn,
    beta: BetaScheduler,
    sigma: SigmaScheduler,
    max_atomic_num: int = 100,
    step_lr: float = 1e-5,
) -> Dict[str, torch.Tensor]:
    """Paper Algorithm 1 — generic structural-constraint integration.

    This version uses a single decoder call per step (no DiffCSP
    predictor–corrector split). Prefer ``scigen_sample_diffcsp`` to match
    the official SCIGEN / DiffCSP implementation.

    Args:
        m0_c: constrained clean structure with keys
            ``lattice`` (3,3), ``frac_coords`` (N,3), ``atom_types`` (N,) Z.
        masks: ``mask_l`` (3,3), ``mask_x`` (N,3), ``mask_t`` (N,).
        decoder: score / noise predictor.
        beta / sigma: schedules with ``.timesteps`` steps.
    """
    device = m0_c["lattice"].device
    T = beta.timesteps
    L0 = m0_c["lattice"]
    F0 = m0_c["frac_coords"]
    A0 = F.one_hot(m0_c["atom_types"].long() - 1, num_classes=max_atomic_num).float()

    mL, mX, mA = masks["mask_l"], masks["mask_x"], masks["mask_t"].unsqueeze(-1)

    # Sample MT from prior, then merge
    Lu = torch.randn_like(L0)
    Fu = torch.rand_like(F0)
    Au = torch.randn_like(A0)
    Lc = torch.randn_like(L0)
    Fc = torch.rand_like(F0)
    Ac = torch.randn_like(A0)

    L = merge_masked(Lc, Lu, mL)
    Fr = merge_masked(Fc, Fu, mX)
    A = merge_masked(Ac, Au, mA)

    for t in range(T, 0, -1):
        # Constrained path: sample from q(·_{t-1} | M0^c)
        Lc = _forward_diffuse_gaussian(L0, t - 1, beta, torch.randn_like(L0))
        Fc = _forward_diffuse_wrapped(F0, t - 1, sigma, torch.randn_like(F0))
        Ac = _forward_diffuse_gaussian(A0, t - 1, beta, torch.randn_like(A0))

        # Unconstrained path: one denoising step from current M_t
        time = torch.tensor([t], device=device, dtype=torch.float32)
        pred_l, pred_x, pred_t = decoder(time, A, Fr, L)

        alphas = beta.alphas[t]
        abar = beta.alphas_cumprod[t]
        c0 = 1.0 / torch.sqrt(alphas)
        c1 = (1 - alphas) / torch.sqrt(1 - abar)
        sig = beta.sigmas[t]
        sx = sigma.sigmas[t]
        sx_prev = sigma.sigmas[t - 1]
        snorm = sigma.sigmas_norm[t]

        rand_l = torch.randn_like(L) if t > 1 else torch.zeros_like(L)
        rand_a = torch.randn_like(A) if t > 1 else torch.zeros_like(A)
        rand_x = torch.randn_like(Fr) if t > 1 else torch.zeros_like(Fr)

        pred_x = pred_x * torch.sqrt(snorm)
        step_size = sx**2 - sx_prev**2
        std_x = torch.sqrt((sx_prev**2 * (sx**2 - sx_prev**2)) / (sx**2 + 1e-12))

        Lu = c0 * (L - c1 * pred_l) + sig * rand_l
        Au = c0 * (A - c1 * pred_t) + sig * rand_a
        Fu = Fr - step_size * pred_x + std_x * rand_x

        L = merge_masked(Lc, Lu, mL)
        Fr = merge_masked(Fc, Fu % 1.0, mX)
        A = merge_masked(Ac, Au, mA)

    return {
        "lattice": L,
        "frac_coords": Fr % 1.0,
        "atom_types": A.argmax(dim=-1) + 1,
    }


@torch.no_grad()
def scigen_sample_diffcsp(
    m0_c: Dict[str, torch.Tensor],
    masks: Dict[str, torch.Tensor],
    decoder: DecoderFn,
    beta: BetaScheduler,
    sigma: SigmaScheduler,
    max_atomic_num: int = 100,
    step_lr: float = 1e-5,
) -> Dict[str, torch.Tensor]:
    """Paper Algorithm 2 — DiffCSP predictor–corrector + SCIGEN masks.

    Matches the structure of ``sample_scigen`` in
    ``scigen/pl_modules/diffusion_w_type.py``:

    1. Corrector Langevin step on F (L,A held for unk in corrector)
    2. Mask-merge half-step with q(Mc | M0^c) at noise level t
    3. Predictor step on L, F, A
    4. Mask-merge full step with q(Mc | M0^c) at noise level t-1
    """
    device = m0_c["lattice"].device
    T = beta.timesteps
    L0 = m0_c["lattice"]
    F0 = m0_c["frac_coords"]
    A0 = F.one_hot(m0_c["atom_types"].long() - 1, num_classes=max_atomic_num).float()

    mL = masks["mask_l"]
    mX = masks["mask_x"]
    mA = masks["mask_t"].unsqueeze(-1)

    # Independent priors for constrained / unconstrained (as in official code)
    Lu_T, Fu_T = torch.randn_like(L0), torch.rand_like(F0)
    Au_T = torch.randn_like(A0)
    Lc_T, Fc_T = torch.randn_like(L0), torch.rand_like(F0)
    Ac_T = torch.randn_like(A0)

    L = merge_masked(Lc_T, Lu_T, mL)
    Fr = merge_masked(Fc_T, Fu_T, mX)
    A = merge_masked(Ac_T, Au_T, mA)

    for t in range(T, 0, -1):
        time = torch.tensor([float(t)], device=device)
        alphas = beta.alphas[t]
        abar = beta.alphas_cumprod[t]
        c0 = 1.0 / torch.sqrt(alphas)
        c1 = (1 - alphas) / torch.sqrt(1 - abar)
        sig = beta.sigmas[t]
        sx = sigma.sigmas[t]
        snorm = sigma.sigmas_norm[t]
        abar_m1 = beta.alphas_cumprod[t - 1]
        C0_m0, C1_m0 = torch.sqrt(abar), torch.sqrt(1.0 - abar)
        C0_m1, C1_m1 = torch.sqrt(abar_m1), torch.sqrt(1.0 - abar_m1)
        sx_m1 = sigma.sigmas[t - 1]

        # ----- Corrector (Langevin on F) -----
        rand_x = torch.randn_like(Fr) if t > 1 else torch.zeros_like(Fr)
        step_size_c = step_lr * (sx / sigma.sigma_begin) ** 2
        std_x_c = torch.sqrt(2 * step_size_c)

        pred_l, pred_x, pred_t = decoder(time, A, Fr, L)
        pred_x = pred_x * torch.sqrt(snorm)

        Fu_half = Fr - step_size_c * pred_x + std_x_c * rand_x
        Lu_half = L
        Au_half = A

        Fc_half = (F0 + sx * torch.randn_like(F0)) % 1.0 if t > 1 else F0
        Lc_half = C0_m0 * L0 + C1_m0 * (
            torch.randn_like(L0) if t > 1 else torch.zeros_like(L0)
        )
        Ac_half = C0_m0 * A0 + C1_m0 * (
            torch.randn_like(A0) if t > 1 else torch.zeros_like(A0)
        )

        Fr = merge_masked(Fc_half, Fu_half % 1.0, mX)
        L = merge_masked(Lc_half, Lu_half, mL)
        A = merge_masked(Ac_half, Au_half, mA)

        # ----- Predictor -----
        rand_l = torch.randn_like(L) if t > 1 else torch.zeros_like(L)
        rand_a = torch.randn_like(A) if t > 1 else torch.zeros_like(A)
        rand_x = torch.randn_like(Fr) if t > 1 else torch.zeros_like(Fr)

        adj_sx = sigma.sigmas[t - 1]
        step_size_p = sx**2 - adj_sx**2
        std_x_p = torch.sqrt((adj_sx**2 * (sx**2 - adj_sx**2)) / (sx**2 + 1e-12))

        pred_l, pred_x, pred_t = decoder(time, A, Fr, L)
        pred_x = pred_x * torch.sqrt(snorm)

        Fu = Fr - step_size_p * pred_x + std_x_p * rand_x
        Lu = c0 * (L - c1 * pred_l) + sig * rand_l
        Au = c0 * (A - c1 * pred_t) + sig * rand_a

        Fc = (F0 + sx_m1 * torch.randn_like(F0)) % 1.0 if t > 1 else F0
        Lc = C0_m1 * L0 + C1_m1 * (
            torch.randn_like(L0) if t > 1 else torch.zeros_like(L0)
        )
        Ac = C0_m1 * A0 + C1_m1 * (
            torch.randn_like(A0) if t > 1 else torch.zeros_like(A0)
        )

        Fr = merge_masked(Fc, Fu % 1.0, mX)
        L = merge_masked(Lc, Lu, mL)
        A = merge_masked(Ac, Au, mA)

    return {
        "lattice": L,
        "frac_coords": Fr % 1.0,
        "atom_types": A.argmax(dim=-1) + 1,
    }


def make_toy_decoder(noise_scale: float = 0.05) -> DecoderFn:
    """Decoder that predicts near-zero noise (identity-ish reverse).

    Useful to unit-test that masks pin constrained sites regardless of the
    unconstrained denoiser path.
    """

    def decoder(time, atom_types, frac_coords, lattice):
        pred_l = noise_scale * torch.randn_like(lattice)
        pred_x = noise_scale * torch.randn_like(frac_coords)
        pred_t = noise_scale * torch.randn_like(atom_types)
        return pred_l, pred_x, pred_t

    return decoder
