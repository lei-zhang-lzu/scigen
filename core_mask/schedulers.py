"""Noise schedules matching DiffCSP / SCIGEN (cosine beta + log-spaced sigma)."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def _p_wrapped_normal(x, sigma, N=10, T=1.0):
    p_ = 0
    for i in range(-N, N + 1):
        p_ += torch.exp(-(x + T * i) ** 2 / 2 / sigma**2)
    return p_


def _d_log_p_wrapped_normal(x, sigma, N=10, T=1.0):
    p_ = 0
    for i in range(-N, N + 1):
        p_ += (x + T * i) / sigma**2 * torch.exp(-(x + T * i) ** 2 / 2 / sigma**2)
    return p_ / _p_wrapped_normal(x, sigma, N, T)


def _sigma_norm(sigma, T=1.0, sn=10000):
    sigmas = sigma[None, :].repeat(sn, 1)
    x_sample = sigma * torch.randn_like(sigmas)
    x_sample = x_sample % T
    normal_ = _d_log_p_wrapped_normal(x_sample, sigmas, T=T)
    return (normal_**2).mean(dim=0)


class BetaScheduler(nn.Module):
    """Gaussian diffusion schedule for lattice L and atom-type A."""

    def __init__(self, timesteps: int = 1000, scheduler_mode: str = "cosine"):
        super().__init__()
        self.timesteps = timesteps
        if scheduler_mode != "cosine":
            raise ValueError("core_mask ships cosine schedule only (paper default)")
        betas = cosine_beta_schedule(timesteps)
        betas = torch.cat([torch.zeros([1]), betas], dim=0)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        sigmas = torch.zeros_like(betas)
        sigmas[1:] = betas[1:] * (1.0 - alphas_cumprod[:-1]) / (1.0 - alphas_cumprod[1:])
        sigmas = torch.sqrt(sigmas)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sigmas", sigmas)


class SigmaScheduler(nn.Module):
    """Wrapped-normal schedule for fractional coordinates F (DiffCSP)."""

    def __init__(
        self,
        timesteps: int = 1000,
        sigma_begin: float = 0.01,
        sigma_end: float = 1.0,
    ):
        super().__init__()
        self.timesteps = timesteps
        self.sigma_begin = sigma_begin
        self.sigma_end = sigma_end
        sigmas = torch.FloatTensor(
            np.exp(np.linspace(np.log(sigma_begin), np.log(sigma_end), timesteps))
        )
        sigmas_norm_ = _sigma_norm(sigmas)
        self.register_buffer("sigmas", torch.cat([torch.zeros([1]), sigmas], dim=0))
        self.register_buffer(
            "sigmas_norm", torch.cat([torch.ones([1]), sigmas_norm_], dim=0)
        )
