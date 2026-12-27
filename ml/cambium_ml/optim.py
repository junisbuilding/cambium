# Adapted from Cirno's triton-lie-former (triton_lie_former/optim.py).
# MIT License
#
# Copyright (c) 2026 burrowdweller
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
Clean-Room GPU MP-2S Optimizer (`p = 1/4` Kronecker-Preconditioned Muon + AdamW) & WSD Schedule
-----------------------------------------------------------------------------------------------
First-principles PyTorch implementation designed for Lie-Former / SpinField backbones and
general Transformer/hybrid language models:

  - Two-sided Kronecker gradient covariance preconditioning (`MP-2S`) on 2D matrices with
    `max(m, n) <= max_precond_dim`, automatic one-sided (`MP-1S`) fallback when one side
    exceeds `max_precond_dim`, and standard Muon fallback when both sides exceed it.
  - Trace-normalized covariance + Marchenko-Pastur RMT shrinkage damping:
        lam = clip(sqrt(d / N_eff), lam_min, lam_max)
  - Zero-SVD symmetric inverse 4th-root `P = C_hat^{-1/4}` via coupled Newton-Schulz in exact
    IEEE-754 FP32 (temporarily disabling TF32 inside the coupled loop so `max|P^4 C - I| < 1e-4`),
    refreshed every `precond_interval` steps (~4% total wall-clock overhead on RTX 4070).
  - Exact Frobenius RMS grafting (`||U_pol||_F / ||U_mp||_F`) + Moonlight RMS scaling
    (`0.2 * sqrt(max(m, n))`) to match Muon's exact per-layer step budget.
  - Optional per-tier LR multipliers (`tier_lr_mults`, `tier_fn`) and decoupled L2 anchor
    tethering (`tether_weight`, `anchor_state`) for fine-tuning / distillation.
  - `wsd_sqrt_lr_scale`: Warmup -> Constant Stable Plateau -> `1 - sqrt(q)` cooling quench
    (final 20% by default), which pairs strongly with `MP-2S`.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable

import torch
import torch.nn as nn


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute polar orthogonalization via 5-step quintic Newton-Schulz iteration in bf16."""
    if G.ndim != 2:
        raise ValueError(f"zeropower_via_newtonschulz5 expects a 2D tensor, got shape {tuple(G.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


@torch.no_grad()
def coupled_ns_inv_fourth_root(
    C_hat: torch.Tensor,
    eye: torch.Tensor | None = None,
    n_iters: int = 12,
) -> torch.Tensor:
    """Compute exact symmetric SPD `C_hat^{-1/4}` in IEEE-754 FP32 without SVD (zero CPU sync).

    Uses a tight O(d^2) spectral upper bound `alpha > lambda_max(C_hat)` so that
    `Y_0 = C_hat / alpha` has all eigenvalues strictly inside `(0, 1)`, then runs
    the p=4 coupled Newton-Schulz recurrence:
        T_k     = 0.25 * (5 I - Y_k)
        Y_{k+1} = Y_k @ T_k^4
        W_{k+1} = W_k @ T_k
    which commutes identically with `C_hat` and converges quadratically to `Y_0^{-1/4}`.
    Temporarily disables CUDA TF32 inside the loop because TF32's 10-bit mantissa causes
    ~1e-2 drift over 12 iterations, whereas exact FP32 achieves `< 1e-5` residual error.
    """
    if C_hat.ndim != 2 or C_hat.shape[0] != C_hat.shape[1]:
        raise ValueError(f"coupled_ns_inv_fourth_root expects a square 2D tensor, got {tuple(C_hat.shape)}")
    d = C_hat.shape[0]
    C = 0.5 * (C_hat.float() + C_hat.float().T)
    if eye is None:
        eye = torch.eye(d, device=C.device, dtype=torch.float32)
    else:
        eye = eye.to(device=C.device, dtype=torch.float32)

    # Tight strict spectral upper bound valid for any SPD matrix:
    # min(||C||_inf, 1 + ||C - I||_F, trace(C))
    inf_norm = C.abs().sum(dim=-1).amax()
    frob_bound = 1.0 + (C - eye).norm()
    trace_bound = torch.trace(C)
    alpha = torch.minimum(inf_norm, torch.minimum(frob_bound, trace_bound)).clamp_min(1e-12) * 1.01

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        Y = C / alpha
        W = eye.clone()
        for _ in range(n_iters):
            T = 0.25 * (5.0 * eye - Y)
            T2 = T @ T
            T4 = T2 @ T2
            Y = Y @ T4
            W = W @ T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    P = W * alpha.pow(-0.25)
    P = 0.5 * (P + P.T)
    return torch.where(torch.isfinite(P).all(), P, eye)


def wsd_sqrt_lr_scale(
    step: int,
    total_steps: int,
    warmup: int,
    quench_start: float = 0.80,
    min_ratio: float = 0.02,
) -> float:
    """Warmup -> Constant Stable Plateau -> `1 - sqrt(q)` Cooling Quench schedule multiplier.

    Args:
        step: 1-indexed current optimization step.
        total_steps: Total number of optimization steps.
        warmup: Number of linear warmup steps.
        quench_start: Fraction of `total_steps` at which `1 - sqrt(q)` decay begins (default 0.80).
        min_ratio: Final floor multiplier at `step == total_steps` (default 0.02).
    """
    if step <= warmup:
        return float(step) / float(max(1, warmup))
    prog = min(1.0, float(step) / float(max(1, total_steps)))
    if prog < quench_start:
        return 1.0
    q = min(1.0, max(0.0, (prog - quench_start) / max(1e-6, 1.0 - quench_start)))
    return float(min_ratio + (1.0 - min_ratio) * (1.0 - math.sqrt(q)))


class MP2SOptimizer:
    """General-purpose PyTorch `MP-2S` / `MP-1S` Kronecker-Preconditioned Muon + AdamW optimizer.

    Applies two-sided (`MP-2S`) or one-sided (`MP-1S`) Marchenko-Pastur damped Kronecker
    preconditioning + 5-step Newton-Schulz polar orthogonalization + Frobenius RMS grafting to
    2D hidden weight matrices, paired with AdamW on 1D/embedding/head/conv parameters.
    """

    DEFAULT_ADAM_PATTERNS: tuple[str, ...] = ("embed", "gate_out", "flow_out")

    def __init__(
        self,
        model: nn.Module,
        lr_muon: float = 2.0e-3,
        lr_adam: float = 1.0e-3,
        momentum: float = 0.95,
        beta_cov: float = 0.95,
        precond_interval: int = 10,
        ns_p4_iters: int = 12,
        ns_polar_iters: int = 5,
        max_precond_dim: int = 512,
        min_matrix_dim: int = 8,
        lam_min: float = 0.05,
        lam_max: float = 0.50,
        weight_decay: float = 0.05,
        betas_adam: tuple[float, float] = (0.9, 0.95),
        adam_name_patterns: Iterable[str] | None = None,
        tier_lr_mults: dict[str, float] | None = None,
        tier_fn: Callable[[str], str] | None = None,
        tether_weight: float = 0.0,
        anchor_state: dict[str, torch.Tensor] | None = None,
        untethered_tiers: Iterable[str] = ("head",),
    ):
        self.base_lr_muon = float(lr_muon)
        self.base_lr_adam = float(lr_adam)
        self.lr_scale = 1.0
        self.momentum = float(momentum)
        self.beta_cov = float(beta_cov)
        self.precond_interval = max(1, int(precond_interval))
        self.ns_p4_iters = int(ns_p4_iters)
        self.ns_polar_iters = int(ns_polar_iters)
        self.max_precond_dim = int(max_precond_dim)
        self.min_matrix_dim = int(min_matrix_dim)
        self.lam_min = float(lam_min)
        self.lam_max = float(lam_max)
        self.weight_decay = float(weight_decay)
        self.tether_weight = float(tether_weight)
        self.adam_name_patterns = tuple(
            self.DEFAULT_ADAM_PATTERNS if adam_name_patterns is None else adam_name_patterns
        )
        self.tier_lr_mults = dict(tier_lr_mults) if tier_lr_mults is not None else {"default": 1.0}
        self._tier_fn = tier_fn if tier_fn is not None else (lambda _name: "default")
        self._untethered_tiers = set(untethered_tiers)

        self.step_count = 0
        self._eye_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

        self.mp_entries: list[dict[str, Any]] = []
        adam_by_tier: dict[str, list[tuple[str, nn.Parameter]]] = {}

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            tier = self._tier_fn(name)
            mult = float(self.tier_lr_mults.get(tier, 1.0))
            is_adam = (
                p.ndim != 2
                or min(p.shape) < self.min_matrix_dim
                or any(pat in name for pat in self.adam_name_patterns)
            )
            if is_adam:
                adam_by_tier.setdefault(tier, []).append((name, p))
            else:
                m, n = p.shape
                use_left = m <= self.max_precond_dim
                use_right = n <= self.max_precond_dim
                dev = p.device
                anc = None
                if (
                    anchor_state is not None
                    and self.tether_weight > 0.0
                    and tier not in self._untethered_tiers
                    and name in anchor_state
                ):
                    anc = anchor_state[name].to(device=dev, dtype=p.dtype)
                self.mp_entries.append(
                    {
                        "name": name,
                        "param": p,
                        "tier": tier,
                        "mult": mult,
                        "buf": torch.zeros_like(p),
                        "use_left": use_left,
                        "use_right": use_right,
                        "L_ema": torch.zeros((m, m), device=dev, dtype=torch.float32) if use_left else None,
                        "R_ema": torch.zeros((n, n), device=dev, dtype=torch.float32) if use_right else None,
                        "P_L": torch.eye(m, device=dev, dtype=torch.float32) if use_left else None,
                        "P_R": torch.eye(n, device=dev, dtype=torch.float32) if use_right else None,
                        "anchor": anc,
                        "step": 0,
                    }
                )

        adam_groups: list[dict[str, Any]] = []
        self.adam_tether_pairs: list[tuple[nn.Parameter, torch.Tensor, float]] = []
        all_cuda = True
        has_adam_params = False
        for tier, items in adam_by_tier.items():
            if not items:
                continue
            has_adam_params = True
            mult = float(self.tier_lr_mults.get(tier, 1.0))
            params = [p for _, p in items]
            all_cuda = all_cuda and all(p.is_cuda for p in params)
            use_tether = (
                anchor_state is not None
                and self.tether_weight > 0.0
                and tier not in self._untethered_tiers
            )
            wd_tier = 0.0 if use_tether else self.weight_decay
            adam_groups.append(
                {
                    "params": params,
                    "lr": self.base_lr_adam * mult,
                    "weight_decay": wd_tier,
                    "tier_mult": mult,
                    "tier": tier,
                }
            )
            if use_tether:
                for name, p in items:
                    if name in anchor_state:
                        self.adam_tether_pairs.append(
                            (p, anchor_state[name].to(device=p.device, dtype=p.dtype), mult)
                        )

        self.adam: torch.optim.AdamW | None
        if has_adam_params:
            self.adam = torch.optim.AdamW(adam_groups, betas=betas_adam, fused=all_cuda)
        else:
            self.adam = None

    def summary_str(self) -> str:
        n_2s = sum(1 for e in self.mp_entries if e["use_left"] and e["use_right"])
        n_1s = sum(1 for e in self.mp_entries if e["use_left"] ^ e["use_right"])
        n_0s = sum(1 for e in self.mp_entries if not e["use_left"] and not e["use_right"])
        n_adam = sum(len(pg["params"]) for pg in self.adam.param_groups) if self.adam is not None else 0
        tiers_str = ",".join(f"{k}={v:g}" for k, v in self.tier_lr_mults.items())
        return (
            f"MP2SOptimizer(MP-2S={n_2s}, MP-1S={n_1s}, Muon={n_0s}, AdamW={n_adam} | "
            f"max_dim={self.max_precond_dim}, interval={self.precond_interval}, "
            f"tiers=[{tiers_str}], tether={self.tether_weight:g})"
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.adam is not None:
            self.adam.zero_grad(set_to_none=set_to_none)
        for e in self.mp_entries:
            p = e["param"]
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def set_lr_scale(self, scale: float) -> None:
        self.lr_scale = float(scale)
        if self.adam is not None:
            for pg in self.adam.param_groups:
                pg["lr"] = self.base_lr_adam * pg["tier_mult"] * self.lr_scale

    def _get_eye(self, d: int, device: torch.device) -> torch.Tensor:
        key = (d, device)
        eye = self._eye_cache.get(key)
        if eye is None:
            eye = torch.eye(d, device=device, dtype=torch.float32)
            self._eye_cache[key] = eye
        return eye

    def _refresh_factor(self, ema: torch.Tensor, step: int, d_other: int) -> torch.Tensor:
        d = ema.shape[0]
        eye = self._get_eye(d, ema.device)
        bc = self.beta_cov
        bc_pow = bc ** step
        bias_corr = max(1e-6, 1.0 - bc_pow)
        C = ema / bias_corr
        mean_eig = torch.trace(C) / float(d)
        valid = torch.isfinite(mean_eig) & (mean_eig > 1e-12)
        safe_mean = torch.where(valid, mean_eig, mean_eig.new_tensor(1.0))

        C_norm = torch.where(valid, C / (safe_mean + 1e-12), eye)
        n_eff_steps = (1.0 - bc_pow) / max(1e-6, 1.0 - bc)
        n_eff = max(1.0, n_eff_steps * float(d_other))
        lam = max(self.lam_min, min(self.lam_max, math.sqrt(float(d) / n_eff)))

        C_hat = (1.0 - lam) * C_norm + lam * eye
        return coupled_ns_inv_fourth_root(C_hat, eye=eye, n_iters=self.ns_p4_iters)

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        mu = self.momentum
        bc = self.beta_cov
        one_m_bc = 1.0 - bc
        wd = self.weight_decay
        tether = self.tether_weight

        for e in self.mp_entries:
            p: nn.Parameter = e["param"]
            g = p.grad
            if g is None:
                continue

            e["step"] += 1
            st = e["step"]
            m, n = p.shape
            lr = self.base_lr_muon * e["mult"] * self.lr_scale

            # 1. Nesterov momentum
            buf: torch.Tensor = e["buf"]
            buf.mul_(mu).add_(g)
            u = g.add(buf, alpha=mu)

            # 2. Update Kronecker gradient covariance EMAs (FP32)
            g_f = g.float()
            do_refresh = (st == 1) or (st % self.precond_interval == 0)
            if e["use_left"]:
                L_ema: torch.Tensor = e["L_ema"]
                L_ema.mul_(bc).addmm_(g_f, g_f.T, beta=1.0, alpha=one_m_bc / float(n))
                if do_refresh:
                    e["P_L"] = self._refresh_factor(L_ema, st, d_other=n)
            if e["use_right"]:
                R_ema: torch.Tensor = e["R_ema"]
                R_ema.mul_(bc).addmm_(g_f.T, g_f, beta=1.0, alpha=one_m_bc / float(m))
                if do_refresh:
                    e["P_R"] = self._refresh_factor(R_ema, st, d_other=m)

            # 3. Precondition -> Polar NS5 -> Un-precondition + Frobenius RMS grafting
            u_f = u.float()
            P_L = e["P_L"]
            P_R = e["P_R"]
            if P_L is not None and P_R is not None:
                u_pre = (P_L @ u_f) @ P_R
            elif P_L is not None:
                u_pre = P_L @ u_f
            elif P_R is not None:
                u_pre = u_f @ P_R
            else:
                u_pre = u_f

            u_pol = zeropower_via_newtonschulz5(u_pre, steps=self.ns_polar_iters)

            if P_L is not None and P_R is not None:
                u_mp = (P_L @ u_pol) @ P_R
                graft = u_pol.norm() / (u_mp.norm() + 1e-8)
                u_upd = u_mp * graft
            elif P_L is not None:
                u_mp = P_L @ u_pol
                graft = u_pol.norm() / (u_mp.norm() + 1e-8)
                u_upd = u_mp * graft
            elif P_R is not None:
                u_mp = u_pol @ P_R
                graft = u_pol.norm() / (u_mp.norm() + 1e-8)
                u_upd = u_mp * graft
            else:
                u_upd = u_pol

            # 4. Decoupled WD (or anchor tether) + RMS-scaled update
            rms_scale = 0.2 * math.sqrt(max(m, n))
            anc = e["anchor"]
            if anc is not None and tether > 0.0:
                p.add_(p - anc, alpha=-lr * tether)
            elif wd > 0.0:
                p.mul_(1.0 - lr * wd)
            p.add_(u_upd.to(p.dtype), alpha=-lr * rms_scale)

        if self.adam is not None:
            self.adam.step()

        if tether > 0.0 and self.adam_tether_pairs:
            for p, anc, mult in self.adam_tether_pairs:
                if p.grad is None:
                    continue
                lr_a = self.base_lr_adam * mult * self.lr_scale
                p.add_(p - anc, alpha=-lr_a * tether)


__all__ = [
    "zeropower_via_newtonschulz5",
    "coupled_ns_inv_fourth_root",
    "wsd_sqrt_lr_scale",
    "MP2SOptimizer",
]
