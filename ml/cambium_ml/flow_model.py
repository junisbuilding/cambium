from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .genome import FIELD_RANGES, GENOME_DIM, KEY_TO_IDX

BG_COS_IDX = KEY_TO_IDX["bg_hue_cos"]
BG_SIN_IDX = KEY_TO_IDX["bg_hue_sin"]
AC_COS_IDX = KEY_TO_IDX["accent_hue_cos"]
AC_SIN_IDX = KEY_TO_IDX["accent_hue_sin"]
SEC_SHIFT_IDX = KEY_TO_IDX["secondary_hue_shift"]
SIGNED_INDICES = {i for i, (lo, _hi) in enumerate(FIELD_RANGES) if lo < 0.0}


def sinusoidal_time_embedding(t: torch.Tensor, dim: int = 32) -> torch.Tensor:
    """Standard deterministic sinusoidal time embedding matching WGSL implementation 1:1."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(1000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(1, half - 1)
    )
    args = t.unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    """Simple pre-LayerNorm residual MLP block — trivial and ultra-fast in WGSL."""

    def __init__(self, dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, film: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        h = self.norm(x)
        if film is not None:
            scale, bias = film
            h = h * (1.0 + scale) + bias
        h = F.silu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        return x + h


class CambiumFlowModel(nn.Module):
    """
    Gated State-Conditioned Conditional Flow Matching model.

    Two lightweight heads over shared conditioning (text_emb [384], z_curr [26]):
      1. Gate head: predicts per-dimension update probability g in (0, 1)^26.
         - Absolute / multimodal / blend prompts -> g ~= 1 (all axes flow freely)
         - Stateful nudges ("warmer", "more spacious") -> g ~= 0 on untouched axes
      2. Flow velocity head: predicts v_theta(x_t, t, cond) to integrate x_0 ~ N(0, I) -> z_flow
         in 8 Euler steps, capturing sharp multi-modal distributions without MSE averaging.
    """

    def __init__(
        self,
        emb_dim: int = 384,
        genome_dim: int = GENOME_DIM,
        cond_dim: int = 256,
        flow_dim: int = 384,
        time_dim: int = 32,
        num_blocks: int = 4,
        dropout: float = 0.05,
        num_passes: int | None = None,
        time_film: bool = False,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.genome_dim = genome_dim
        self.cond_dim = cond_dim
        self.flow_dim = flow_dim
        self.time_dim = time_dim
        self.num_blocks = num_blocks
        self.num_passes = num_blocks if num_passes is None else num_passes
        if num_blocks < 1 or self.num_passes < num_blocks:
            raise ValueError("Expected num_passes >= num_blocks >= 1")

        # Shared conditioning encoder over [text_emb, z_curr]
        self.cond_fc1 = nn.Linear(emb_dim + genome_dim, cond_dim)
        self.cond_norm1 = nn.LayerNorm(cond_dim)
        self.cond_fc2 = nn.Linear(cond_dim, cond_dim)
        self.cond_norm2 = nn.LayerNorm(cond_dim)

        # Update gate head (predicts logits for touched_mask)
        self.gate_fc1 = nn.Linear(cond_dim, cond_dim)
        self.gate_norm = nn.LayerNorm(cond_dim)
        self.gate_out = nn.Linear(cond_dim, genome_dim)

        # Conditional Flow Matching velocity network
        self.flow_in = nn.Linear(genome_dim + time_dim + cond_dim, flow_dim)
        self.blocks = nn.ModuleList([ResBlock(flow_dim, dropout=dropout) for _ in range(num_blocks)])
        self.flow_norm = nn.LayerNorm(flow_dim)
        self.flow_out = nn.Linear(flow_dim, genome_dim)
        self.time_film = nn.Linear(time_dim, 2 * flow_dim) if time_film else None

    def encode_cond(self, text_emb: torch.Tensor, z_curr: torch.Tensor) -> torch.Tensor:
        h = torch.cat([text_emb, z_curr], dim=-1)
        h = F.silu(self.cond_norm1(self.cond_fc1(h)))
        h = F.silu(self.cond_norm2(self.cond_fc2(h)))
        return h

    def predict_gate_logits(self, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gate_norm(self.gate_fc1(cond)))
        return self.gate_out(h)

    def predict_velocity(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_emb = sinusoidal_time_embedding(t, self.time_dim)
        h = torch.cat([x_t, t_emb, cond], dim=-1)
        h = F.silu(self.flow_in(h))
        film = self.time_film(t_emb).chunk(2, dim=-1) if self.time_film is not None else None
        for i in range(self.num_passes):
            h = self.blocks[i % self.num_blocks](h, film)
        return self.flow_out(self.flow_norm(h))

    @staticmethod
    def project_genome(z: torch.Tensor) -> torch.Tensor:
        """Clamp scalar dimensions to schema ranges and unit-normalize circular hue pairs."""
        out = z.clone()
        dim = out.shape[-1]
        for i in range(dim):
            if i in SIGNED_INDICES:
                out[..., i] = out[..., i].clamp(-1.0, 1.0)
            else:
                out[..., i] = out[..., i].clamp(0.0, 1.0)

        bg_norm = torch.hypot(out[..., BG_COS_IDX], out[..., BG_SIN_IDX]).clamp(min=1e-6)
        out[..., BG_COS_IDX] = out[..., BG_COS_IDX] / bg_norm
        out[..., BG_SIN_IDX] = out[..., BG_SIN_IDX] / bg_norm

        ac_norm = torch.hypot(out[..., AC_COS_IDX], out[..., AC_SIN_IDX]).clamp(min=1e-6)
        out[..., AC_COS_IDX] = out[..., AC_COS_IDX] / ac_norm
        out[..., AC_SIN_IDX] = out[..., AC_SIN_IDX] / ac_norm

        # Polarity crispness projection: only push stray mid-grey values in (0.20, 0.80)
        # out to crisp dark/light without disturbing already-valid preserved polarities.
        p = out[..., 0]
        in_mud = (p > 0.20) & (p < 0.80)
        p_fixed = torch.where(p < 0.5, torch.full_like(p, 0.16), torch.full_like(p, 0.84))
        out[..., 0] = torch.where(in_mud, p_fixed, p)
        return out

    @torch.no_grad()
    def sample(
        self,
        text_emb: torch.Tensor,
        z_curr: torch.Tensor,
        noise: torch.Tensor | None = None,
        steps: int = 12,
        gate_sharpness: float = 1.5,
        guidance_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Integrate flow ODE from x_0 ~ N(0, I) to x_1 using Euler steps, with optional
        Classifier-Free Guidance (CFG: v = v_uncond + w * (v_cond - v_uncond)),
        then apply the learned preservation gate against z_curr.
        Returns (z_out, gate_probs).
        """
        bsz = text_emb.shape[0]
        cond = self.encode_cond(text_emb, z_curr)
        use_cfg = abs(guidance_scale - 1.0) > 1e-4
        cond_uncond = self.encode_cond(torch.zeros_like(text_emb), z_curr) if use_cfg else None

        gate_logits = self.predict_gate_logits(cond)
        gate = torch.sigmoid(gate_logits * gate_sharpness)
        # Snap ultra-confident gates cleanly to 0 or 1 to prevent tiny numeric creep on preserved dims
        gate_clean = torch.where(gate < 0.08, torch.zeros_like(gate), gate)
        gate_clean = torch.where(gate_clean > 0.92, torch.ones_like(gate_clean), gate_clean)

        x = torch.randn(bsz, self.genome_dim, device=text_emb.device, dtype=text_emb.dtype) if noise is None else noise.clone()
        dt = 1.0 / steps
        for step in range(steps):
            t_val = torch.full((bsz,), step * dt, device=text_emb.device, dtype=text_emb.dtype)
            v_cond = self.predict_velocity(x, t_val, cond)
            if use_cfg and cond_uncond is not None:
                v_uncond = self.predict_velocity(x, t_val, cond_uncond)
                v = v_uncond + guidance_scale * (v_cond - v_uncond)
            else:
                v = v_cond
            x = x + dt * v

        z_mixed = (1.0 - gate_clean) * z_curr + gate_clean * x
        return self.project_genome(z_mixed), gate_clean
