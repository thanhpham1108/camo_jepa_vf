"""Static and motion feature fusion."""

import torch
from torch import nn


def _position_2d(grid: tuple[int, int], dim: int) -> torch.Tensor:
    """Unit-amplitude Fourier features, 1–8 cycles per image axis, in row-major order."""
    height, width = grid
    y, x = torch.meshgrid(
        (torch.arange(height) + 0.5) / height,
        (torch.arange(width) + 0.5) / width,
        indexing="ij",
    )
    freq = 2 * torch.pi * torch.arange(1, 9)
    phase = torch.stack((x, y), dim=-1).reshape(1, height * width, 2, 1) * freq
    features = torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(2)
    return features.repeat(1, 1, (dim + 31) // 32)[..., :dim]


class GatedCrossAttentionFusion(nn.Module):
    """Fuse static and dynamic tokens with zero-initialized cross-attention gating."""

    def __init__(
        self,
        latent_dim: int,
        num_heads: int = 4,
        fusion_scale: float = 1.0,
        static_grid: tuple[int, int] | None = None,
        motion_grid: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        if num_heads < 1:
            raise ValueError("num_heads must be positive")
        if latent_dim % num_heads != 0:
            for head_count in (8, 4, 2, 1):
                if latent_dim % head_count == 0:
                    num_heads = head_count
                    break
        self.latent_dim = latent_dim
        self.fusion_scale = fusion_scale
        self.cross_attn = nn.MultiheadAttention(latent_dim, num_heads, batch_first=True)
        self.gate = nn.Parameter(torch.zeros(1))
        self.norm_q = nn.LayerNorm(latent_dim)
        self.norm_kv = nn.LayerNorm(latent_dim)
        if (static_grid is None) != (motion_grid is None):
            raise ValueError("Position encoding requires both static and motion grids")
        self.register_buffer("pe_q", _position_2d(static_grid, latent_dim) if static_grid else None, persistent=False)
        self.register_buffer("pe_k", _position_2d(motion_grid, latent_dim) if motion_grid else None, persistent=False)

    def forward(self, static: torch.Tensor, dynamic: torch.Tensor) -> torch.Tensor:
        if static.ndim not in (3, 4):
            raise ValueError(
                "GatedCrossAttentionFusion expects (B, N, D) or (B, T, N, D); "
                f"got {tuple(static.shape)}"
            )
        if static.shape[-1] != self.latent_dim:
            raise ValueError(
                f"static latent dimension must be {self.latent_dim}; got {static.shape[-1]}"
            )
        if dynamic.shape[-1] != self.latent_dim:
            raise ValueError(
                f"dynamic latent dimension must be {self.latent_dim}; got {dynamic.shape[-1]}"
            )

        if static.ndim == 4:
            batch, time, static_tokens, latent_dim = static.shape
            dynamic_tokens = dynamic.shape[2]
            query = static.reshape(batch * time, static_tokens, latent_dim)
            key_value = dynamic.reshape(batch * time, dynamic_tokens, latent_dim)
        else:
            query = static
            key_value = dynamic

        q = self.norm_q(query)
        v = self.norm_kv(key_value)
        k = v
        if self.pe_q is not None:
            if q.size(1) != self.pe_q.size(1) or k.size(1) != self.pe_k.size(1):
                raise ValueError("Token counts do not match the configured static and motion grids")
            q = q + self.pe_q.to(dtype=q.dtype)
            k = k + self.pe_k.to(dtype=k.dtype)
        attn_out, _ = self.cross_attn(q, k, v, need_weights=False)
        fused = query + self.fusion_scale * torch.tanh(self.gate) * attn_out

        if static.ndim == 4:
            return fused.reshape(batch, time, static_tokens, latent_dim)
        return fused
