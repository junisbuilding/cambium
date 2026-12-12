from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTModel

DEIT_TINY_ID = "facebook/deit-tiny-patch16-224"
VISION_IMG_SIZE = 128
VISION_PATCH_SIZE = 16
VISION_NUM_PATCHES = (VISION_IMG_SIZE // VISION_PATCH_SIZE) ** 2  # 64
VISION_SEQ_LEN = VISION_NUM_PATCHES + 1  # 65 (CLS + 64 patches)

# Standard DeiT / ImageNet normalization (verified against AutoImageProcessor)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def interpolate_pos_embed_2d(pos_embed: torch.Tensor, target_grid: int) -> torch.Tensor:
    """Bicubic-interpolate ViT [1, 1 + G0*G0, H] positional embeddings to [1, 1 + target_grid^2, H]."""
    cls_pos = pos_embed[:, :1, :]
    patch_pos = pos_embed[:, 1:, :]
    n_orig = patch_pos.shape[1]
    h_dim = patch_pos.shape[2]
    g0 = int(round(math.sqrt(n_orig)))
    assert g0 * g0 == n_orig, f"Expected square patch grid, got {n_orig}"
    if g0 == target_grid:
        return pos_embed.clone()
    grid = patch_pos.reshape(1, g0, g0, h_dim).permute(0, 3, 1, 2)  # [1, H, g0, g0]
    interp = F.interpolate(grid, size=(target_grid, target_grid), mode="bicubic", align_corners=False)
    patch_new = interp.permute(0, 2, 3, 1).reshape(1, target_grid * target_grid, h_dim)
    return torch.cat([cls_pos, patch_new], dim=1)


class CambiumVisionModel(nn.Module):
    """
    Tiny Vision Transformer (~5.8M params -> ~3.5 MiB in int4_g32 + fp16) that maps
    128x128 RGB images directly into Cambium's 384-dim LoRA-tuned MiniLM semantic space.

    Every 2D projection has in_dim in {192, 384, 768} (all divisible by 32 with even
    group counts), so it runs natively on our exact int4_g32 WebGPU WGSL shaders.
    """

    def __init__(
        self,
        backbone_id: str = DEIT_TINY_ID,
        img_size: int = VISION_IMG_SIZE,
        emb_dim: int = 384,
        pretrained: bool = True,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = VISION_PATCH_SIZE
        self.grid_size = img_size // self.patch_size
        self.emb_dim = emb_dim

        if pretrained:
            vit = ViTModel.from_pretrained(backbone_id, add_pooling_layer=False, use_kernels=False)
        else:
            from transformers import ViTConfig

            cfg = ViTConfig(
                hidden_size=192,
                num_hidden_layers=12,
                num_attention_heads=3,
                intermediate_size=768,
                image_size=224,
                patch_size=16,
                layer_norm_eps=1e-12,
            )
            vit = ViTModel(cfg, add_pooling_layer=False)

        # Interpolate positional embeddings once to target grid (8x8 = 64 patches + CLS = 65)
        with torch.no_grad():
            new_pos = interpolate_pos_embed_2d(vit.embeddings.position_embeddings.data, self.grid_size)
        vit.embeddings.position_embeddings = nn.Parameter(new_pos)
        vit.embeddings.patch_embeddings.image_size = (img_size, img_size)
        vit.embeddings.patch_embeddings.num_patches = self.grid_size * self.grid_size
        vit.config.image_size = img_size

        self.vit = vit
        h_dim = int(vit.config.hidden_size)  # 192

        # Bridge from concatenated [CLS (192), mean_patches (192)] = 384 -> 384 L2-normed Cambium space
        self.bridge_fc1 = nn.Linear(h_dim * 2, emb_dim)
        self.bridge_norm1 = nn.LayerNorm(emb_dim)
        self.bridge_drop = nn.Dropout(dropout)
        self.bridge_fc2 = nn.Linear(emb_dim, emb_dim)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # Exact ViT embedding + encoder pass (zero size-check quirks, 1:1 with WGSL)
        patches = self.vit.embeddings.patch_embeddings.projection(pixel_values)  # [B, 192, 8, 8]
        patches = patches.flatten(2).transpose(1, 2)  # [B, 64, 192]
        cls = self.vit.embeddings.cls_token.expand(patches.shape[0], -1, -1)
        x = torch.cat([cls, patches], dim=1) + self.vit.embeddings.position_embeddings
        x = self.vit.embeddings.dropout(x)
        for layer in self.vit.layers:
            x = layer(x)
        tokens = self.vit.layernorm(x)  # [B, 65, 192]
        cls_tok = tokens[:, 0]
        mean_patch = tokens[:, 1:].mean(dim=1)
        pooled = torch.cat([cls_tok, mean_patch], dim=-1)  # [B, 384]
        h = F.silu(self.bridge_norm1(self.bridge_fc1(pooled)))
        h = self.bridge_drop(h)
        emb = self.bridge_fc2(h)
        return F.normalize(emb, p=2, dim=-1)
