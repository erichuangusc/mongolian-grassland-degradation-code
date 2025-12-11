# --------------------------------------------------------
# References:
# MAE: https://github.com/facebookresearch/mae
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# DeiT: https://github.com/facebookresearch/deit
# --------------------------------------------------------

from functools import partial

import torch
import torch.nn as nn

import timm.models.vision_transformer

from util.pos_embed import get_2d_sincos_pos_embed, get_1d_sincos_pos_embed_from_grid_torch


class VisionTransformer(timm.models.vision_transformer.VisionTransformer):
    """ Vision Transformer with support for global average pooling
    """
    def __init__(self, global_pool=False, **kwargs):
        super(VisionTransformer, self).__init__(**kwargs)

        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, kwargs['embed_dim'] - 384))

        self.global_pool = global_pool
        if self.global_pool:
            norm_layer = kwargs['norm_layer']
            embed_dim = kwargs['embed_dim']
            self.fc_norm = norm_layer(embed_dim)

            del self.norm  # remove the original norm

    def forward(self, x, timestamps):
        x = self.forward_features(x, timestamps)
        x = self.head(x)
        return x

    def forward_features(self, x, timestamps):
        """
        x: [B, T, C, H, W]  (T temporal frames per sample)
        timestamps: ignored for now (we run a purely spatial ViT over stacked time)
        """
        B, T, C, H, W = x.shape  # T can be any positive int (e.g. 7)
    
        # Merge temporal and batch dims so patch_embed sees each frame as an image
        x = x.view(B * T, C, H, W)        # [B*T, C, H, W]
        x = self.patch_embed(x)           # [B*T, N, D]
        N, D = x.shape[1], x.shape[2]
    
        # Reshape back to [B, T, N, D] and flatten (T,N) into token dimension
        x = x.view(B, T, N, D)            # [B, T, N, D]
        x = x.flatten(1, 2)               # [B, T*N, D]
    
        # Prepend class token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, D]
        x = torch.cat((cls_tokens, x), dim=1)          # [B, 1 + T*N, D]
    
        # ----- positional embedding (only if dim matches) -----
        if hasattr(self, "pos_embed") and self.pos_embed is not None:
            pe = self.pos_embed.to(x.device)           # [1, L_pe, D_pe]
            L_x, D_x = x.shape[1], x.shape[2]
            L_pe, D_pe = pe.shape[1], pe.shape[2]
    
            if D_pe != D_x:
                # checkpoint pos_embed dim (e.g. 384) != model dim (e.g. 768):
                # skip pos_embed entirely to avoid shape errors
                print(
                    f"[forward_features] Skipping pos_embed: D_pe={D_pe}, D_x={D_x} "
                    f"(mismatched embedding dims)"
                )
            else:
                if L_pe == L_x:
                    x = x + pe
                else:
                    # interpolate along token dimension if lengths differ
                    pe_tokens = pe.transpose(1, 2)  # [1, D, L_pe]
                    pe_tokens = torch.nn.functional.interpolate(
                        pe_tokens, size=L_x, mode="linear", align_corners=False
                    )
                    pe_tokens = pe_tokens.transpose(1, 2)  # [1, L_x, D]
                    x = x + pe_tokens
        # ------------------------------------------------------
    
        x = self.pos_drop(x)
    
        # Transformer blocks
        for blk in self.blocks:
            x = blk(x)
    
        # ----- safe final norm (if present) -----
        if hasattr(self, "norm") and self.norm is not None:
            x = self.norm(x)
        elif hasattr(self, "fc_norm") and self.fc_norm is not None:
            x = self.fc_norm(x)
        # else: no final norm, leave x as-is
        # ---------------------------------------
    
        if self.global_pool:
            # Take mean over non-CLS tokens
            return x[:, 1:].mean(dim=1)
        else:
            # Return CLS token
            return x[:, 0]






def vit_base_patch16(**kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def vit_large_patch16(**kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def vit_huge_patch14(**kwargs):
    model = VisionTransformer(
        patch_size=14, embed_dim=1280, depth=32, num_heads=16, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


# from models_vit import vit_large_patch16
# vit_large_patch16_nontemp = vit_large_patch16