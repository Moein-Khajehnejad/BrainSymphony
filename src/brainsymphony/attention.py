"""Multi-head attention with pre-normalized residual Transformer blocks."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        attention_dropout: float = 0.1,
        projection_dropout: float = 0.1,
        qkv_bias: bool = True,
        output_bias: bool = True,
    ):
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, but received {dim}.")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, but received {num_heads}.")
        if dim % num_heads != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by num_heads ({num_heads})."
            )
        if not 0.0 <= attention_dropout < 1.0:
            raise ValueError(
                f"attention_dropout must be in [0, 1), but received {attention_dropout}."
            )
        if not 0.0 <= projection_dropout < 1.0:
            raise ValueError(
                f"projection_dropout must be in [0, 1), but received {projection_dropout}."
            )
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.attention_dropout = attention_dropout
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.output_projection = nn.Linear(dim, dim, bias=output_bias)
        self.output_dropout = nn.Dropout(projection_dropout)

    def forward(
        self,
        x: torch.Tensor,
        valid_token_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if x.ndim != 3:
            raise ValueError(
                f"MultiHeadSelfAttention expects x with shape (B, S, D), but received {tuple(x.shape)}."
            )
        (batch_size, sequence_length, embed_dim) = x.shape
        if embed_dim != self.dim:
            raise ValueError(
                f"Expected embedding dimension {self.dim}, but received {embed_dim}."
            )
        if sequence_length == 0:
            raise ValueError("The token sequence must contain at least one token.")
        if valid_token_mask is not None:
            if valid_token_mask.shape != (batch_size, sequence_length):
                raise ValueError(
                    f"valid_token_mask must have shape ({batch_size}, {sequence_length}), but received {tuple(valid_token_mask.shape)}."
                )
            valid_token_mask = valid_token_mask.to(device=x.device, dtype=torch.bool)
            if not valid_token_mask.any(dim=1).all():
                raise ValueError("Every sample must contain at least one valid token.")
        qkv = self.qkv(x)
        qkv = qkv.reshape(batch_size, sequence_length, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        (query, key, value) = qkv.unbind(dim=0)
        attention_mask = None
        if valid_token_mask is not None:
            attention_mask = valid_token_mask[:, None, None, :]
        if is_causal and valid_token_mask is not None:
            causal_mask = torch.ones(
                sequence_length, sequence_length, dtype=torch.bool, device=x.device
            ).tril()
            causal_mask = causal_mask[None, None, :, :]
            attention_mask = attention_mask & causal_mask
        if not return_attention:
            dropout_probability = self.attention_dropout if self.training else 0.0
            attention_output = F.scaled_dot_product_attention(
                query=query,
                key=key,
                value=value,
                attn_mask=attention_mask,
                dropout_p=dropout_probability,
                is_causal=is_causal and valid_token_mask is None,
            )
            attention_weights = None
        else:
            attention_logits = torch.matmul(
                query.float(), key.float().transpose(-2, -1)
            )
            attention_logits = attention_logits * self.scale
            if attention_mask is not None:
                attention_logits = attention_logits.masked_fill(
                    ~attention_mask, float("-inf")
                )
            elif is_causal:
                causal_mask = torch.ones(
                    sequence_length, sequence_length, dtype=torch.bool, device=x.device
                ).tril()
                attention_logits = attention_logits.masked_fill(
                    ~causal_mask[None, None, :, :], float("-inf")
                )
            attention_weights = torch.softmax(attention_logits, dim=-1)
            dropped_attention_weights = F.dropout(
                attention_weights, p=self.attention_dropout, training=self.training
            )
            attention_output = torch.matmul(
                dropped_attention_weights.to(dtype=value.dtype), value
            )
        attention_output = (
            attention_output.transpose(1, 2)
            .contiguous()
            .reshape(batch_size, sequence_length, self.dim)
        )
        output = self.output_projection(attention_output)
        output = self.output_dropout(output)
        if valid_token_mask is not None:
            output = output * valid_token_mask.unsqueeze(-1).to(dtype=output.dtype)
        return (output, attention_weights)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_dim: int,
        attention_dropout: float = 0.1,
        projection_dropout: float = 0.1,
        mlp_dropout: float = 0.1,
        qkv_bias: bool = True,
        layer_norm_eps: float = 1e-05,
        layer_norm_bias: bool = True,
    ):
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, but received {dim}.")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, but received {num_heads}.")
        if dim % num_heads != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by num_heads ({num_heads})."
            )
        if mlp_dim <= 0:
            raise ValueError(f"mlp_dim must be positive, but received {mlp_dim}.")
        for name, probability in (
            ("attention_dropout", attention_dropout),
            ("projection_dropout", projection_dropout),
            ("mlp_dropout", mlp_dropout),
        ):
            if not 0.0 <= probability < 1.0:
                raise ValueError(
                    f"{name} must be in [0, 1), but received {probability}."
                )
        if layer_norm_eps <= 0:
            raise ValueError(
                f"layer_norm_eps must be positive, but received {layer_norm_eps}."
            )
        self.dim = dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.attention_norm = nn.LayerNorm(
            normalized_shape=dim, eps=layer_norm_eps, elementwise_affine=True
        )
        self.mlp_norm = nn.LayerNorm(
            normalized_shape=dim, eps=layer_norm_eps, elementwise_affine=True
        )
        self.attention = MultiHeadSelfAttention(
            dim=dim,
            num_heads=num_heads,
            attention_dropout=attention_dropout,
            projection_dropout=projection_dropout,
            qkv_bias=qkv_bias,
            output_bias=True,
        )
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(mlp_dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_token_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if x.ndim != 3:
            raise ValueError(
                f"TransformerBlock expects x with shape (B, S, D), but received {tuple(x.shape)}."
            )
        (batch_size, sequence_length, embed_dim) = x.shape
        if embed_dim != self.dim:
            raise ValueError(
                f"Expected embedding dimension {self.dim}, but received {embed_dim}."
            )
        if sequence_length == 0:
            raise ValueError("The sequence must contain at least one token.")
        if valid_token_mask is not None:
            expected_shape = (batch_size, sequence_length)
            if valid_token_mask.shape != expected_shape:
                raise ValueError(
                    f"valid_token_mask must have shape {expected_shape}, but received {tuple(valid_token_mask.shape)}."
                )
            valid_token_mask = valid_token_mask.to(device=x.device, dtype=torch.bool)
            if not valid_token_mask.any(dim=1).all():
                raise ValueError("Every sample must contain at least one valid token.")
            x = x * valid_token_mask.unsqueeze(-1).to(dtype=x.dtype)
        attention_input = self.attention_norm(x)
        (attention_output, attention_weights) = self.attention(
            attention_input,
            valid_token_mask=valid_token_mask,
            return_attention=return_attention,
            is_causal=is_causal,
        )
        x = x + attention_output
        if valid_token_mask is not None:
            x = x * valid_token_mask.unsqueeze(-1).to(dtype=x.dtype)
        mlp_input = self.mlp_norm(x)
        mlp_output = self.mlp(mlp_input)
        x = x + mlp_output
        if valid_token_mask is not None:
            x = x * valid_token_mask.unsqueeze(-1).to(dtype=x.dtype)
        return (x, attention_weights)
