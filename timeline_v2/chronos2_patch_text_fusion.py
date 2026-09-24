"""Frozen Chronos-2 with residual text attention before its native output head.

Numeric encoding may be cached because neither it nor the quantile head is
trained. Future targets are consumed only by Chronos-2's original loss function.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from chronos.chronos2.model import Chronos2Output


class PatchTextCrossAttention(nn.Module):
    def __init__(self, model_dim: int, text_dim: int, width: int, heads: int):
        super().__init__()
        if min(model_dim, text_dim, width, heads) < 1 or width % heads:
            raise ValueError('positive dimensions and width divisible by heads required')
        self.text_dim, self.width, self.heads = text_dim, width, heads
        self.query_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.text_norm = nn.LayerNorm(text_dim, elementwise_affine=False)
        self.query = nn.Linear(model_dim, width, bias=False)
        self.key = nn.Linear(text_dim, width, bias=False)
        self.value = nn.Linear(text_dim, width, bias=False)
        self.output = nn.Linear(width, model_dim, bias=False)
        # Exact native-model starting point; output weights receive gradients on
        # the first step, followed by Q/K/V as soon as output is nonzero.
        nn.init.zeros_(self.output.weight)

    def forward(self, hidden, text=None, mask=None):
        if text is None:
            if mask is not None:
                raise ValueError('text mask without text embeddings')
            return hidden
        if (text.ndim != 3 or text.shape[0] != hidden.shape[0]
                or text.shape[-1] != self.text_dim or text.shape[1] < 1
                or mask is None or mask.dtype != torch.bool
                or mask.shape != text.shape[:2]):
            raise ValueError('invalid batch, embedding dimension, or text mask')
        # Keep the validation shape fixed on MPS. Boolean indexing materializes
        # a different token count for each batch and expands the graph cache.
        clean = torch.where(mask[..., None], text, 0.).to(hidden.dtype)
        if not torch.isfinite(clean).all():
            raise ValueError('nonfinite visible text features')
        clean = self.text_norm(clean)
        batch, patches = hidden.shape[:2]
        tokens, size = text.shape[1], self.width // self.heads
        q = self.query(self.query_norm(hidden)).reshape(batch, patches, self.heads, size).transpose(1, 2)
        k = self.key(clean).reshape(batch, tokens, self.heads, size).transpose(1, 2)
        v = self.value(clean).reshape(batch, tokens, self.heads, size).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(size)
        visible = mask[:, None, None, :]
        scores = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=-1) * visible
        total = weights.sum(dim=-1, keepdim=True)
        weights = weights / torch.where(total > 0, total, torch.ones_like(total))
        read = (weights @ v).transpose(1, 2).reshape(batch, patches, self.width)
        return hidden + self.output(read)


class Chronos2PatchTextFusion(nn.Module):
    def __init__(self, backbone, *, text_dim=5120, width=128, heads=4):
        super().__init__()
        self.backbone = backbone
        self.spec = dict(text_dim=text_dim, width=width, heads=heads)
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.fusion = PatchTextCrossAttention(backbone.model_dim, text_dim, width, heads)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def encode_numeric(self, context, *, context_mask=None, group_ids=None,
                       num_output_patches=1, future_covariates=None,
                       future_covariates_mask=None):
        encoded, loc_scale, future_mask, _ = self.backbone.encode(
            context=context, context_mask=context_mask, group_ids=group_ids,
            num_output_patches=num_output_patches, future_covariates=future_covariates,
            future_covariates_mask=future_covariates_mask)
        return dict(hidden=encoded[0][:, -num_output_patches:].detach(),
                    loc=loc_scale[0].detach(), scale=loc_scale[1].detach(),
                    future_covariates_mask=future_mask.detach(),
                    num_output_patches=num_output_patches)

    def predict_from_cache(self, cache, text_embeddings=None, text_mask=None, *,
                           future_target=None, future_target_mask=None):
        hidden = self.fusion(cache['hidden'], text_embeddings, text_mask)
        batch, patches = hidden.shape[:2]
        if patches != cache['num_output_patches']:
            raise ValueError('cached future patch count differs')
        q, p = self.backbone.num_quantiles, self.backbone.chronos_config.output_patch_size
        raw = self.backbone.output_patch_embedding(hidden)
        normalized = raw.reshape(batch, patches, q, p).permute(0, 2, 1, 3).reshape(batch, q, patches*p)
        loc_scale = (cache['loc'], cache['scale'])
        loss = None
        if future_target is not None:
            loss = self.backbone._compute_loss(
                quantile_preds=normalized, future_target=future_target,
                future_target_mask=future_target_mask,
                patched_future_covariates_mask=cache['future_covariates_mask'],
                loc_scale=loc_scale, num_output_patches=patches)
        predictions = self.backbone.instance_norm.inverse(normalized.reshape(batch, -1), loc_scale)
        return Chronos2Output(loss=loss, quantile_preds=predictions.reshape(batch, q, patches*p))

    def forward(self, context, *, text_embeddings=None, text_mask=None,
                future_target=None, future_target_mask=None, **numeric_kwargs):
        cache = self.encode_numeric(context, **numeric_kwargs)
        return self.predict_from_cache(cache, text_embeddings, text_mask,
            future_target=future_target, future_target_mask=future_target_mask)

    def save_adapter(self, path):
        torch.save(dict(schema_version=1, spec=self.spec,
                        fusion_state={k: v.detach().cpu().contiguous()
                                      for k, v in self.fusion.state_dict().items()}), Path(path))

    @classmethod
    def load_adapter(cls, backbone, path):
        saved = torch.load(Path(path), map_location='cpu', weights_only=True)
        if saved['schema_version'] != 1:
            raise ValueError('unsupported adapter schema')
        result = cls(backbone, **saved['spec'])
        result.fusion.load_state_dict(saved['fusion_state'], strict=True)
        return result
