"""Small CNN encoder and transformer decoder for image-to-LaTeX."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


def conv_out_length(length: int) -> int:
    """Length after Conv2d(kernel=3, stride=2, padding=1)."""
    return (length - 1) // 2 + 1


class ResidualStage(nn.Module):
    """Stride-2 residual block. The 1x1 skip matches the 3x3 output size."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = group_count(out_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        hidden = self.act(self.norm1(self.conv1(x)))
        hidden = self.norm2(self.conv2(hidden))
        return self.act(hidden + residual)


class Im2LatexModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_decode_len: int = 512,
        max_encode_len: int = 1024,
        max_feature_rows: int = 64,
        pad_id: int = 0,
        encoder: str = "pool",
        encoder_layers: int = 0,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        if encoder not in ("pool", "spatial", "hybrid"):
            raise ValueError("encoder must be 'pool', 'spatial', or 'hybrid'")
        if encoder == "hybrid" and encoder_layers <= 0:
            encoder_layers = 2
        if encoder != "hybrid":
            encoder_layers = 0
        self.d_model = d_model
        self.pad_id = pad_id
        self.encoder_type = encoder
        self.encoder_layers = encoder_layers
        self.downsample_stages = 3
        if encoder == "hybrid":
            self.encoder = nn.Sequential(
                ResidualStage(1, 64),
                ResidualStage(64, 128),
                ResidualStage(128, d_model),
            )
        else:
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(group_count(64), 64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(group_count(128), 128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, d_model, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(group_count(d_model), d_model),
                nn.ReLU(inplace=True),
            )
        if encoder == "pool":
            # Baseline A. Each horizontal position becomes one visual token.
            self.pool_height = nn.AdaptiveAvgPool2d((1, None))
            self.enc_pos = nn.Embedding(max_encode_len, d_model)
        else:
            # Row and column embeddings keep the feature grid 2D.
            self.row_pos = nn.Embedding(max_feature_rows, d_model)
            self.col_pos = nn.Embedding(max_encode_len, d_model)
        if encoder == "hybrid":
            vision_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.visual_encoder = nn.TransformerEncoder(
                vision_layer,
                num_layers=encoder_layers,
                enable_nested_tensor=False,
            )
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.dec_pos = nn.Embedding(max_decode_len, d_model)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.output = nn.Linear(d_model, vocab_size)

    def encoded_length(self, width: int) -> int:
        length = width
        for _ in range(self.downsample_stages):
            length = conv_out_length(length)
        return length

    def _valid_columns(self, content_widths: torch.Tensor, feature_width: int) -> torch.Tensor:
        valid = []
        for width in content_widths.tolist():
            valid.append(min(self.encoded_length(int(width)), feature_width))
        return torch.tensor(valid, device=content_widths.device)

    def encode(self, images: torch.Tensor, content_widths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(images)
        if self.encoder_type == "pool":
            return self._encode_pooled(features, images, content_widths)
        memory, memory_pad = self._encode_spatial(features, images, content_widths)
        if self.encoder_type == "hybrid":
            memory = self.visual_encoder(memory, src_key_padding_mask=memory_pad)
        return memory, memory_pad

    def _encode_pooled(
        self,
        features: torch.Tensor,
        images: torch.Tensor,
        content_widths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.pool_height(features).squeeze(2).transpose(1, 2)
        expected = self.encoded_length(int(images.size(-1)))
        if features.size(1) != expected:
            raise RuntimeError(f"Encoder width {features.size(1)} != expected {expected}")
        if features.size(1) > self.enc_pos.num_embeddings:
            raise ValueError("Encoder sequence is longer than max_encode_len")
        positions = torch.arange(features.size(1), device=features.device)
        memory = features + self.enc_pos(positions)[None, :, :]
        valid = self._valid_columns(content_widths, features.size(1))
        memory_pad = torch.arange(features.size(1), device=features.device)[None, :] >= valid[:, None]
        return memory, memory_pad

    def _encode_spatial(
        self,
        features: torch.Tensor,
        images: torch.Tensor,
        content_widths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _channels, height, width = features.shape
        expected_h = self.encoded_length(int(images.size(-2)))
        expected_w = self.encoded_length(int(images.size(-1)))
        if (height, width) != (expected_h, expected_w):
            raise RuntimeError(f"Encoder grid {(height, width)} != expected {(expected_h, expected_w)}")
        if height > self.row_pos.num_embeddings or width > self.col_pos.num_embeddings:
            raise ValueError("Encoder grid is larger than the 2D position tables")
        flat = features.permute(0, 2, 3, 1).reshape(batch, height * width, self.d_model)
        rows = torch.arange(height, device=features.device)
        cols = torch.arange(width, device=features.device)
        positions = self.row_pos(rows)[:, None, :] + self.col_pos(cols)[None, :, :]
        memory = flat + positions.reshape(height * width, self.d_model)[None, :, :]
        valid = self._valid_columns(content_widths, width)
        column_of = cols.view(1, width).expand(height, width).reshape(-1)
        memory_pad = column_of[None, :] >= valid[:, None]
        return memory, memory_pad

    def decode(
        self,
        memory: torch.Tensor,
        tgt_in: torch.Tensor,
        memory_pad: torch.Tensor,
        tgt_pad: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if tgt_in.size(1) > self.dec_pos.num_embeddings:
            raise ValueError("Decoder sequence is longer than max_decode_len")
        positions = torch.arange(tgt_in.size(1), device=tgt_in.device)
        hidden = self.embed(tgt_in) * math.sqrt(self.d_model)
        hidden = hidden + self.dec_pos(positions)[None, :, :]
        size = tgt_in.size(1)
        # True entries are positions the decoder is not allowed to attend to.
        causal = torch.triu(
            torch.ones(size, size, dtype=torch.bool, device=tgt_in.device),
            diagonal=1,
        )
        decoded = self.decoder(
            hidden,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=memory_pad,
        )
        return self.output(decoded)

    def forward(
        self,
        images: torch.Tensor,
        content_widths: torch.Tensor,
        tgt_in: torch.Tensor,
        tgt_pad: torch.Tensor,
    ) -> torch.Tensor:
        memory, memory_pad = self.encode(images, content_widths)
        return self.decode(memory, tgt_in, memory_pad, tgt_pad)

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        content_widths: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_tokens: int,
    ) -> torch.Tensor:
        memory, memory_pad = self.encode(images, content_widths)
        batch_size = images.size(0)
        tokens = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=images.device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=images.device)
        for _ in range(max_tokens + 1):
            logits = self.decode(memory, tokens, memory_pad)
            nxt = logits[:, -1].argmax(dim=-1)
            nxt = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
            finished = finished | nxt.eq(eos_id)
            tokens = torch.cat([tokens, nxt[:, None]], dim=1)
            if bool(finished.all()):
                break
        return tokens[:, 1:]
