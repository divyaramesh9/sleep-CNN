"""A DistillSleep-S-inspired temporal head for the shared DeepSleepNet CNN."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..data_loading import STAGE_NAMES

from .encoder import DeepSleepNetEncoder


class ContextTransformer(nn.Module):
    def __init__(self, width=128, num_heads=4, feedforward_width=256,
                 dropout=0.1):
        super().__init__()
        self.encoder = DeepSleepNetEncoder()
        self.projection = nn.Linear(self.encoder.feature_size, width)
        self.attention = nn.MultiheadAttention(
            width, num_heads, dropout=dropout, batch_first=True
        )
        self.attention_norm = nn.BatchNorm1d(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, feedforward_width),
            nn.ReLU6(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_width, width),
        )
        self.feedforward_norm = nn.BatchNorm1d(width)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(width, len(STAGE_NAMES))
        frequencies = torch.exp(-math.log(10_000) * torch.arange(0, width, 2) / width)
        self.register_buffer("frequencies", frequencies, persistent=False)

    def _positions(self, offsets, dtype):
        angles = offsets.unsqueeze(-1) * self.frequencies
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2).to(dtype)

    @staticmethod
    def _normalize(norm, tokens):
        # A one-token batch can occur at a recording edge in the last batch.
        if norm.training and tokens.shape[0] == 1:
            return F.batch_norm(tokens, norm.running_mean, norm.running_var,
                                norm.weight, norm.bias, training=False, eps=norm.eps)
        return norm(tokens)

    def forward(self, x, lengths, targets):
        # The CNN sees only real EEG epochs, like in the recurrent models.
        features = self.projection(self.encoder(x))
        padded = nn.utils.rnn.pad_sequence(features.split(lengths), batch_first=True)
        lengths_tensor = torch.as_tensor(lengths, device=x.device)
        targets = targets.to(x.device)
        positions = torch.arange(padded.shape[1], device=x.device)
        valid = positions.unsqueeze(0) < lengths_tensor.unsqueeze(1)
        offsets = positions.unsqueeze(0) - targets.unsqueeze(1)
        tokens = padded + self._positions(offsets, padded.dtype)

        # Full attention within the supplied window. Padding is excluded from
        # both attention keys and batch normalization statistics.
        attended, _ = self.attention(
            tokens, tokens, tokens, key_padding_mask=~valid, need_weights=False
        )
        tokens = self._normalize(self.attention_norm, (tokens + self.dropout(attended))[valid])
        tokens = self._normalize(
            self.feedforward_norm, tokens + self.dropout(self.feedforward(tokens))
        )
        target_indices = lengths_tensor.cumsum(0) - lengths_tensor + targets
        return self.classifier(tokens[target_indices])
