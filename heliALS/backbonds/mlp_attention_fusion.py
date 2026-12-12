"""Parameter-matched MLP and sensor-summary attention alternatives to FastKAN."""
import torch
from torch import nn

from .fastkan_fusion import FastKANSensorFusion
from utils.local_fusion_data import SENSORS


class ResidualMLPBlock(nn.Module):
    """Replace the KAN RBF branch with an MLP; retain LayerNorm and the SiLU base."""
    def __init__(self, input_dim, output_dim, hidden_dim):
        super().__init__()
        if hidden_dim < 1:
            raise ValueError('MLP hidden width must be positive')
        self.layernorm = nn.LayerNorm(input_dim)
        self.mlp = nn.Sequential(nn.Linear(input_dim, hidden_dim, bias=False), nn.SiLU(),
                                 nn.Linear(hidden_dim, output_dim, bias=False))
        self.base_linear = nn.Linear(input_dim, output_dim)
        self.base_activation = nn.SiLU()

    def forward(self, x):
        return self.mlp(self.layernorm(x)) + self.base_linear(self.base_activation(x))


class MLPSensorFusion(FastKANSensorFusion):
    """Same masked pooling/context/gate as FastKAN, with every KAN block replaced.

    Default trainable count 3,526 vs FastKAN's 3,511 (+0.43%). No KAN layers.
    """
    def __init__(self, statistics_path, encoder_hidden=12, context_hidden=37, residual_scale=0.1):
        nn.Module.__init__(self)
        self._init_statistics(statistics_path)
        self.use_context = True
        self.encoders = nn.ModuleList([ResidualMLPBlock(4, 12, encoder_hidden) for _ in SENSORS])
        self.context = ResidualMLPBlock(39, 12, context_hidden)
        self.gate = nn.Linear(24, 12)
        nn.init.zeros_(self.gate.bias)
        self.alpha = nn.Parameter(torch.tensor(float(residual_scale)))


class AttentionSensorFusion(FastKANSensorFusion):
    """MLP-encoded point queries attend to three masked sensor-summary tokens.

    No N x N matrix: attention weights have shape (B, heads, N, 3).
    Default trainable count 3,515 vs FastKAN's 3,511 (+0.11%).
    """
    def __init__(self, statistics_path, encoder_hidden=12, attention_heads=3,
                 feedforward_hidden=70, residual_scale=0.1):
        nn.Module.__init__(self)
        if attention_heads < 1 or 12 % attention_heads:
            raise ValueError('attention_heads must be a positive divisor of 12')
        if feedforward_hidden < 1:
            raise ValueError('feedforward_hidden must be positive')
        self._init_statistics(statistics_path)
        self.use_context = True
        self.encoders = nn.ModuleList([ResidualMLPBlock(4, 12, encoder_hidden) for _ in SENSORS])
        self.attention_norm = nn.LayerNorm(12)
        self.attention = nn.MultiheadAttention(12, attention_heads, dropout=0., batch_first=True)
        self.feedforward_norm = nn.LayerNorm(12)
        self.feedforward = nn.Sequential(nn.Linear(12, feedforward_hidden), nn.SiLU(),
                                         nn.Linear(feedforward_hidden, 12))
        self.gate = nn.Linear(24, 12)
        nn.init.zeros_(self.gate.bias)
        self.alpha = nn.Parameter(torch.tensor(float(residual_scale)))

    def _context_features(self, features, summaries, availability):
        tokens = torch.stack(summaries, dim=1)
        available = torch.cat(availability, dim=-1)
        any_available = available.any(dim=-1)
        # Softmax over all masked keys would be undefined. Temporarily expose a
        # zero dummy token for empty trees, then zero their entire context.
        safe_available = available.clone()
        safe_available[~any_available, 0] = True
        normalized_tokens = self.attention_norm(tokens)
        context, _ = self.attention(self.attention_norm(features), normalized_tokens,
                                    normalized_tokens, key_padding_mask=~safe_available,
                                    need_weights=False)
        context = context + self.feedforward(self.feedforward_norm(context))
        return context * any_available[:, None, None].to(context.dtype)
