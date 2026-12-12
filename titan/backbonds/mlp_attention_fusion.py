"""Parameter-matched MLP and sensor-summary attention alternatives to FastKAN."""
import torch
from torch import nn

from .fastkan_fusion import FastKANSensorFusion
from utils.local_fusion_data import SENSORS, N_ATTRIBUTES, LEARNED_WIDTH


class ResidualMLPBlock(nn.Module):
    """Replace the KAN RBF branch with an MLP; retain LayerNorm and the SiLU base."""
    def __init__(self, input_dim, output_dim, hidden_dim):
        super().__init__()
        if hidden_dim < 1:
            raise ValueError('MLP hidden width must be positive')
        # As in FastKANLayer: no LayerNorm for a single (already standardized) input channel.
        self.layernorm = nn.LayerNorm(input_dim) if input_dim > 1 else nn.Identity()
        self.mlp = nn.Sequential(nn.Linear(input_dim, hidden_dim, bias=False), nn.SiLU(),
                                 nn.Linear(hidden_dim, output_dim, bias=False))
        self.base_linear = nn.Linear(input_dim, output_dim)
        self.base_activation = nn.SiLU()

    def forward(self, x):
        return self.mlp(self.layernorm(x)) + self.base_linear(self.base_activation(x))


class MLPSensorFusion(FastKANSensorFusion):
    """Same masked pooling/context/gate as FastKAN, with every KAN block replaced.

    Titan default trainable count 283, equal to FastKAN's 283. No KAN layers.
    """
    def __init__(self, statistics_path, encoder_hidden=5, context_hidden=8, residual_scale=0.1):
        nn.Module.__init__(self)
        self._init_statistics(statistics_path)
        self.use_context = True
        W = LEARNED_WIDTH
        self.encoders = nn.ModuleList([ResidualMLPBlock(N_ATTRIBUTES, W, encoder_hidden) for _ in SENSORS])
        self.context = ResidualMLPBlock(len(SENSORS) * W + len(SENSORS), W, context_hidden)
        self.gate = nn.Linear(2 * W, W)
        nn.init.zeros_(self.gate.bias)
        self.alpha = nn.Parameter(torch.tensor(float(residual_scale)))


class AttentionSensorFusion(FastKANSensorFusion):
    """MLP-encoded point queries attend to three masked sensor-summary tokens.

    No N x N matrix: attention weights have shape (B, heads, N, 3).
    Titan default trainable count 282 vs FastKAN's 283 (-0.4%).
    """
    def __init__(self, statistics_path, encoder_hidden=5, attention_heads=3,
                 feedforward_hidden=17, residual_scale=0.1):
        nn.Module.__init__(self)
        W = LEARNED_WIDTH
        if attention_heads < 1 or W % attention_heads:
            raise ValueError(f'attention_heads must be a positive divisor of {W}')
        if feedforward_hidden < 1:
            raise ValueError('feedforward_hidden must be positive')
        self._init_statistics(statistics_path)
        self.use_context = True
        self.encoders = nn.ModuleList([ResidualMLPBlock(N_ATTRIBUTES, W, encoder_hidden) for _ in SENSORS])
        self.attention_norm = nn.LayerNorm(W)
        self.attention = nn.MultiheadAttention(W, attention_heads, dropout=0., batch_first=True)
        self.feedforward_norm = nn.LayerNorm(W)
        self.feedforward = nn.Sequential(nn.Linear(W, feedforward_hidden), nn.SiLU(),
                                         nn.Linear(feedforward_hidden, W))
        self.gate = nn.Linear(2 * W, W)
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
