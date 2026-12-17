"""V3_1 Transformer. Keep the two encoders and the decoder's own self-attention."""
import math
from typing import Type

import torch
from torch import nn, Tensor
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)  # [T, M]
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # [T, 1]
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))  # [M//2]

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):  # x: [B, T, M]
        x = x + self.pe[:, :x.size(1), :]
        return x


class MLPBlock(nn.Module):
    def __init__(
            self,
            embedding_dim: int,
            mlp_dim: int,
            act: Type[nn.Module] = nn.ReLU, out=False, out_dim=1
    ) -> None:
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        if out:
            self.lin2 = nn.Linear(mlp_dim, out_dim)
        else:
            self.lin2 = nn.Linear(mlp_dim, embedding_dim)
        self.act = act(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(self.act(self.lin1(x)))


class Attention(nn.Module):
    """
    An attention layer that allows for downscaling the size of the embedding
    after projection to queries, keys, and values.
    """

    def __init__(
            self,
            embedding_dim: int,
            num_heads: int,
            downsample_rate: int = 1,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.internal_dim = embedding_dim // downsample_rate
        self.num_heads = num_heads
        if self.internal_dim < 1 or num_heads < 1 or self.internal_dim % num_heads:
            raise ValueError("num_heads must divide the attention projection dimension")
        self.norm_q = nn.LayerNorm(embedding_dim)
        self.norm_k = nn.LayerNorm(embedding_dim)
        self.norm_v = nn.LayerNorm(embedding_dim)
        self.q_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.k_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.v_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.out_proj = nn.Linear(self.internal_dim, embedding_dim)
        self.pos = PositionalEncoding(embedding_dim)

    def _separate_heads(self, x: Tensor, num_heads: int) -> Tensor:
        b, n, c = x.shape
        x = x.reshape(b, n, num_heads, c // num_heads)
        return x.transpose(1, 2)  # B x N_heads x N_tokens x C_per_head

    def _recombine_heads(self, x: Tensor) -> Tensor:
        b, n_heads, n_tokens, c_per_head = x.shape
        x = x.transpose(1, 2)
        return x.reshape(b, n_tokens, n_heads * c_per_head)  # B x N_tokens x C

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        # Input projections

        q = self.norm_q(q)
        k = self.norm_k(k)
        v = self.norm_v(v)

        q = self.pos(q)
        k = self.pos(k)

        q = self.q_proj(q)
        k = self.k_proj(k)

        v = self.v_proj(v)

        # Separate into heads
        q = self._separate_heads(q, self.num_heads)
        k = self._separate_heads(k, self.num_heads)
        v = self._separate_heads(v, self.num_heads)

        # Attention
        _, _, _, c_per_head = q.shape
        attn = q @ k.permute(0, 1, 3, 2)  # B x N_heads x N_tokens x N_tokens
        attn = attn / math.sqrt(c_per_head)
        attn = torch.softmax(attn, dim=-1)

        # Get output
        out = attn @ v
        out = self._recombine_heads(out)
        out = self.out_proj(out)

        return out


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, k, v):
        new_x = self.attention(x, k, v)
        x = x + self.dropout(new_x)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x + y)


class Encoder(nn.Module):
    def __init__(self, attn_layers, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x):
        for attn_layer in self.attn_layers:
            x = attn_layer(x, x, x)

        if self.norm is not None:
            x = self.norm(x)

        return x


class DecoderLayer(nn.Module):
    def __init__(self, self_attention, cross_attention, d_model, d_ff=None,
                 dropout=0.1, activation="relu"):
        super(DecoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, cross):
        x = x + self.dropout(self.self_attention(x, x, x))
        x = self.norm1(x)

        x = x + self.dropout(self.cross_attention(
            x, cross, cross
        ))

        y = x = self.norm2(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)


class Decoder(nn.Module):
    def __init__(self, layers, norm_layer=None, projection=None):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection

    def forward(self, x, cross):
        for layer in self.layers:
            x = layer(x, cross)

        if self.norm is not None:
            x = self.norm(x)

        if self.projection is not None:
            x = self.projection(x)
        return x


class StateIncrementTransformer(nn.Module):
    def __init__(self, cfg, system):
        super().__init__()
        m, d = system.m, cfg.embedding_dim
        if d % 2 or not 1 <= cfg.seq_len <= 5000:
            raise ValueError("Use an even embedding_dim and history_length in [1, 5000]")

        # The original constructor replaced two convolution embeddings with
        # Linear layers. Reproduce their RNG consumption for same-seed runs.
        for channels in (cfg.seq_len, m):
            conv = nn.Conv1d(channels, d, min(3, channels), bias=False)
            nn.init.kaiming_normal_(conv.weight, mode="fan_in", nonlinearity="leaky_relu")

        def attention():
            return Attention(d, cfg.num_heads, cfg.downsample_rate)

        def encoder():
            return Encoder([
                EncoderLayer(attention(), d, d, cfg.dropout)
                for _ in range(cfg.layers_num)
            ], nn.LayerNorm(d))

        self.history_self_attn = encoder()
        self.current_self_attn = encoder()
        self.history_cross_attn = Decoder([
            DecoderLayer(attention(), attention(), d, d, cfg.dropout)
            for _ in range(cfg.layers_num)
        ], nn.LayerNorm(d))
        self.history_token_emb = nn.Linear(m, d)
        self.current_token_emb = nn.Linear(m, d)
        self.projection = MLPBlock(d, d, out=True, out_dim=m)

    def forward(self, history, current):
        history = F.normalize(history, dim=1).transpose(1, 2)
        current = F.normalize(current, dim=1).transpose(1, 2)
        memory = self.history_self_attn(self.history_token_emb(history))
        query = self.current_self_attn(self.current_token_emb(current))
        return self.projection(self.history_cross_attn(query, memory)).transpose(1, 2)
