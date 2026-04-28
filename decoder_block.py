# decoder_block.py
import jax.numpy as jnp
from flax import linen as nn
from config import config

class DecoderBlock(nn.Module):
    hidden_dim: int = config.hidden_dim
    num_heads: int = config.num_heads
    dropout_rate: float = config.dropout_rate

    def setup(self):
        self.attn = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.hidden_dim,
            dropout_rate=self.dropout_rate
        )
        self.ffn = nn.DenseGeneral(self.hidden_dim * 4)
        self.ffn_out = nn.DenseGeneral(self.hidden_dim)
        self.ln1 = nn.LayerNorm()
        self.ln2 = nn.LayerNorm()
        self.dropout = nn.Dropout(rate=self.dropout_rate)

    def __call__(self, x, mask=None, deterministic=True):
        # Pre-layer norm architecture
        attn_out = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), mask=mask, deterministic=deterministic)
        x = x + self.dropout(attn_out, deterministic=deterministic)

        ffn_out = self.ffn(self.ln2(x))
        ffn_out = nn.gelu(ffn_out)
        ffn_out = self.ffn_out(ffn_out)
        x = x + self.dropout(ffn_out, deterministic=deterministic)
        return x