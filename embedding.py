# embedding.py
import jax.numpy as jnp
from flax import linen as nn
from config import config

class EmbeddingModule(nn.Module):
    vocab_size: int = config.vocab_size
    hidden_dim: int = config.hidden_dim
    max_seq_len: int = config.max_seq_len

    def setup(self):
        self.token_embed = nn.Embed(self.vocab_size, self.hidden_dim)
        self.pos_embed = nn.Embed(self.max_seq_len, self.hidden_dim)

    def __call__(self, token_ids):
        seq_len = token_ids.shape[-1]
        positions = jnp.arange(seq_len)
        return self.token_embed(token_ids) + self.pos_embed(positions)