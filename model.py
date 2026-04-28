# model.py
import jax.numpy as jnp
from flax import linen as nn
from config import config
from embedding import EmbeddingModule
from decoder_stack import DecoderStack
from output_head import OutputHead
from utils import create_causal_mask

class DecoderOnlyLM(nn.Module):
    vocab_size: int = config.vocab_size
    hidden_dim: int = config.hidden_dim
    max_seq_len: int = config.max_seq_len
    num_layers: int = config.num_layers
    num_heads: int = config.num_heads
    dropout_rate: float = config.dropout_rate

    def setup(self):
        self.embed = EmbeddingModule(self.vocab_size, 
                                     self.hidden_dim, 
                                     self.max_seq_len)
        self.decoder_stack = DecoderStack(self.num_layers, 
                                          self.hidden_dim, 
                                          self.num_heads, 
                                          self.dropout_rate)
        self.output_head = OutputHead(self.hidden_dim, 
                                      self.vocab_size)

    def __call__(self, token_ids, deterministic=True):
        seq_len = token_ids.shape[1]
        x = self.embed(token_ids)
        mask = create_causal_mask(seq_len)
        x = self.decoder_stack(x, mask, deterministic)
        logits = self.output_head(x)
        return logits