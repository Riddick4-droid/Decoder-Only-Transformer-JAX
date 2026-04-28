# decoder_stack.py
from flax import linen as nn
from config import config
from decoder_block import DecoderBlock

class DecoderStack(nn.Module):
    num_layers: int = config.num_layers
    hidden_dim: int = config.hidden_dim
    num_heads: int = config.num_heads
    dropout_rate: float = config.dropout_rate

    def setup(self):
        self.layers = [DecoderBlock(self.hidden_dim, self.num_heads, self.dropout_rate) for _ in range(self.num_layers)]
        self.ln_final = nn.LayerNorm()

    def __call__(self, x, mask=None, deterministic=True):
        for layer in self.layers:
            x = layer(x, mask, deterministic)
        return self.ln_final(x)