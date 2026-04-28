# output_head.py
from flax import linen as nn
from config import config  # you can remove if not used, but we'll keep for fallback

class OutputHead(nn.Module):
    hidden_dim: int
    vocab_size: int

    def setup(self):
        # Define the dense layer once during setup
        self.dense = nn.Dense(self.vocab_size, use_bias=False)

    def __call__(self, x):
        return self.dense(x)