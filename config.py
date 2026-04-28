# this is the config.py
#contains the model's configurations and it is configurable
from dataclasses import dataclass
from typing import List

@dataclass
class ModelConfig:
    vocab_size: int = 50257      # GPT-2 sized, adjust for your tokenizer
    hidden_dim: int = 768
    max_seq_len: int = 1024
    num_layers: int = 12
    num_heads: int = 12
    dropout_rate: float = 0.1
    learning_rate: float = 3e-4
    batch_size: int = 8
    num_epochs: int = 2
    warmup_steps: int = 500

config = ModelConfig()

