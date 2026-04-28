# utils.py
import jax
import jax.numpy as jnp
import optax

def create_causal_mask(seq_len: int):
    # shape: (1, 1, seq_len, seq_len) broadcastable over batch/heads
    return jnp.tril(jnp.ones((1, 1, seq_len, seq_len)))

def compute_loss(logits, targets):
    # Next token prediction loss
    shift_logits = logits[:, :-1, :]       # [batch, seq_len-1, vocab]
    shift_targets = targets[:, 1:]         # [batch, seq_len-1]
    loss = optax.softmax_cross_entropy_with_integer_labels(shift_logits, shift_targets)
    return jnp.mean(loss)

def sample_next_token(logits, key, temperature=1.0, top_k=None):
    logits = logits / temperature
    if top_k is not None:
        # Keep only top-k logits
        top_k_logits, top_k_indices = jax.lax.top_k(logits, top_k)
        # Set all other logits to -inf
        min_topk = jnp.min(top_k_logits, axis=-1, keepdims=True)
        logits = jnp.where(logits >= min_topk, logits, -jnp.inf)
    probs = jax.nn.softmax(logits)
    next_token = jax.random.categorical(key, probs)
    return next_token