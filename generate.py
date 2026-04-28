# generate.py
import jax
import jax.numpy as jnp
from config import config
from model import DecoderOnlyLM
from tokenizer import SimpleTokenizer  # or HFTokenizer
from utils import sample_next_token

def generate(model, params, tokenizer, prompt, max_new_tokens=50, temperature=0.8, top_k=50):
    input_ids = jnp.array([tokenizer.encode(prompt)])
    key = jax.random.PRNGKey(0)
    for _ in range(max_new_tokens):
        logits = model.apply({'params': params}, input_ids, deterministic=True)
        next_logits = logits[0, -1, :]   # last position
        key, subkey = jax.random.split(key)
        next_token = sample_next_token(next_logits, subkey, temperature, top_k)
        input_ids = jnp.concatenate([input_ids, next_token[None, None]], axis=1)
    return tokenizer.decode(input_ids[0].tolist())

if __name__ == "__main__":
    # Load trained params (in practice, load from saved file)
    from train import model, state  # quick demo: use in-memory state from training
    tokenizer = SimpleTokenizer()   # need same vocab as training
    prompt = "Q: What is the purpose of AI?"
    output = generate(model, state.params, tokenizer, prompt)
    print(output)