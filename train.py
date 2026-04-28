# train.py
import argparse
import pickle
import time
import yaml
import jax
import jax.numpy as jnp
import optax
from flax.training import train_state
from torch.utils.data import DataLoader, Dataset
import numpy as np

from model import DecoderOnlyLM
from utils import compute_loss
from tokenizer import SimpleTokenizer

# ---------------- Dataset -----------------
class TextDataset(Dataset):
    def __init__(self, text, tokenizer, seq_len):
        tokens = tokenizer.encode(text)
        self.data = [tokens[i:i+seq_len] for i in range(0, len(tokens)-seq_len, seq_len)]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return np.array(self.data[idx], dtype=np.int32)

# ---------------- Training Step (with RNG) ------------
@jax.jit
def train_step(state, batch, dropout_rng):
    def loss_fn(params):
        logits = state.apply_fn({'params': params}, batch, 
                                deterministic=False, 
                                rngs={'dropout': dropout_rng})
        loss = compute_loss(logits, batch)
        return loss
    grad_fn = jax.value_and_grad(loss_fn)
    loss, grads = grad_fn(state.params)
    new_state = state.apply_gradients(grads=grads)
    return new_state, loss

# ---------------- Main ---------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True, help='Path to raw text file for training')
    parser.add_argument('--checkpoint', type=str, required=True, help='Output path for model checkpoint')
    parser.add_argument('--log_interval', type=int, default=10, help='Print batch loss every N batches')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()

    # Load hyperparameters from params.yaml
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)
    
    training_cfg = params["training"]
    model_cfg = params["model"]
    
    learning_rate = training_cfg["learning_rate"]
    batch_size = training_cfg["batch_size"]
    num_epochs = training_cfg["num_epochs"]
    
    hidden_dim = model_cfg["hidden_dim"]
    num_layers = model_cfg["num_layers"]
    num_heads = model_cfg["num_heads"]
    max_seq_len = model_cfg["max_seq_len"]
    dropout_rate = model_cfg["dropout_rate"]

    # Load training text from file
    with open(args.data, 'r') as f:
        sample_text = f.read()
    print(f"Loaded {len(sample_text)} characters from {args.data}")

    # Build tokenizer from the training text (character-level)
    tokenizer = SimpleTokenizer(sample_text)
    vocab_size = tokenizer.vocab_size
    print(f"Vocabulary size: {vocab_size}")

    # Create model with dynamic vocab size
    model = DecoderOnlyLM(
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        max_seq_len=max_seq_len,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout_rate=dropout_rate
    )
    
    # Initialize parameters
    dummy_input = jnp.ones((batch_size, max_seq_len), dtype=jnp.int32)
    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    params_init = model.init(init_rng, dummy_input, deterministic=True)['params']

    # Learning rate schedule (cosine decay)
    total_steps = num_epochs * (len(sample_text) // (max_seq_len * batch_size) + 1)
    lr_schedule = optax.cosine_decay_schedule(learning_rate, total_steps)
    tx = optax.adamw(lr_schedule)
    
    state = train_state.TrainState.create(apply_fn=model.apply, params=params_init, tx=tx)

    # Dataset and dataloader
    dataset = TextDataset(sample_text, tokenizer, max_seq_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    num_batches_total = len(dataloader)
    print(f"Total batches per epoch: {num_batches_total}")

    # Training loop with detailed logging
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches_processed = 0
        start_time = time.time()
        epoch_rng = rng  # use the same rng for the epoch? better to split per batch
        
        for batch_idx, batch in enumerate(dataloader):
            batch = jnp.array(batch)
            # Split a new dropout key for each batch
            epoch_rng, dropout_rng = jax.random.split(epoch_rng)
            state, loss = train_step(state, batch, dropout_rng)
            loss_val = loss.item()
            epoch_loss += loss_val
            num_batches_processed += 1
            
            if batch_idx % args.log_interval == 0:
                current_lr = lr_schedule(state.step)
                print(f"  Epoch {epoch:2d} | Batch {batch_idx:4d}/{num_batches_total:4d} | Loss: {loss_val:.4f} | LR: {current_lr:.6f}")
        
        avg_loss = epoch_loss / num_batches_processed
        elapsed = time.time() - start_time
        print(f"✅ Epoch {epoch} completed in {elapsed:.2f}s | Average loss: {avg_loss:.6f}\n")
        rng = epoch_rng  # update main rng for next epoch

    # Save trained model parameters (state) to checkpoint path
    with open(args.checkpoint, "wb") as f:
        pickle.dump(state.params, f)
    print(f"Model checkpoint saved to {args.checkpoint}")

if __name__ == "__main__":
    main()