import argparse, jax, jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState
import optax, os
from .model import TinyDecoderLM

def loss_fn(params, apply_fn, batch, vocab):
    logits = apply_fn({"params": params}, batch)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits[:, :-1, :], batch[:, 1:]).mean()
    return loss

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--model-dim", type=int, default=768)
    ap.add_argument("--vocab", type=int, default=32000)
    args = ap.parse_args()

    key = jax.random.PRNGKey(0)
    model = TinyDecoderLM(vocab=args.vocab, dim=args.model_dim)
    dummy = jnp.zeros((2, args.seq_len), dtype=jnp.int32)
    params = model.init(key, dummy)["params"]
    tx = optax.adamw(3e-4)
    state = TrainState.create(apply_fn=model.apply, params=params, tx=tx)

    @jax.jit
    def step(state, batch):
        loss, grads = jax.value_and_grad(loss_fn)(state.params, state.apply_fn, batch, args.vocab)
        state = state.apply_gradients(grads=grads)
        return state, loss

    for i in range(args.steps):
        batch = jax.random.randint(key, (2, args.seq-len), 0, args.vocab, dtype=jnp.int32)  # type: ignore
        state, loss = step(state, batch)
        print(f"step {i} loss {float(loss):.4f}")

    os.makedirs("out", exist_ok=True)
    # Save params as numpy .npz for parity tests
    flat = jax.tree_util.tree_map(lambda x: np.array(x), state.params)
    np.savez("out/jax_ckpt", **{k: v for k, v in flat.items() if isinstance(v, np.ndarray)})

if __name__ == "__main__":
    main()
