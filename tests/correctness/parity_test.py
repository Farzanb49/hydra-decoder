# Minimal smoke parity: ensure both stacks run and produce finite logits for same input
import torch, jax, jax.numpy as jnp, numpy as np
from training.torch.model import TinyDecoderLM as TorchLM
from training.jax.model import TinyDecoderLM as JaxLM

def main():
    vocab=100; dim=64; N=64
    x_t = torch.randint(0, vocab, (1,N))
    torch_logits = TorchLM(vocab, dim, n_layers=2, n_heads=4)(x_t).detach().numpy()
    x_j = jnp.array(x_t.numpy(), dtype=jnp.int32)
    jax_logits = JaxLM(vocab, dim, n_layers=2, n_heads=4).apply({"params": JaxLM(vocab, dim, 2, 4).init(jax.random.PRNGKey(0), x_j)["params"]}, x_j)
    assert np.isfinite(torch_logits).all() and np.isfinite(np.array(jax_logits)).all()
    print("parity smoke OK")

if __name__ == "__main__":
    main()
