from ray import serve
import jax, jax.numpy as jnp
from training.jax.model import TinyDecoderLM

@serve.deployment(route_prefix="/jax")
class JaxWorker:
    def __init__(self, vocab=32000, dim=768):
        self.model = TinyDecoderLM(vocab, dim)
        self.params = self.model.init(jax.random.PRNGKey(0), jnp.zeros((1,4), dtype=jnp.int32))["params"]

    async def __call__(self, request):
        data = await request.json()
        x = jnp.array([data.get("tokens", [1,2,3])], dtype=jnp.int32)
        logits = self.model.apply({"params": self.params}, x)[:,-1,:]
        probs = jax.nn.softmax(logits, axis=-1)[0]
        topk = jax.lax.top_k(probs, 5)
        return {"top_indices": list(map(int, topk[1])), "top_probs": list(map(float, topk[0]))}
