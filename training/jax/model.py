from typing import Any
import jax
import jax.numpy as jnp
import flax.linen as nn

class RMSNorm(nn.Module):
    eps: float = 1e-6
    @nn.compact
    def __call__(self, x):
        scale = self.param("scale", nn.initializers.ones, (x.shape[-1],))
        return scale * x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + self.eps)

def rope(q, k, base=10000.0):
    d = q.shape[-1]
    half = d // 2
    freq = jnp.exp(-(jnp.arange(half) * jnp.log(base) / half))
    pos = jnp.arange(q.shape[-2], dtype=jnp.float32)
    angles = pos[:, None] * freq[None, :]
    cos, sin = jnp.cos(angles), jnp.sin(angles)
    def apply(x):
        x1, x2 = x[..., :half], x[..., half:]
        xr = jnp.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
        return xr.reshape(x.shape)
    return apply(q), apply(k)

class MHA(nn.Module):
    dim: int
    n_heads: int
    @nn.compact
    def __call__(self, x, mask):
        B, N, D = x.shape
        qkv = nn.Dense(3*D, use_bias=False)(x)
        qkv = qkv.reshape(B, N, 3, self.n_heads, D//self.n_heads).transpose(2,0,3,1,4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = rope(q, k)
        att = jnp.einsum("bhnd,bhmd->bhnm", q, k) / jnp.sqrt(D//self.n_heads)
        att = jnp.where(mask==0, -1e9, att)
        att = nn.softmax(att, axis=-1)
        y = jnp.einsum("bhnm,bhmd->bhnd", att, v).transpose(0,2,1,3).reshape(B,N,D)
        return nn.Dense(D, use_bias=False)(y)

class MLP(nn.Module):
    dim: int
    mult: int = 4
    @nn.compact
    def __call__(self, x):
        return nn.Dense(self.dim, use_bias=False)(nn.silu(nn.Dense(self.mult*self.dim, use_bias=False)(x)))

class DecoderBlock(nn.Module):
    dim: int
    n_heads: int
    @nn.compact
    def __call__(self, x, mask):
        x = x + MHA(self.dim, self.n_heads)(RMSNorm()(x), mask)
        x = x + MLP(self.dim)(RMSNorm()(x))
        return x

class TinyDecoderLM(nn.Module):
    vocab: int = 32000
    dim: int = 768
    n_layers: int = 6
    n_heads: int = 12
    @nn.compact
    def __call__(self, idx):
        B, N = idx.shape
        x = nn.Embed(self.vocab, self.dim)(idx)
        mask = jnp.tril(jnp.ones((N, N), dtype=jnp.int32))[None, None, :, :]
        for _ in range(self.n_layers):
            x = DecoderBlock(self.dim, self.n_heads)(x, mask)
        x = RMSNorm()(x)
        return nn.Dense(self.vocab, use_bias=False)(x)
