import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.eps = eps
    def forward(self, x):
        return self.scale * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

def rope(q, k, base=10000.0):
    # minimal RoPE for demo
    dim = q.shape[-1]
    half = dim // 2
    freq = torch.exp(-torch.arange(0, half, device=q.device) * math.log(base) / half)
    pos = torch.arange(q.shape[-2], device=q.device).float()
    angles = torch.einsum("n,d->nd", pos, freq)
    cos, sin = torch.cos(angles), torch.sin(angles)
    def apply(x):
        x1, x2 = x[..., :half], x[..., half:]
        x_rot = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
        return x_rot
    return apply(q), apply(k)

class MHA(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.nh = n_heads
        self.dk = dim // n_heads
        self.qkv = nn.Linear(dim, 3*dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, mask=None):
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.nh, self.dk).permute(2,0,3,1,4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, N, Dh]
        q, k = rope(q, k)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk)
        if mask is not None:
            att = att.masked_fill(mask==0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1,2).contiguous().view(B, N, D)
        return self.out(y)

class MLP(nn.Module):
    def __init__(self, dim, hidden_mult=4):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_mult*dim, bias=False)
        self.fc2 = nn.Linear(hidden_mult*dim, dim, bias=False)
    def forward(self, x):
        return self.fc2(F.silu(self.fc1(x)))

class DecoderBlock(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = MHA(dim, n_heads)
        self.norm2 = RMSNorm(dim)
        self.mlp = MLP(dim)
    def forward(self, x, mask=None):
        x = x + self.attn(self.norm1(x), mask)
        x = x + self.mlp(self.norm2(x))
        return x

class TinyDecoderLM(nn.Module):
    def __init__(self, vocab_size=32000, dim=768, n_layers=6, n_heads=12):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([DecoderBlock(dim, n_heads) for _ in range(n_layers)])
        self.norm = RMSNorm(dim)
        self.lm = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, idx):
        B, N = idx.shape
        x = self.tok(idx)
        mask = torch.tril(torch.ones(N, N, device=idx.device)).unsqueeze(0).unsqueeze(0)
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.norm(x)
        return self.lm(x)
