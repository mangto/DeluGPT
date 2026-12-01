"""
Decoder-only GPT with recent small-model training improvements.

Architecture choices (all from public 2024-2026 work, chosen for small-scale efficiency):
  - Pre-norm RMSNorm without learnable params           (nanochat / modded-nanogpt)
  - RoPE (base 100k), no learned position embeddings
  - QK-Norm (RMS-normalised queries and keys)            (Gemma3, OLMo2, IMU-1: -0.6% loss)
  - Per-head sigmoid output gate, 2*sigmoid(Wx)          (Gated attention, Qwen3-Next, IMU-1)
  - Value residual: every layer mixes in layer-1 values  (ResFormer / modded-nanogpt, IMU-1: -0.4%)
  - x0 skip: embedding re-injected into every layer with learnable per-layer scalars (nanochat)
  - ReLU^2 MLP (4x), no biases anywhere                  (Primer, modded-nanogpt, nanochat)
  - Untied input/output embeddings, zero-init output projections
  - Logit soft-capping (tanh, cap 15)                    (Gemma2, modded-nanogpt)
  - Chunked + recomputed cross-entropy so the 32k-vocab logits never sit in VRAM all at once
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.nn.attention import SDPBackend, sdpa_kernel

# Windows PyTorch wheels ship without FlashAttention. cuDNN's fused (flash-style) SDPA kernel is
# ~3x faster than the default mem-efficient kernel on Ampere, but is only picked when requested
# explicitly inside the (compiled) model.
SDPA_BACKENDS = [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
# cuDNN builds a new plan for every new sequence length, so token-by-token generation (length grows by
# one each step) runs at ~3 tok/s with it. Generation swaps to these instead (~37 tok/s on a 3070).
GEN_SDPA_BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


@dataclass
class GPTConfig:
    vocab_size: int = 32768
    seq_len: int = 2048
    n_layer: int = 16
    n_embd: int = 1024
    n_head: int = 8
    n_kv_head: int = 8
    mlp_ratio: int = 4
    rope_base: float = 100_000.0
    logit_softcap: float = 15.0
    qk_scale: float = 1.2  # multiplier on normalised q and k (nanochat)
    attn_gate: bool = True
    value_residual: bool = True
    grad_checkpoint: bool = False

    @classmethod
    def from_depth(cls, depth: int, **kw):
        """nanochat-style sizing: width = 64 * depth, head_dim = 128."""
        n_embd = depth * 64
        n_head = max(1, n_embd // 128)
        return cls(n_layer=depth, n_embd=n_embd, n_head=n_head, n_kv_head=n_head, **kw)

    def to_dict(self):
        return asdict(self)


def norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


def apply_rotary(x, cos, sin):
    # x: (B, T, H, D); cos/sin: (1, T, 1, D/2)
    d = x.size(-1) // 2
    x1, x2 = x[..., :d], x[..., d:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat((x1 * cos + x2 * sin, x2 * cos - x1 * sin), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig, layer_idx: int):
        super().__init__()
        self.n_head, self.n_kv_head = cfg.n_head, cfg.n_kv_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qk_scale = cfg.qk_scale
        d, hd = cfg.n_embd, self.head_dim
        self.c_q = nn.Linear(d, self.n_head * hd, bias=False)
        self.c_k = nn.Linear(d, self.n_kv_head * hd, bias=False)
        self.c_v = nn.Linear(d, self.n_kv_head * hd, bias=False)
        self.c_proj = nn.Linear(self.n_head * hd, d, bias=False)
        self.gate = nn.Linear(d, self.n_head, bias=False) if cfg.attn_gate else None
        # value residual mixing weights (layer 0 is the source, so it has none)
        self.use_vres = cfg.value_residual and layer_idx > 0
        if self.use_vres:
            self.v_lambdas = nn.Parameter(torch.tensor([0.5, 0.5]))

    def forward(self, x, v1, cos, sin):
        B, T, _ = x.shape
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)
        if v1 is None:
            v1 = v
        elif self.use_vres:
            v = self.v_lambdas[0] * v + self.v_lambdas[1] * v1.to(v.dtype)
        q = apply_rotary(norm(q), cos, sin) * self.qk_scale
        k = apply_rotary(norm(k), cos, sin) * self.qk_scale
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if self.n_kv_head != self.n_head:
            rep = self.n_head // self.n_kv_head
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        with sdpa_kernel(SDPA_BACKENDS, set_priority=True):
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2)  # (B, T, H, D)
        if self.gate is not None:
            g = 2.0 * torch.sigmoid(self.gate(x))  # (B, T, H); == 1 at init
            y = y * g.unsqueeze(-1).to(y.dtype)
        y = y.reshape(B, T, -1)
        return self.c_proj(y), v1


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = cfg.mlp_ratio * cfg.n_embd
        self.c_fc = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, cfg.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, layer_idx: int):
        super().__init__()
        self.attn = Attention(cfg, layer_idx)
        self.mlp = MLP(cfg)

    def forward(self, x, v1, cos, sin):
        y, v1 = self.attn(norm(x), v1, cos, sin)
        x = x + y
        x = x + self.mlp(norm(x))
        return x, v1


def _ce_chunk(h, w, y, softcap):
    logits = F.linear(h, w).float()
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    return F.cross_entropy(logits, y, reduction="sum", ignore_index=-1)


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        L = cfg.n_layer
        frac = torch.arange(L) / max(1, L - 1)
        self.resid_lambdas = nn.Parameter(1.15 - 0.10 * frac)
        self.x0_lambdas = nn.Parameter(0.20 - 0.15 * frac)
        cos, sin = self._rope(cfg.seq_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.init_weights()

    def _rope(self, T):
        hd = self.cfg.n_embd // self.cfg.n_head
        inv = 1.0 / (self.cfg.rope_base ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        t = torch.arange(T, dtype=torch.float32)
        f = torch.outer(t, inv)
        return f.cos()[None, :, None, :], f.sin()[None, :, None, :]

    @torch.no_grad()
    def init_weights(self):
        d = self.cfg.n_embd
        bound = math.sqrt(3.0) / math.sqrt(d)  # uniform with std 1/sqrt(d)
        nn.init.normal_(self.wte.weight, std=1.0)
        nn.init.normal_(self.lm_head.weight, std=0.001)
        for b in self.blocks:
            for lin in (b.attn.c_q, b.attn.c_k, b.attn.c_v):
                nn.init.uniform_(lin.weight, -bound, bound)
            nn.init.uniform_(b.mlp.c_fc.weight, -0.4 * bound, 0.4 * bound)
            nn.init.zeros_(b.attn.c_proj.weight)
            nn.init.zeros_(b.mlp.c_proj.weight)
            if b.attn.gate is not None:
                nn.init.zeros_(b.attn.gate.weight)

    def num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wte.weight.numel()
        return n

    def flops_per_token(self):
        """Training FLOPs/token: 6 * matmul params + attention."""
        n = self.num_params(non_embedding=True)
        c = self.cfg
        return 6 * n + 12 * c.n_layer * c.n_embd * c.seq_len // 2  # causal => ~half

    def hidden(self, idx):
        T = idx.size(1)
        cos, sin = self.cos[:, :T], self.sin[:, :T]
        x = norm(self.wte(idx))
        x0, v1 = x, None
        for i, block in enumerate(self.blocks):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            if self.cfg.grad_checkpoint and self.training:
                x, v1 = checkpoint(block, x, v1, cos, sin, use_reentrant=False)
            else:
                x, v1 = block(x, v1, cos, sin)
        return norm(x)

    def forward(self, idx, targets=None, loss_chunk=4096):
        h = self.hidden(idx)
        if targets is None:
            logits = F.linear(h[:, -1:], self.lm_head.weight).float()
            sc = self.cfg.logit_softcap
            return sc * torch.tanh(logits / sc) if sc else logits
        h = h.reshape(-1, h.size(-1))
        y = targets.reshape(-1)
        total = h.new_zeros((), dtype=torch.float32)
        for i in range(0, h.size(0), loss_chunk):
            chunk_args = (h[i:i + loss_chunk], self.lm_head.weight, y[i:i + loss_chunk], self.cfg.logit_softcap)
            if getattr(self, "ce_checkpoint", True):
                total = total + checkpoint(_ce_chunk, *chunk_args, use_reentrant=False)
            else:
                total = total + _ce_chunk(*chunk_args)
        return total / (y != -1).sum().clamp(min=1)

    @torch.no_grad()
    def generate_stream(self, idx, max_new_tokens, temperature=0.8, top_k=50, stop_ids=()):
        """Yield new token ids one at a time (batch size 1). Recomputes the full context each step;
        used for the training-time samples. gpt/infer.py FastGenerator is ~5x faster for interactive use."""
        saved = SDPA_BACKENDS[:]
        SDPA_BACKENDS[:] = GEN_SDPA_BACKENDS  # in place: restored below, so training is unaffected
        try:
            for _ in range(max_new_tokens):
                ctx = idx[:, -self.cfg.seq_len:]
                logits = self(ctx)[:, -1, :].float()
                if temperature <= 0:
                    nxt = logits.argmax(-1, keepdim=True)
                else:
                    logits = logits / temperature
                    if top_k:
                        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                        logits[logits < v[:, [-1]]] = -float("inf")
                    nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
                idx = torch.cat([idx, nxt], dim=1)
                t = nxt.item()
                yield t
                if t in stop_ids:
                    return
        finally:
            SDPA_BACKENDS[:] = saved

    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=50, stop_ids=()):
        """Same as generate_stream but returns the prompt plus all new tokens at once."""
        new = list(self.generate_stream(idx, max_new_tokens, temperature, top_k, stop_ids))
        return torch.cat([idx, torch.tensor([new], dtype=idx.dtype, device=idx.device)], dim=1)
