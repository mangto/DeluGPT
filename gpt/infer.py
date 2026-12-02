"""
Fast token-by-token generation for one prompt: KV cache + (on the GPU) a CUDA graph for the decode step.

Plain generation (GPT.generate_stream) recomputes the whole context for every token and launches ~700
small kernels per token. On a 3070 the GPU finishes them in ~4ms, but launching them from Python takes
~25ms, so the GPU sits idle and the CPU is the bottleneck. Here:
  * the KV cache keeps keys/values of earlier tokens, so each step only processes the newest token;
  * the decode step is recorded once as a CUDA graph and replayed with a single launch per token.

This mirrors GPT.hidden / Attention.forward exactly (value residual, gates, x0 mixing, soft-cap) and only
reads the model's weights; training code is untouched.
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel

from .model import GEN_SDPA_BACKENDS, GPT, apply_rotary, norm


class FastGenerator:
    def __init__(self, model: GPT, use_cuda_graph=None):
        self.m = model.eval()
        p = model.lm_head.weight
        self.dev, self.dtype = p.device, p.dtype
        c = model.cfg
        self.L = c.seq_len
        self.H, self.D = c.n_kv_head, c.n_embd // c.n_head
        self.k = [torch.zeros(1, self.H, self.L, self.D, dtype=self.dtype, device=self.dev) for _ in range(c.n_layer)]
        self.v = [torch.zeros_like(t) for t in self.k]
        self.positions = torch.arange(self.L, device=self.dev)
        self.graph = None
        if use_cuda_graph is None:
            use_cuda_graph = self.dev.type == "cuda"
        if use_cuda_graph:
            self._capture()
        # tokens whose keys/values sit in the cache at positions 0..len-1. A new prompt that starts with
        # them (the next chat turn, or the same reply continuing after a calculator result) only needs
        # its new tokens prefilled.
        self.cached = []

    # ------------------------------------------------------------------ model math with a KV cache
    def _attn(self, a, x, v1, cos, sin, li, pos, mask):
        B, T, _ = x.shape
        q = a.c_q(x).view(B, T, a.n_head, a.head_dim)
        k = a.c_k(x).view(B, T, a.n_kv_head, a.head_dim)
        v = a.c_v(x).view(B, T, a.n_kv_head, a.head_dim)
        if v1 is None:
            v1 = v
        elif a.use_vres:
            v = a.v_lambdas[0] * v + a.v_lambdas[1] * v1.to(v.dtype)
        q = apply_rotary(norm(q), cos, sin) * a.qk_scale
        k = apply_rotary(norm(k), cos, sin) * a.qk_scale
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        self.k[li].index_copy_(2, pos, k)
        self.v[li].index_copy_(2, pos, v)
        kk, vv = self.k[li], self.v[li]
        if a.n_kv_head != a.n_head:
            rep = a.n_head // a.n_kv_head
            kk, vv = kk.repeat_interleave(rep, dim=1), vv.repeat_interleave(rep, dim=1)
        with sdpa_kernel(GEN_SDPA_BACKENDS):
            y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask)
        y = y.transpose(1, 2)
        if a.gate is not None:
            y = y * (2.0 * torch.sigmoid(a.gate(x))).unsqueeze(-1).to(y.dtype)
        return a.c_proj(y.reshape(B, T, -1)), v1

    def _step(self, idx, pos):
        """idx (1, T) tokens sitting at positions pos (T,). Returns last-position logits (1, vocab)."""
        m = self.m
        cos, sin = m.cos.index_select(1, pos), m.sin.index_select(1, pos)
        mask = self.positions[None, :] <= pos[:, None]  # (T, L): each token sees the cache up to itself
        x = norm(m.wte(idx))
        x0, v1 = x, None
        for i, b in enumerate(m.blocks):
            x = m.resid_lambdas[i] * x + m.x0_lambdas[i] * x0
            y, v1 = self._attn(b.attn, norm(x), v1, cos, sin, i, pos, mask)
            x = x + y
            x = x + b.mlp(norm(x))
        logits = F.linear(norm(x[:, -1]), m.lm_head.weight).float()
        sc = m.cfg.logit_softcap
        return sc * torch.tanh(logits / sc) if sc else logits

    # ------------------------------------------------------------------ CUDA graph for 1-token steps
    def _capture(self):
        self.g_tok = torch.zeros(1, 1, dtype=torch.long, device=self.dev)
        self.g_pos = torch.zeros(1, dtype=torch.long, device=self.dev)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.autocast("cuda", enabled=False), torch.cuda.stream(s):
            for _ in range(3):  # warm-up (writes junk at position 0, which the prompt overwrites later)
                self._step(self.g_tok, self.g_pos)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.autocast("cuda", enabled=False), torch.cuda.graph(self.graph):
            self.g_out = self._step(self.g_tok, self.g_pos)

    def _decode(self, tok, p):
        if self.graph is not None:
            self.g_tok.copy_(tok.view(1, 1))
            self.g_pos.fill_(p)
            self.graph.replay()
            return self.g_out
        return self._step(tok.view(1, 1), self.positions[p:p + 1])

    # ------------------------------------------------------------------ public
    @torch.no_grad()
    def stream(self, prompt_ids, max_new_tokens, temperature=0.8, top_k=50, stop_ids=(), top_p=1.0,
               repetition_penalty=1.0, no_repeat_ngram=0, penalty_window=512, exempt=None):
        """Yield new token ids one at a time.

        Anti-repetition (applied to prompt + generated text):
          repetition_penalty  >1 lowers the score of tokens used in the last `penalty_window` tokens
                              (CTRL-style: positive logits divided, negative multiplied)
          no_repeat_ngram     n>0 forbids any n-token sequence from appearing twice
          exempt              token ids never penalised or banned (digits, spaces, punctuation), so
                              numbers and formatting are not distorted; see exempt_token_ids()
        """
        ids = list(prompt_ids)[-(self.L - 1):]  # leave room for at least one new token
        max_new_tokens = min(max_new_tokens, self.L - len(ids))
        hist = list(ids)
        n = int(no_repeat_ngram)
        seen_ngrams = {}
        if n > 1:
            for i in range(len(hist) - n + 1):
                seen_ngrams.setdefault(tuple(hist[i:i + n - 1]), set()).add(hist[i + n - 1])
        exempt = exempt if exempt is not None else set()
        with torch.autocast(self.dev.type, enabled=False):
            c = 0
            for a, b in zip(ids, self.cached):
                if a != b:
                    break
                c += 1
            c = min(c, len(ids) - 1)  # always run at least the last prompt token (its logits are needed)
            self.cached = list(ids[:c])
            idx = torch.tensor([ids[c:]], device=self.dev)
            logits = self._step(idx, self.positions[c:len(ids)])  # prefill only what is not cached yet
            self.cached = list(ids)
            self.prefilled = len(ids) - c
            p = len(ids)
            # repetition penalty: a GPU mask of the non-exempt tokens in the last `penalty_window` tokens,
            # updated by one token in / one token out per step (no Python lists turned into tensors)
            pen = repetition_penalty != 1.0
            if pen:
                V = logits.size(-1)
                counts = {}
                mask = torch.zeros(V, dtype=torch.bool, device=self.dev)
                for t in hist[-penalty_window:]:
                    if t not in exempt:
                        counts[t] = counts.get(t, 0) + 1
                if counts:
                    mask[torch.tensor(list(counts), device=self.dev)] = True
            for _ in range(max_new_tokens):
                lg = logits
                if pen:
                    lg = torch.where(mask, torch.where(lg > 0, lg / repetition_penalty, lg * repetition_penalty), lg)
                if n > 1 and len(hist) >= n - 1:
                    banned = [t for t in seen_ngrams.get(tuple(hist[-(n - 1):]), ()) if t not in exempt]
                    if banned:
                        lg = lg.clone()
                        lg[0, torch.tensor(banned, device=lg.device)] = -float("inf")
                if temperature <= 0:
                    nxt = lg.argmax(-1)
                else:
                    lg = lg / temperature
                    # top-k first (sorted), then top-p over those k only: no sort of the whole vocabulary
                    k = min(top_k, lg.size(-1)) if top_k else lg.size(-1)
                    v, ix = torch.topk(lg, k) if k < lg.size(-1) else torch.sort(lg, descending=True)
                    probs = F.softmax(v, dim=-1)
                    if top_p < 1.0:
                        drop = probs.cumsum(-1) - probs > top_p  # keep the smallest set reaching top_p
                        probs = probs.masked_fill(drop, 0.0)
                    nxt = ix.gather(-1, torch.multinomial(probs, 1)).view(1)
                t = nxt.item()
                yield t
                if n > 1 and len(hist) >= n - 1:
                    seen_ngrams.setdefault(tuple(hist[-(n - 1):]), set()).add(t)
                hist.append(t)
                if pen:
                    if t not in exempt:
                        counts[t] = counts.get(t, 0) + 1
                        if counts[t] == 1:
                            mask[t] = True
                    if len(hist) > penalty_window:
                        o = hist[-penalty_window - 1]
                        if o not in exempt:
                            counts[o] -= 1
                            if counts[o] == 0:
                                del counts[o]
                                mask[o] = False
                if t in stop_ids or p >= self.L:
                    return
                logits = self._decode(nxt, p)
                self.cached.append(t)
                p += 1


def exempt_token_ids(tok):
    """Tokens that legitimately repeat a lot: digits, whitespace, punctuation, special tokens."""
    out = set()
    for i in range(tok.get_vocab_size()):
        s = tok.decode([i], skip_special_tokens=False)
        if s.startswith("<|") or (s and "�" not in s and all(not c.isalpha() for c in s)):
            out.add(i)
    return out
