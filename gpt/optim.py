"""
Muon (+ NorMuon neuron-wise normalisation, + cautious weight decay) for 2-D hidden weights,
AdamW for embeddings / lm_head / gates / scalars.

References: Keller Jordan's Muon (2024), NorMuon (arXiv 2510.05491),
cautious weight decay as used in IMU-1 (arXiv 2602.02522) and nanochat.
"""
import torch


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximately orthogonalise G (UV^T of its SVD) with a quintic Newton-Schulz iteration."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5,
                 beta2=0.95, weight_decay=0.0, eps=1e-8):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        beta2=beta2, weight_decay=weight_decay, eps=eps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            beta2, eps = group["beta2"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "momentum_buffer" not in st:
                    # bf16 momentum: halves Muon state memory; the update is orthogonalised in bf16 anyway
                    st["momentum_buffer"] = torch.zeros_like(g, dtype=torch.bfloat16)
                    if beta2:
                        st["v"] = torch.zeros(g.size(0), 1, device=g.device, dtype=torch.float32)
                buf = st["momentum_buffer"]
                buf.lerp_(g.to(buf.dtype), 1 - mom)
                g = g.lerp(buf.to(g.dtype), mom) if group["nesterov"] else buf
                u = zeropower_via_newtonschulz5(g, group["ns_steps"]).float()
                if beta2:  # NorMuon: per-output-neuron second-moment normalisation
                    v = st["v"]
                    v.lerp_(u.square().mean(dim=-1, keepdim=True), 1 - beta2)
                    un = u.norm()
                    u = u / (v.sqrt() + eps)
                    u = u * (un / (u.norm() + eps))
                scale = max(1.0, p.size(-2) / p.size(-1)) ** 0.5
                if wd:  # cautious WD: only decay where the update also pushes towards zero
                    mask = (u * p) > 0
                    p.sub_(p * mask, alpha=lr * wd)
                p.add_(u.to(p.dtype), alpha=-lr * scale)


def build_optimizers(model, muon_lr=0.02, embed_lr=0.2, head_lr=0.004, scalar_lr=0.01,
                     muon_wd=0.2, adam_lr_scale=1.0):
    muon_params, gate_params, scalar_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:  # frozen (e.g. SFT keeps the scalar mixing weights fixed)
            continue
        if name in ("wte.weight", "lm_head.weight"):
            continue
        if p.ndim == 2 and ".gate." not in name:
            muon_params.append(p)
        elif p.ndim == 2:
            gate_params.append(p)
        else:
            scalar_params.append(p)
    s = adam_lr_scale
    adam_groups = [
        dict(params=[model.wte.weight], lr=embed_lr * s, betas=(0.8, 0.995), weight_decay=0.0),
        dict(params=[model.lm_head.weight], lr=head_lr * s, betas=(0.8, 0.96), weight_decay=0.01),
        dict(params=gate_params, lr=head_lr * s, betas=(0.8, 0.95), weight_decay=0.0),
        dict(params=scalar_params, lr=scalar_lr, betas=(0.8, 0.95), weight_decay=0.0),
    ]
    adam_groups = [g for g in adam_groups if g["params"]]
    adam = torch.optim.AdamW(adam_groups, eps=1e-10, fused=torch.cuda.is_available())
    muon = Muon(muon_params, lr=muon_lr, momentum=0.95, weight_decay=muon_wd)
    for opt in (adam, muon):
        for g in opt.param_groups:
            g["initial_lr"] = g["lr"]
    return [adam, muon]
