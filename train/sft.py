"""
Chat fine-tuning (SFT) of the base model on data/sft (made by prepare/prepare_sft.py).

  .\.venv\Scripts\python.exe train/sft.py                     # from ckpt/base/model.pt -> ckpt/sft/
  .\.venv\Scripts\python.exe train/sft.py --epochs 2          # more passes over the data
  .\.venv\Scripts\python.exe train/sft.py --max_steps 5 --out ckpt/sft_test   # quick test

Conversations are packed into rows of 2048 tokens without being split (best fit, the rest is padding).
Only assistant tokens are trained; the loss is averaged over trained tokens of the whole step.
Ctrl+C saves; rerunning the same command resumes from <out>/latest.pt.
"""
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _ROOT)  # the gpt package lives in the project root
_os.chdir(_ROOT)  # data/, ckpt/, tokenizer/ are relative to the project root
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from gpt.model import GPT, GPTConfig
from gpt.optim import build_optimizers

p = argparse.ArgumentParser()
p.add_argument("--init", default="ckpt/base/model.pt", help="base model to start from")
p.add_argument("--data", default="data/sft")
p.add_argument("--out", default="ckpt/sft")
p.add_argument("--epochs", type=float, default=1.0)
p.add_argument("--micro_bs", type=int, default=0, help="rows per forward pass; 0 = 4096 tokens (2 rows of 2048, 1 of 4096)")
p.add_argument("--total_batch", type=int, default=2**16, help="tokens per optimizer step (32 rows of 2048)")
p.add_argument("--lr_frac", type=float, default=0.1, help="peak LR as a fraction of the pretraining LRs")
p.add_argument("--muon_lr", type=float, default=0.02)
p.add_argument("--embed_lr", type=float, default=0.2)
p.add_argument("--head_lr", type=float, default=0.004)
p.add_argument("--scalar_lr", type=float, default=0.01)
p.add_argument("--muon_wd", type=float, default=0.0,
               help="0 for fine-tuning: with 0.2 the matrices shrank ~20%% over one SFT epoch")
p.add_argument("--train_scalars", type=int, default=0,
               help="1 = also train the 1-D mixing weights (resid/x0/value-residual lambdas). Off by default: "
                    "in the first SFT run their drift alone destroyed copying from the context")
p.add_argument("--snapshot_every", type=int, default=1000, help="keep model_step<N>.pt copies (0 = off)")
p.add_argument("--warmup_frac", type=float, default=0.03)
p.add_argument("--grad_clip", type=float, default=1.0)
p.add_argument("--eval_every", type=int, default=200)
p.add_argument("--save_every", type=int, default=200)
p.add_argument("--max_steps", type=int, default=-1)
p.add_argument("--compile", type=int, default=1)
p.add_argument("--seed", type=int, default=7)
p.add_argument("--no_resume", action="store_true")
p.add_argument("--device", default="cuda", help="cpu: slow smoke test only")
args = p.parse_args()

dev = args.device
torch.manual_seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
os.makedirs(args.out, exist_ok=True)


class _Tee:
    def __init__(self, stream, path):
        self.stream, self.f = stream, open(path, "a", encoding="utf-8")

    def write(self, s):
        self.stream.write(s)
        self.f.write(s)

    def flush(self):
        self.stream.flush()
        self.f.flush()


sys.stdout = _Tee(sys.stdout, os.path.join(args.out, "sft.log"))


# ------------------------------------------------------------------ data
class SFTData:
    def __init__(self, split):
        d = args.data
        self.ids = np.memmap(os.path.join(d, f"{split}_ids.bin"), dtype=np.uint16, mode="r")
        self.mask = np.memmap(os.path.join(d, f"{split}_mask.bin"), dtype=np.uint8, mode="r")
        self.off = np.load(os.path.join(d, f"{split}_off.npy"))
        self.lens = np.diff(self.off)
        self.n = len(self.lens)


def pack(lens, order, row_len, buffer=2000):
    """Best-fit packing in the given order: each row takes the longest buffered conversations that still
    fit. Returns a list of rows, each a list of conversation indices."""
    import bisect
    rows, buf_l, buf_i, it = [], [], [], iter(order)

    def refill():
        while len(buf_l) < buffer:
            i = next(it, None)
            if i is None:
                return
            L = int(lens[i])
            k = bisect.bisect_left(buf_l, L)
            buf_l.insert(k, L)
            buf_i.insert(k, i)

    refill()
    while buf_l:
        row, room = [], row_len
        while True:
            k = bisect.bisect_right(buf_l, room) - 1
            if k < 0:
                break
            room -= buf_l.pop(k)
            row.append(buf_i.pop(k))
            if len(buf_l) < buffer // 2:
                refill()
        rows.append(row)
        refill()
    return rows


data, val = SFTData("train"), SFTData("val")
meta = json.load(open(os.path.join(args.data, "meta.json"), encoding="utf-8"))
ROW = meta["seq_len"] + 1
if not args.micro_bs:
    args.micro_bs = max(1, 4096 // (ROW - 1))  # what fits in 8GB, as in pretraining


def epoch_rows(epoch):
    order = np.random.default_rng([args.seed, epoch]).permutation(data.n)
    return pack(data.lens, order, ROW)


def make_batch(ds, rows_):
    """rows of conversation indices -> x, y (B, T) with y = -1 where not trained."""
    pad = 1  # <|pad|>
    X = np.full((len(rows_), ROW), pad, dtype=np.int64)
    M = np.zeros((len(rows_), ROW), dtype=np.uint8)
    for r, row in enumerate(rows_):
        pos = 0
        for i in row:
            a, b = ds.off[i], ds.off[i + 1]
            X[r, pos:pos + b - a] = ds.ids[a:b]
            M[r, pos:pos + b - a] = ds.mask[a:b]
            pos += b - a
    x = torch.from_numpy(X[:, :-1])
    y = torch.from_numpy(np.where(M[:, 1:] == 1, X[:, 1:], -1))
    if dev == "cuda":
        return x.pin_memory().to(dev, non_blocking=True), y.pin_memory().to(dev, non_blocking=True)
    return x, y


# ------------------------------------------------------------------ model
ck = torch.load(args.init, map_location="cpu", weights_only=False)
cfg = GPTConfig(**ck["config"])
assert ROW - 1 <= cfg.seq_len, f"SFT rows of {ROW - 1} tokens need a model trained at that length (model: {cfg.seq_len})"
model = GPT(cfg).to(dev)
model.load_state_dict(ck["model"])
model.ce_checkpoint = True
if not args.train_scalars:
    for n_, p_ in model.named_parameters():
        if p_.ndim < 2:
            p_.requires_grad_(False)
init_step = ck.get("step")
del ck

rows_per_step = args.total_batch // (ROW - 1)
assert rows_per_step % args.micro_bs == 0
accum = rows_per_step // args.micro_bs
rows0 = epoch_rows(0)
steps_per_epoch = max(1, len(rows0) // rows_per_step)
total_steps = max(1, int(steps_per_epoch * args.epochs))
if args.max_steps > 0:
    total_steps = min(total_steps, args.max_steps)
fill = sum(int(data.lens[i]) for r in rows0 for i in r) / (len(rows0) * ROW)
trained_frac = float(np.asarray(data.mask, dtype=np.uint8).mean()) if data.n < 5_000_000 else float("nan")
print(f"SFT from {args.init} (base step {init_step}) | {data.n:,} train / {val.n:,} val conversations")
print(f"packed into {len(rows0):,} rows/epoch ({fill * 100:.1f}% filled, {trained_frac * 100:.0f}% of tokens trained) | "
      f"{rows_per_step} rows/step ({args.micro_bs}x{accum}) | {steps_per_epoch} steps/epoch, {total_steps} steps total")

adam_scale = math.sqrt(args.total_batch / 2**19) * (cfg.n_embd / 768) ** -0.5
opts = build_optimizers(model, args.muon_lr * args.lr_frac, args.embed_lr * args.lr_frac,
                        args.head_lr * args.lr_frac, args.scalar_lr * args.lr_frac, args.muon_wd, adam_scale)

step = 0
ckpt_path = os.path.join(args.out, "latest.pt")
if os.path.exists(ckpt_path) and not args.no_resume and args.max_steps <= 0:
    rk = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(rk["model"])
    for o, sd in zip(opts, rk["opts"]):
        o.load_state_dict(sd)
    step = rk["step"]
    print(f"resumed from {ckpt_path} at step {step}")
    del rk
torch.cuda.empty_cache()

cmodel = torch.compile(model, dynamic=False) if args.compile else model
warmup = max(1, int(total_steps * args.warmup_frac))


def lr_mult(s):
    if s < warmup:
        return (s + 1) / warmup
    return max(0.0, 1.0 - (s - warmup) / max(1, total_steps - warmup))  # linear decay to 0


def save(s):
    torch.save({"model": model.state_dict(), "opts": [o.state_dict() for o in opts], "step": s,
                "config": cfg.to_dict(), "args": vars(args)}, ckpt_path + ".tmp")
    os.replace(ckpt_path + ".tmp", ckpt_path)
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "step": s, "chat": True},
               os.path.join(args.out, "model.pt"))


# validation rows (fixed)
val_rows = pack(val.lens, np.arange(val.n), ROW)
val_batches = [val_rows[i:i + args.micro_bs] for i in range(0, len(val_rows), args.micro_bs)][:64]
val_batches = [b for b in val_batches if len(b) == args.micro_bs]


@torch.no_grad()
def evaluate():
    cmodel.eval()
    tot, n = 0.0, 0
    for rb in val_batches:
        x, y = make_batch(val, rb)
        k = int((y != -1).sum())
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            tot += cmodel(x, y).item() * k
        n += k
    cmodel.train()
    return tot / max(1, n)


_copy_tests = None


@torch.no_grad()
def copy_probe():
    """Can the model still copy from its context? 20 six-digit codes, greedy (a healthy model gets ~20)."""
    global _copy_tests
    import random
    from gpt.tokenizer import load_tokenizer
    tk = load_tokenizer()
    if _copy_tests is None:
        r = random.Random(0)
        _copy_tests = []
        for _ in range(20):
            num = "".join(r.choice("0123456789") for _ in range(6))
            _copy_tests.append(([0] + tk.encode(f"My locker code is {num}. I wrote it down twice: {num}, and again:").ids, num))
    model.eval()
    ok = 0
    for ids, num in _copy_tests:
        ids = list(ids)
        out = []
        for _ in range(7):
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                h = model.hidden(torch.tensor([ids], device=dev))
                t = int(F.linear(h[:, -1], model.lm_head.weight).argmax())
            ids.append(t)
            out.append(t)
        ok += num in tk.decode(out)
    model.train()
    return ok


def samples():
    from gpt.chat import ChatFormat, chat_stream
    from gpt.infer import FastGenerator, exempt_token_ids
    from gpt.tokenizer import load_tokenizer
    tok = load_tokenizer()
    fmt = ChatFormat(tok)
    m = GPT(cfg).to(dev, dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
    m.load_state_dict(model.state_dict())
    g = FastGenerator(m)
    ex = exempt_token_ids(tok)
    for q in ["안녕! 너는 누구야?", "대한민국의 수도는 어디야?", "광합성을 초등학생에게 설명해 줘.",
              "347 + 589는?", "What is the capital of France?", "Give me three tips for better sleep."]:
        ids = fmt.prompt_ids([{"role": "user", "content": q}])
        out = []
        for ev in chat_stream(g, fmt, ids, 200, temperature=0.0, top_k=0, repetition_penalty=1.1, exempt=ex):
            if ev[0] == "text":
                out.append(ev[1])
            elif ev[0] == "tool":
                out.append(f"[계산 {ev[1]} = {ev[2]}]")
        print(f"  Q: {q}\n  A: " + "".join(out).strip().replace("\n", "\n     ") + "\n", flush=True)
    del g, m
    torch.cuda.empty_cache()


# ------------------------------------------------------------------ train
log_f = open(os.path.join(args.out, "log.jsonl"), "a", encoding="utf-8")
epoch, rows_cache = -1, None
model.train()
ema = None
if step == 0:
    vl = evaluate()
    print(f"  ** val loss before SFT {vl:.4f} | copy test {copy_probe()}/20", flush=True)
print(f"trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} params "
      f"(scalars {'trained' if args.train_scalars else 'frozen'}, muon wd {args.muon_wd})")
print(f"starting at step {step}, {total_steps} steps to run")
try:
    while step < total_steps:
        e, r0 = divmod(step * rows_per_step, steps_per_epoch * rows_per_step)
        if e != epoch:
            epoch, rows_cache = e, (rows0 if e == 0 else epoch_rows(e))
            while len(rows_cache) < steps_per_epoch * rows_per_step:  # another epoch may pack a bit tighter
                rows_cache = rows_cache + rows_cache[:steps_per_epoch * rows_per_step - len(rows_cache)]
        step_rows = rows_cache[r0:r0 + rows_per_step]
        lm = lr_mult(step)
        for o in opts:
            for gr in o.param_groups:
                gr["lr"] = gr["initial_lr"] * lm
        for gr in opts[1].param_groups:
            gr["momentum"] = 0.95
        t0 = time.time()
        micro = [make_batch(data, step_rows[i:i + args.micro_bs]) for i in range(0, rows_per_step, args.micro_bs)]
        n_tok = sum(int((y != -1).sum()) for _, y in micro)
        loss_acc = 0.0
        for x, y in micro:
            k = int((y != -1).sum())
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                loss = cmodel(x, y)
            (loss * (k / max(1, n_tok))).backward()
            loss_acc += loss.detach() * (k / max(1, n_tok))
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        for o in opts:
            o.step()
        model.zero_grad(set_to_none=True)
        lv = float(loss_acc)
        dt = time.time() - t0
        step += 1
        ema = lv if ema is None else 0.95 * ema + 0.05 * lv
        tps = rows_per_step * (ROW - 1) / dt
        print(f"step {step:5d}/{total_steps} | ep {epoch} | loss {lv:.4f} (ema {ema:.4f}) | lr x{lm:.3f} | "
              f"gnorm {float(gnorm):.2f} | {n_tok:,} trained tok | {tps:,.0f} tok/s | "
              f"ETA {(total_steps - step) * dt / 3600:.1f}h", flush=True)
        rec = {"step": step, "loss": lv, "lr_mult": lm, "tok_s": tps, "time": time.time()}
        if step % args.eval_every == 0 or step == total_steps:
            rec["val_loss"] = evaluate()
            rec["copy"] = copy_probe()
            print(f"  ** val loss {rec['val_loss']:.4f} | copy test {rec['copy']}/20"
                  f"{'' if rec['copy'] >= 16 else '  <-- WARNING: the model is losing the ability to copy'}", flush=True)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if step % args.save_every == 0 or step == total_steps:
            save(step)
        if args.snapshot_every and step % args.snapshot_every == 0:
            torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "step": step, "chat": True},
                       os.path.join(args.out, f"model_step{step}.pt"))
    print("done. samples (greedy):", flush=True)
    samples()
    print(f"chat model: {args.out}/model.pt  ->  .\\.venv\\Scripts\\python.exe app\chat.py", flush=True)
except KeyboardInterrupt:
    print("interrupted, saving... (do not close the window)", flush=True)
    save(step)
    print(f"saved at step {step}; rerun the same command to resume", flush=True)
