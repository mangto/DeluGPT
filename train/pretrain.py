"""
Base-model pretraining on a single GPU (tuned for RTX 3070 8GB).

  python train/pretrain.py                       # full run (resumes automatically from ckpt/base/latest.pt)
  python train/pretrain.py --synthetic --max_steps 30    # speed / memory test with random tokens
"""
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _ROOT)  # the gpt package lives in the project root
_os.chdir(_ROOT)  # data/, ckpt/, tokenizer/ are relative to the project root
import argparse
import glob
import json
import math
import os
import shutil
import sys
import time

import torch

from gpt.data import MixtureLoader, ShardedTokenLoader, fixed_val_batches
from gpt.model import GPT, GPTConfig
from gpt.optim import build_optimizers

p = argparse.ArgumentParser()
# model
p.add_argument("--depth", type=int, default=16)
p.add_argument("--seq_len", type=int, default=2048)
p.add_argument("--vocab_size", type=int, default=32768)
p.add_argument("--grad_checkpoint", type=int, default=0)
# batch / horizon
p.add_argument("--micro_bs", type=int, default=2, help="2: fastest on a 3070 (~6.6GB); use 1 (~5GB) if you use the GPU for other things")
p.add_argument("--total_batch", type=int, default=2**18, help="tokens per optimizer step")
p.add_argument("--target_tokens", type=float, default=10.5e9, help="9e9 until step 10k; extended when the data mix was added")
p.add_argument("--max_steps", type=int, default=-1, help="stop early (testing)")
# optimizer
p.add_argument("--muon_lr", type=float, default=0.02)
p.add_argument("--embed_lr", type=float, default=0.2)
p.add_argument("--head_lr", type=float, default=0.004)
p.add_argument("--scalar_lr", type=float, default=0.01)
p.add_argument("--muon_wd", type=float, default=0.2)
p.add_argument("--warmup_steps", type=int, default=200)
p.add_argument("--warmdown_frac", type=float, default=0.3)
p.add_argument("--final_lr_frac", type=float, default=0.05)
p.add_argument("--grad_clip", type=float, default=1.0)
# io
p.add_argument("--data", default="data/tokens/train_*.bin")
p.add_argument("--val_data", default="data/tokens/val_*.bin")
p.add_argument("--out", default="ckpt/base")
p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--val_batches", type=int, default=64)
p.add_argument("--save_every", type=int, default=250)
p.add_argument("--sample_every", type=int, default=1000)
p.add_argument("--snapshot_every", type=int, default=5000, help="keep a model-only copy (~1GB) every N steps; 0 = off")
p.add_argument("--compile", type=int, default=1)
p.add_argument("--synthetic", action="store_true")
p.add_argument("--ce_checkpoint", type=int, default=1, help="0 is slower and +2GB VRAM on a 3070")
p.add_argument("--no_resume", action="store_true")
p.add_argument("--init", default="", help="start a new run from these model weights (used when <out>/latest.pt does not exist)")
p.add_argument("--log_file", default="logs/pretrain.log", help="console output is also appended here ('' to disable)")
p.add_argument("--mix", default="train/data_mix.json", help="data mixture config; used when the file exists")
p.add_argument("--extra_val_batches", type=int, default=16, help="batches per held-out set of the mixture")
args = p.parse_args()


def mix_weights(mix, s):
    """Weights of the mixture phase that step s falls in. A phase starts at an int step or 'warmdown'."""
    w = None
    for ph in mix["phases"]:
        start = ph.get("start_step", 0)
        start = wd_start if start == "warmdown" else int(start)
        if s >= start:
            w = ph["weights"]
    return w


class _Tee:
    """Copy stdout into a log file ourselves. Piping through PowerShell's Tee-Object kills python on
    Ctrl+C before the interrupt checkpoint is written."""
    def __init__(self, stream, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.stream, self.f = stream, open(path, "a", encoding="utf-8")
    def write(self, s):
        self.stream.write(s)
        self.f.write(s)
    def flush(self):
        self.stream.flush()
        self.f.flush()


if args.log_file and not args.synthetic:
    sys.stdout = _Tee(sys.stdout, args.log_file)

torch.manual_seed(1337)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev = "cuda"
os.makedirs(args.out, exist_ok=True)

cfg = GPTConfig.from_depth(args.depth, seq_len=args.seq_len, vocab_size=args.vocab_size,
                           grad_checkpoint=bool(args.grad_checkpoint))
model = GPT(cfg).to(dev)
model.ce_checkpoint = bool(args.ce_checkpoint)
tokens_per_micro = args.micro_bs * args.seq_len
assert args.total_batch % tokens_per_micro == 0, "total_batch must be a multiple of micro_bs*seq_len"
accum = args.total_batch // tokens_per_micro
total_steps = math.ceil(args.target_tokens / args.total_batch)
if args.max_steps > 0:
    total_steps_run = min(total_steps, args.max_steps)
else:
    total_steps_run = total_steps

n_all, n_nonemb = model.num_params(False), model.num_params(True)
fpt = model.flops_per_token()
print(f"model: depth {cfg.n_layer}, width {cfg.n_embd}, heads {cfg.n_head} | "
      f"{n_all/1e6:.1f}M params ({n_nonemb/1e6:.1f}M non-embedding)")
print(f"batch {args.total_batch} tok = {args.micro_bs}x{args.seq_len} x {accum} accum | "
      f"{total_steps} steps for {args.target_tokens/1e9:.2f}B tokens "
      f"({args.target_tokens/n_nonemb:.0f} tok/param)")

# Adam LRs scale with sqrt(batch / 2^19) and 1/sqrt(width/768), as in nanochat
adam_scale = math.sqrt(args.total_batch / 2**19) * (cfg.n_embd / 768) ** -0.5
opts = build_optimizers(model, args.muon_lr, args.embed_lr, args.head_lr, args.scalar_lr,
                        args.muon_wd, adam_scale)

# ------------------------------------------------------------------ resume (read first: the loader depends on it)
step = 0
ckpt_path = os.path.join(args.out, "latest.pt")
ck = None
if os.path.exists(ckpt_path) and not args.no_resume and not args.synthetic:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    for o, sd in zip(opts, ck["opts"]):
        o.load_state_dict(sd)
    step = ck["step"]
    print(f"resumed from {ckpt_path} at step {step}")
elif args.init and not args.synthetic:
    # new stage (e.g. context extension) from a finished model: weights only, fresh optimizer and data order
    ik = torch.load(args.init, map_location="cpu", weights_only=False)
    model.load_state_dict(ik["model"])
    print(f"initialised from {args.init} (step {ik.get('step')}, trained at seq_len {ik['config']['seq_len']})")
    del ik
wd_start = int(total_steps * (1 - args.warmdown_frac))

# ------------------------------------------------------------------ data
mix = None
extra_val = {}
if args.synthetic:
    class _Synth:
        def next_batch(self):
            x = torch.randint(0, cfg.vocab_size, (args.micro_bs, args.seq_len + 1), device=dev)
            return x[:, :-1], x[:, 1:]
        def state_dict(self): return {}
        def load_state_dict(self, sd): pass
    loader, val_batches = _Synth(), [_Synth().next_batch() for _ in range(2)]
else:
    old_sd = ck["loader"] if ck is not None else None
    if args.mix and os.path.exists(args.mix):
        # Weighted mixture of sources (train/data_mix.json). When switching from the plain loader, the windows
        # it already served are skipped, so no data is repeated before its source is used up.
        mix = json.load(open(args.mix, encoding="utf-8"))
        if old_sd is not None and old_sd.get("type") == "mix":
            legacy = old_sd.get("legacy")
        elif old_sd is not None:
            legacy = {"pattern": args.data, "seed": 1337, "pos": int(old_sd["pos"])}
            print(f"switching to the data mixture at step {step}: skipping {legacy['pos']:,} windows already seen")
        else:
            legacy = None
        loader = MixtureLoader(mix["sources"], args.seq_len, args.micro_bs, mix_weights(mix, step),
                               seed=mix.get("seed", 2024), device=dev, legacy=legacy)
        if old_sd is not None and old_sd.get("type") == "mix":
            loader.load_state_dict(old_sd)
        print(f"train data: mixture of {len(loader.sources)} sources, {loader.n_tokens/1e9:.2f}B tokens "
              f"({args.mix})")
        for n, s in loader.sources.items():
            print(f"  {n:11s} {s.n_tokens/1e9:6.3f}B in {len(s.files):3d} shards, "
                  f"{len(s.first)*args.seq_len/1e9:6.3f}B unseen")
        for f in sorted(glob.glob(mix.get("heldout", ""))) if mix.get("heldout") else []:
            name = os.path.basename(f)[len("heldout_"):-len(".bin")]
            extra_val[name] = fixed_val_batches(f, args.seq_len, args.micro_bs, args.extra_val_batches, dev)
    else:
        loader = ShardedTokenLoader(args.data, args.seq_len, args.micro_bs, device=dev)
        if old_sd is not None:
            loader.load_state_dict(old_sd)
        print(f"train data: {loader.n_tokens/1e9:.2f}B tokens in {len(loader.files)} shards")
        if loader.n_tokens < args.target_tokens:
            print(f"  note: target {args.target_tokens/1e9:.2f}B > data; will wrap into another epoch")
    val_batches = fixed_val_batches(args.val_data, args.seq_len, args.micro_bs, args.val_batches, dev)
del ck
torch.cuda.empty_cache()

cmodel = torch.compile(model, dynamic=False) if args.compile else model


def lr_mult(s):
    """Warmup -> constant -> linear warmdown (WSD). Lets you extend a run before the decay."""
    if s < args.warmup_steps:
        return (s + 1) / args.warmup_steps
    wd_start = int(total_steps * (1 - args.warmdown_frac))
    if s < wd_start:
        return 1.0
    prog = (s - wd_start) / max(1, total_steps - wd_start)
    return 1.0 - prog * (1.0 - args.final_lr_frac)


def muon_momentum(s):
    return 0.85 + 0.10 * min(1.0, s / 300)


def save(step):
    ck = {"model": model.state_dict(), "opts": [o.state_dict() for o in opts],
          "loader": loader.state_dict(), "step": step, "config": cfg.to_dict(), "args": vars(args)}
    tmp = ckpt_path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, ckpt_path)
    # small inference-only copy
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "step": step},
               os.path.join(args.out, "model.pt"))


@torch.no_grad()
def evaluate(batches=None):
    batches = val_batches if batches is None else batches
    cmodel.eval()
    tot = 0.0
    for x, y in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tot += cmodel(x, y).item()
    cmodel.train()
    return tot / len(batches)


def sample():
    if args.synthetic:
        return
    from gpt.tokenizer import load_tokenizer
    tok = load_tokenizer()
    bos = tok.token_to_id("<|bos|>")
    model.eval()
    for prompt in ["대한민국의 수도는", "The meaning of life is", "광합성이란", "347 + 589 ="]:
        ids = torch.tensor([[bos] + tok.encode(prompt).ids], device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(ids, 48, temperature=0.8, top_k=50)
        print("  >", tok.decode(out[0, 1:].tolist()).replace("\n", " "))
    model.train()


log_f = open(os.path.join(args.out, "log.jsonl"), "a", encoding="utf-8")
peak_flops = 40.6e12  # RTX 3070 dense BF16 tensor (fp32 accumulate)
model.train()
ema_loss, best_tps, slow_steps, start_step = None, 0.0, 0, step
cur_weights, taken_prev = None, dict(loader.taken) if mix else {}
print(f"starting at step {step}, {total_steps_run} steps to run")
try:
    while step < total_steps_run:
        if mix:
            w = mix_weights(mix, step)
            if w is not cur_weights:
                loader.set_weights(w)
                cur_weights = w
                tot_w = sum(w.values())
                print("  data mix: " + ", ".join(f"{k} {v / tot_w * 100:.0f}%" for k, v in w.items() if v),
                      flush=True)
        lm = lr_mult(step)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["initial_lr"] * lm
        for g in opts[1].param_groups:
            g["momentum"] = muon_momentum(step)

        t0 = time.time()
        loss_acc = 0.0
        for _ in range(accum):
            x, y = loader.next_batch()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = cmodel(x, y)
            (loss / accum).backward()
            loss_acc += loss.detach()
        if args.grad_clip:
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        for o in opts:
            o.step()
        model.zero_grad(set_to_none=True)
        loss_v = (loss_acc / accum).item()  # syncs
        dt = time.time() - t0
        step += 1

        ema_loss = loss_v if ema_loss is None else 0.95 * ema_loss + 0.05 * loss_v
        tps = args.total_batch / dt
        mfu = tps * fpt / peak_flops
        mem = torch.cuda.max_memory_allocated() / 2**30
        eta_h = (total_steps_run - step) * dt / 3600
        print(f"step {step:6d}/{total_steps} | loss {loss_v:.4f} (ema {ema_loss:.4f}) | "
              f"lr x{lm:.3f} | gnorm {float(gnorm):.2f} | {tps:,.0f} tok/s | MFU {mfu*100:.1f}% | "
              f"mem {mem:.2f}GB | {dt:.1f}s/step | ETA {eta_h:.1f}h", flush=True)
        rec = {"step": step, "loss": loss_v, "lr_mult": lm, "tok_s": tps, "time": time.time()}

        # Windows silently spills VRAM into system RAM when the GPU is full -> 10x slowdown, no error.
        if step - start_step > 3:  # skip compile warmup
            best_tps = max(best_tps, tps)
            slow_steps = slow_steps + 1 if tps < 0.6 * best_tps else 0
            if slow_steps == 3 or (slow_steps and slow_steps % 50 == 0):
                print(f"  !! WARNING: {tps:,.0f} tok/s vs best {best_tps:,.0f}. VRAM is probably full and "
                      f"spilling into system RAM. Close GPU-heavy apps (browser, games), or restart with "
                      f"--micro_bs 1.", flush=True)

        if step % args.eval_every == 0 or step == total_steps_run:
            vl = evaluate()
            rec["val_loss"] = vl
            print(f"  ** val loss {vl:.4f} (ppl {math.exp(vl):.1f})", flush=True)
            if extra_val:
                rec["heldout"] = {k: evaluate(b) for k, b in extra_val.items()}
                print("  ** held-out: " + " | ".join(f"{k} {v:.4f}" for k, v in rec["heldout"].items()), flush=True)
            if mix:
                d = {k: loader.taken[k] - taken_prev.get(k, 0) for k in loader.taken}
                n = max(1, sum(d.values()))
                rec["mix"] = {k: round(v / n, 4) for k, v in d.items()}
                taken_prev = dict(loader.taken)
                rep = loader.report()
                print("  ** mix since last eval: " + ", ".join(f"{k} {v * 100:.0f}%" for k, v in rec["mix"].items() if v)
                      + " | epochs: " + ", ".join(f"{k} {r['epoch'] + r['used']:.2f}" for k, r in rep.items()),
                      flush=True)
        if step % args.sample_every == 0:
            sample()
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if not args.synthetic and (step % args.save_every == 0 or step == total_steps_run or step == wd_start):
            save(step)
            if args.snapshot_every and step % args.snapshot_every == 0:  # kept, unlike model.pt (overwritten)
                snap_dir = os.path.join(args.out, "snapshots")
                os.makedirs(snap_dir, exist_ok=True)
                shutil.copyfile(os.path.join(args.out, "model.pt"), os.path.join(snap_dir, f"model_step{step:05d}.pt"))
                print(f"  saved snapshot {snap_dir}/model_step{step:05d}.pt", flush=True)
            if step == wd_start:  # the last point where the run can be extended or the decay redone
                shutil.copyfile(ckpt_path, os.path.join(args.out, "pre_decay.pt"))
                print(f"  saved {args.out}/pre_decay.pt (state just before the learning-rate decay)", flush=True)
except KeyboardInterrupt:
    print("interrupted, saving... (do not close the window)", flush=True)
    if not args.synthetic:
        save(step)
        print(f"saved checkpoint at step {step}; rerun the same command to resume", flush=True)
