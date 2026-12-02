"""
Does the model use a long context? Loss by position on long held-out documents (data/tokens_long/heldout_long_*).

  .\.venv\Scripts\python.exe train/eval_long.py ckpt/base/model.pt
  .\.venv\Scripts\python.exe train/eval_long.py ckpt/long/model.pt --seq_len 4096

Each window is the first seq_len tokens of a document longer than that. A model that uses the context
gets a lower loss later in the document (it has read more of it). A model trained on 2048 tokens usually
gets worse after position 2048 instead.
"""
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _ROOT)  # the gpt package lives in the project root
_os.chdir(_ROOT)  # data/, ckpt/, tokenizer/ are relative to the project root
import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from gpt.model import GPT, GPTConfig

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--seq_len", type=int, default=4096)
ap.add_argument("--docs", type=int, default=24, help="documents per held-out set")
ap.add_argument("--bucket", type=int, default=512)
ap.add_argument("--out", default="", help="also save the table as JSON")
args = ap.parse_args()

dev = "cuda"
ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
cfg = dict(ck["config"], seq_len=args.seq_len)  # RoPE tables are rebuilt for the longer length
model = GPT(GPTConfig(**cfg)).to(dev)
model.load_state_dict(ck["model"])
model.eval()
trained_len = ck["config"]["seq_len"]
T = args.seq_len
nb = T // args.bucket
res = {}
for f in sorted(glob.glob("data/tokens_long/heldout_long_*.bin")):
    name = os.path.basename(f)[len("heldout_long_"):-4]
    arr = np.memmap(f, dtype=np.uint16, mode="r")
    starts = np.flatnonzero(arr == 0)
    ends = np.append(starts[1:], len(arr))
    starts = [s for s, e in zip(starts, ends) if e - s >= T + 1][:args.docs]
    if not starts:
        continue
    tot = np.zeros(nb)
    for s in starts:
        x = torch.from_numpy(arr[s:s + T + 1].astype(np.int64))[None].to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.hidden(x[:, :-1])
            lg = F.linear(h, model.lm_head.weight).float()
            sc = model.cfg.logit_softcap
            lg = sc * torch.tanh(lg / sc)
            loss = F.cross_entropy(lg[0], x[0, 1:], reduction="none")
        tot += loss.view(nb, -1).mean(1).cpu().numpy()
    res[name] = (tot / len(starts)).round(4).tolist()
    print(f"{name:7s} ({len(starts)} docs) " + " ".join(f"{v:.3f}" for v in res[name]), flush=True)

hdr = " ".join(f"{(i + 1) * args.bucket:>5d}" for i in range(nb))
print(f"\nloss by position (up to): {hdr}   | trained at {trained_len}")
avg = np.mean([v for v in res.values()], axis=0)
print("average                  " + " ".join(f"{v:5.3f}" for v in avg))
first, second = avg[: nb // 2].mean(), avg[nb // 2:].mean()
print(f"first half {first:.3f} | second half {second:.3f} | "
      f"{'uses the long context' if second < first else 'does NOT benefit from the second half'}")
if args.out:
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"ckpt": args.ckpt, "seq_len": T, "trained_len": trained_len, "by_source": res,
               "average": avg.round(4).tolist()}, open(args.out, "w"), indent=1)
