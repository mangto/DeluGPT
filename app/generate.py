"""
Sample text from a trained base model. Text is printed token by token as it is generated.

  python app/generate.py "대한민국의 역사는"
  python app/generate.py "Once upon a time" --tokens 200 --temperature 0.7
  python app/generate.py "347 + 589 =" --device cpu    # while training is using the GPU

--jsonl prints one JSON event per line instead (used by app/dashboard.py).
"""
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _ROOT)  # the gpt package lives in the project root
_os.chdir(_ROOT)  # data/, ckpt/, tokenizer/ are relative to the project root
import argparse
import json
import sys
import time

import torch

from gpt.infer import FastGenerator, exempt_token_ids
from gpt.model import GPT, GPTConfig
from gpt.tokenizer import StreamDecoder, load_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("prompt")
ap.add_argument("--ckpt", default="ckpt/base/model.pt")
ap.add_argument("--tokens", type=int, default=150)
ap.add_argument("--temperature", type=float, default=0.8)
ap.add_argument("--top_k", type=int, default=50)
ap.add_argument("--top_p", type=float, default=0.95, help="1.0 = off")
ap.add_argument("--repetition_penalty", type=float, default=1.2, help="1.0 = off; 1.1-1.3 typical")
ap.add_argument("--no_repeat_ngram", type=int, default=4, help="forbid any n-token sequence twice; 0 = off")
ap.add_argument("--n", type=int, default=1)
ap.add_argument("--device", default="cuda", help="cpu: slower, but leaves the GPU's 8GB to a running training job")
ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
ap.add_argument("--jsonl", action="store_true", help="machine-readable streaming events")
args = ap.parse_args()


def emit(ev):
    sys.stdout.write(json.dumps(ev, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def out(text):
    sys.stdout.write(text)
    sys.stdout.flush()


dev = args.device
if args.threads:
    torch.set_num_threads(args.threads)
t_all = time.time()
ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
model = GPT(GPTConfig(**ck["config"])).eval()
model.load_state_dict(ck["model"])
if dev == "cuda":
    model = model.to(dev, dtype=torch.bfloat16)  # half the VRAM of fp32 weights
tok = load_tokenizer()
bos = tok.token_to_id("<|bos|>")
step = ck.get("step")
del ck
if not args.jsonl:
    print(f"[step {step}]")
prompt_ids = [bos] + tok.encode(args.prompt).ids
gen = FastGenerator(model)  # KV cache + CUDA graph: ~175 tok/s on a 3070 instead of ~35
exempt = exempt_token_ids(tok)  # digits/spaces/punctuation are never penalised (keeps arithmetic intact)
for i in range(args.n):
    dec = StreamDecoder(tok, prompt_ids)
    emit({"type": "start", "i": i, "step": step, "prompt": dec.text, "device": dev}) if args.jsonl else out(dec.text)
    t0, n = time.time(), 0
    for t in gen.stream(prompt_ids, args.tokens, args.temperature, args.top_k, stop_ids=(bos,), top_p=args.top_p,
                        repetition_penalty=args.repetition_penalty, no_repeat_ngram=args.no_repeat_ngram,
                        exempt=exempt):
        n += 1
        piece = dec.push(t)
        if piece:
            emit({"type": "delta", "i": i, "text": piece}) if args.jsonl else out(piece)
    tps = n / max(1e-6, time.time() - t0)
    if args.jsonl:
        emit({"type": "done", "i": i, "tokens": n, "tok_s": round(tps, 1)})
    else:
        print(f"\n[{n} tokens, {tps:.1f} tok/s]")
        print("-" * 60)
if args.jsonl:
    emit({"type": "end", "seconds": round(time.time() - t_all, 1), "step": step, "device": dev})
