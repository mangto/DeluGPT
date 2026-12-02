"""
Talk to the fine-tuned chat model (made by train/sft.py). Replies stream token by token; arithmetic the model
sends to the calculator tool is computed exactly (the calls are listed under the reply).

  .\.venv\Scripts\python.exe app/chat.py
  .\.venv\Scripts\python.exe app/chat.py --temperature 0 --device cpu
  commands inside the chat:  /reset (new conversation)  /system <text>  /exit

--jsonl reads {"messages": [...]} from stdin, answers the last user message and prints JSON events
(used by app/dashboard.py).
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

from gpt.chat import ChatFormat, chat_stream
from gpt.infer import FastGenerator, exempt_token_ids
from gpt.model import GPT, GPTConfig
from gpt.tokenizer import load_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="ckpt/sft/model.pt")
ap.add_argument("--device", default="cuda")
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--max_tokens", type=int, default=512, help="max reply length")
ap.add_argument("--temperature", type=float, default=0.6)
ap.add_argument("--top_k", type=int, default=50)
ap.add_argument("--top_p", type=float, default=0.9)
ap.add_argument("--repetition_penalty", type=float, default=1.1)
ap.add_argument("--no_repeat_ngram", type=int, default=0)
ap.add_argument("--system", default="", help="optional system prompt")
ap.add_argument("--jsonl", action="store_true")
args = ap.parse_args()

if args.threads:
    torch.set_num_threads(args.threads)
dev = args.device
ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
model = GPT(GPTConfig(**ck["config"])).eval()
model.load_state_dict(ck["model"])
if dev == "cuda":
    model = model.to(dev, dtype=torch.bfloat16)
step = ck.get("step")
del ck
tok = load_tokenizer()
fmt = ChatFormat(tok)
gen = FastGenerator(model)
sampling = dict(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                repetition_penalty=args.repetition_penalty, no_repeat_ngram=args.no_repeat_ngram,
                exempt=exempt_token_ids(tok))
CTX = model.cfg.seq_len


def fit(messages):
    """Drop the oldest exchanges until the prompt leaves room for a reply."""
    msgs = list(messages)
    while True:
        ids = fmt.prompt_ids(msgs)
        if len(ids) + min(args.max_tokens, 256) <= CTX:
            return ids, msgs
        first = 1 if msgs and msgs[0]["role"] == "system" else 0
        if len(msgs) - first <= 1:  # a single over-long user message: keep its end
            return ids[-(CTX - min(args.max_tokens, 256)):], msgs
        del msgs[first:first + 2]


def reply(messages, on_text, on_tool):
    ids, _ = fit(messages)
    parts, n, t0, reason = [], 0, time.time(), "stop"
    for ev in chat_stream(gen, fmt, ids, args.max_tokens, **sampling):
        if ev[0] == "text":
            on_text(ev[1])
            if parts and isinstance(parts[-1], str):
                parts[-1] += ev[1]
            else:
                parts.append(ev[1])
        elif ev[0] == "tool":
            on_tool(ev[1], ev[2])
            parts.append({"tool": ev[1], "result": ev[2]})
        else:
            n, reason = len(ev[1]), ev[2]
    return parts, n, n / max(1e-6, time.time() - t0), reason


def emit(ev):
    sys.stdout.write(json.dumps(ev, ensure_ascii=False) + "\n")
    sys.stdout.flush()


if args.jsonl:
    req = json.loads(sys.stdin.buffer.read().decode("utf-8") or "{}")
    msgs = [m for m in req.get("messages", []) if m.get("role") in ("system", "user", "assistant") and m.get("content")]
    if args.system and not (msgs and msgs[0]["role"] == "system"):
        msgs.insert(0, {"role": "system", "content": args.system})
    emit({"type": "start", "step": step, "device": dev})
    _, n, tps, reason = reply(msgs, lambda s: emit({"type": "delta", "text": s}),
                              lambda e, r: emit({"type": "tool", "expr": e, "result": r}))
    emit({"type": "done", "tokens": n, "tok_s": round(tps, 1), "reason": reason})
    sys.exit(0)

print(f"[chat model step {step} on {dev}]  /reset  /system <text>  /exit")
system = args.system
messages = [{"role": "system", "content": system}] if system else []
while True:
    try:
        q = input("\n나> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not q:
        continue
    if q == "/exit":
        break
    if q == "/reset":
        messages = [{"role": "system", "content": system}] if system else []
        print("(새 대화)")
        continue
    if q.startswith("/system"):
        system = q[len("/system"):].strip()
        messages = [{"role": "system", "content": system}] if system else []
        print(f"(system 프롬프트: {system or '없음'}, 새 대화)")
        continue
    messages.append({"role": "user", "content": q})
    sys.stdout.write("AI> ")
    calls = []
    try:
        parts, n, tps, reason = reply(messages, lambda s: (sys.stdout.write(s), sys.stdout.flush()),
                                      lambda e, r: (calls.append(f"{e} = {r}"), sys.stdout.write(r), sys.stdout.flush()))
    except KeyboardInterrupt:  # stop this reply, keep the chat
        print(" (중단)")
        messages.pop()
        continue
    note = "" if reason == "stop" else " (길이 제한으로 잘림)"
    tools = f" | 계산기: {', '.join(calls)}" if calls else ""
    print(f"\n   [{n} tokens, {tps:.0f} tok/s{note}{tools}]")
    messages.append({"role": "assistant", "content": parts or ""})
