"""
DeluGPT chat website: one process keeps the chat model on the GPU and streams replies to a web page.

  .\.venv\Scripts\python.exe app/serve.py                          # http://127.0.0.1:8000 (this PC only)
  .\.venv\Scripts\python.exe app/serve.py --host 0.0.0.0 --port 8000 --key 비밀번호   # other devices on the network

Unlike app/dashboard.py (which starts app/chat.py for every message), the model is loaded once and stays on the GPU:
  * CUDA-graph decoding (gpt/infer.py FastGenerator), ~150+ tokens/s on an RTX 3070;
  * prefix KV cache: the next turn of the same conversation, and the rest of a reply after a calculator
    result, only process the new tokens instead of the whole conversation again;
  * one GPU, one reply at a time: other requests wait in a short queue (and are told their position);
  * the stream stops as soon as the browser stops reading (Stop button or a closed tab);
  * static files are gzip-compressed and cached by the browser (ETag).
Do not run it while training: the model needs ~1GB of GPU memory and the GPU time.
"""
import argparse
import gzip
import hashlib
import hmac
import json
import os
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
os.chdir(ROOT)
sys.path.insert(0, ROOT)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="ckpt/sft/model.pt")
ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow other devices")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--key", default=os.environ.get("DELUGPT_KEY", ""), help="optional access password")
ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
               help="default device; auto = GPU unless its memory is taken (e.g. by training), then CPU. "
                    "The page can also pick per request")
ap.add_argument("--threads", type=int, default=0, help="CPU threads for the CPU model (0 = PyTorch default)")
ap.add_argument("--max_tokens", type=int, default=1024, help="upper limit for one reply")
ap.add_argument("--max_queue", type=int, default=16)
ap.add_argument("--max_input_chars", type=int, default=12000, help="per message")
ap.add_argument("--rate", type=int, default=30, help="replies per IP per minute")
args = ap.parse_args()

import torch  # noqa: E402

from gpt.chat import ChatFormat, calc, chat_stream  # noqa: E402
from gpt.infer import FastGenerator, exempt_token_ids  # noqa: E402
from gpt.model import GPT, GPTConfig  # noqa: E402
from gpt.tokenizer import load_tokenizer  # noqa: E402

# ------------------------------------------------------------------ model: weights kept on the CPU, one
# engine (model + KV cache + CUDA graph) per device, created the first time that device is used
if args.threads:
    torch.set_num_threads(args.threads)
t0 = time.time()
ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
CFG, SD = GPTConfig(**ck["config"]), ck["model"]
STEP, CTX = ck.get("step"), CFG.seq_len
N_PARAMS = sum(v.numel() for v in SD.values() if v.is_floating_point())
del ck
tok = load_tokenizer()
fmt = ChatFormat(tok)
EXEMPT = exempt_token_ids(tok)
HAS_CUDA = torch.cuda.is_available()
GPU_NAME = torch.cuda.get_device_name(0) if HAS_CUDA else ""
_engines = {}


def engine(dev):
    if dev not in _engines:
        t = time.time()
        m = GPT(CFG).eval()
        m.load_state_dict(SD)
        m = m.to(dev, dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
        _engines[dev] = FastGenerator(m)
        print(f"  {dev} engine ready in {time.time() - t:.1f}s", flush=True)
    return _engines[dev]


_smi = {"t": 0.0, "v": None}


def gpu_free_gb():
    """Free memory on the card. nvidia-smi, not torch.cuda.mem_get_info: on Windows (WDDM) the driver can
    page GPU memory out to system RAM, so torch reported 5.4GB free while training had filled the card."""
    if not HAS_CUDA:
        return 0.0
    if time.time() - _smi["t"] > 5:
        import subprocess
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits",
                                  "-i", "0"], capture_output=True, text=True, timeout=5).stdout
            used, total = (float(x) for x in out.strip().split(","))
            _smi["v"] = (total - used) / 1024
        except Exception:  # noqa: BLE001  (no nvidia-smi: fall back to what torch sees)
            _smi["v"] = torch.cuda.mem_get_info()[0] / 2**30
        _smi["t"] = time.time()
    return _smi["v"]


def resolve(want):
    """auto -> the GPU if it has room (a training run takes most of its 8GB), else the CPU."""
    if want == "cpu" or not HAS_CUDA:
        return "cpu"
    if want == "cuda":
        return "cuda"
    # our own GPU engine already holds ~1GB, so with it loaded less free memory is still fine; a training
    # run started later fills the card (free < 0.5GB) and auto moves to the CPU
    return "cuda" if gpu_free_gb() > (0.5 if "cuda" in _engines else 2.0) else "cpu"


engine(resolve(args.device))
print(f"model {args.ckpt} (step {STEP}, {N_PARAMS / 1e6:.0f}M params, context {CTX}) ready in "
      f"{time.time() - t0:.1f}s" + (f" | GPU {GPU_NAME}, {gpu_free_gb():.1f}GB free" if HAS_CUDA else " | no GPU"),
      flush=True)

DEFAULTS = dict(temperature=0.6, top_p=0.9, top_k=50, repetition_penalty=1.1, max_tokens=512)
LIMITS = dict(temperature=(0.0, 1.5), top_p=(0.05, 1.0), top_k=(0, 200), repetition_penalty=(1.0, 1.5),
              max_tokens=(16, args.max_tokens))

# ------------------------------------------------------------------ one GPU: a fair FIFO queue
_q_lock = threading.Condition()
_queue = deque()
_rate = {}


def rate_ok(ip):
    now = time.time()
    hist = [t for t in _rate.get(ip, []) if now - t < 60]
    if len(hist) >= args.rate:
        _rate[ip] = hist
        return False
    hist.append(now)
    _rate[ip] = hist
    return True


# ------------------------------------------------------------------ request handling
def clean_messages(raw):
    """Validate the conversation from the browser. Assistant turns may contain calculator calls
    ({"tool": expr}); their results are recomputed here, never taken from the client."""
    out = []
    if not isinstance(raw, list):
        raise ValueError("messages must be a list")
    for m in raw[-200:]:
        r, c = m.get("role"), m.get("content")
        if r not in ("system", "user", "assistant"):
            continue
        if r == "system" and out:
            continue
        if isinstance(c, str):
            c = c[:args.max_input_chars]
            if not c.strip():
                continue
            out.append({"role": r, "content": c})
        elif r == "assistant" and isinstance(c, list):
            parts = []
            for p in c[:64]:
                if isinstance(p, str):
                    parts.append(p[:args.max_input_chars])
                elif isinstance(p, dict) and isinstance(p.get("tool"), str):
                    res = calc(p["tool"])
                    parts.append({"tool": p["tool"][:200], "result": res if res is not None else "error"})
            if parts:
                out.append({"role": r, "content": parts})
    if not out or out[-1]["role"] != "user":
        raise ValueError("the last message must be from the user")
    return out


def fit(messages, max_new):
    """Prompt ids that leave room for the reply; drops the oldest exchanges (keeps the system prompt)."""
    room = min(max_new, CTX // 2)
    msgs = list(messages)
    while True:
        ids = fmt.prompt_ids(msgs)
        if len(ids) + room <= CTX:
            return ids, len(messages) - len(msgs)
        first = 1 if msgs[0]["role"] == "system" else 0
        if len(msgs) - first <= 1:
            return ids[-(CTX - room):], len(messages) - len(msgs)
        del msgs[first:first + 2]


def sampling_from(req):
    s = {}
    for k, (lo, hi) in LIMITS.items():
        v = req.get(k, DEFAULTS[k])
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = DEFAULTS[k]
        s[k] = min(hi, max(lo, v))
    s["top_k"], s["max_tokens"] = int(s["top_k"]), int(s["max_tokens"])
    return s


STATIC = {}


def static(name, ctype):
    """gzip once, serve with an ETag; re-read when the file changes (handy while editing the page)."""
    path = os.path.join(ROOT, "app", "web", name)
    mt = os.path.getmtime(path)
    hit = STATIC.get(name)
    if not hit or hit[0] != mt:
        raw = open(path, "rb").read()
        hit = (mt, raw, gzip.compress(raw, 9), hashlib.sha1(raw).hexdigest()[:16], ctype)
        STATIC[name] = hit
    return hit


class Handler(BaseHTTPRequestHandler):
    server_version = "DeluGPT"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt_, *a):
        pass

    def _ip(self):
        return self.client_address[0]

    def _authed(self):
        if not args.key:
            return True
        return hmac.compare_digest(self.headers.get("X-Key", ""), args.key)

    def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        files = {"/": ("index.html", "text/html; charset=utf-8"), "/favicon.svg": ("favicon.svg", "image/svg+xml")}
        if path in files:
            mt, raw, gz, etag, ctype = static(*files[path])
            if self.headers.get("If-None-Match") == etag:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            use_gz = "gzip" in self.headers.get("Accept-Encoding", "")
            extra = {"ETag": etag, "Cache-Control": "no-cache",
                     "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                                "script-src 'self' 'unsafe-inline'; img-src 'self' data:"}
            if use_gz:
                extra["Content-Encoding"] = "gzip"
                extra["Vary"] = "Accept-Encoding"
            self._send(200, gz if use_gz else raw, ctype, extra)
        elif path == "/api/info":
            self._send(200, {"step": STEP, "params": N_PARAMS, "context": CTX, "has_cuda": HAS_CUDA, "gpu": GPU_NAME,
                             "auto_device": resolve("auto"), "default_device": args.device,
                             "loaded": sorted(_engines), "defaults": DEFAULTS,
                             "limits": LIMITS, "key_required": bool(args.key), "queue": len(_queue)})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.split("?")[0] != "/api/chat":
            return self._send(404, {"error": "not found"})
        if not self._authed():
            return self._send(401, {"error": "비밀번호가 필요합니다."})
        n = int(self.headers.get("Content-Length", "0") or 0)
        if n > 4_000_000:
            return self._send(413, {"error": "too large"})
        try:
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            msgs = clean_messages(req.get("messages"))
        except Exception as e:  # noqa: BLE001
            return self._send(400, {"error": f"bad request: {e}"})
        if not rate_ok(self._ip()):
            return self._send(429, {"error": "요청이 너무 많아요. 잠시 후 다시 시도해 주세요."})
        s = sampling_from(req)
        want = req.get("device") if req.get("device") in ("auto", "cuda", "cpu") else args.device

        # streamed NDJSON, chunked so the connection can stay open
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def emit(ev):
            b = (json.dumps(ev, ensure_ascii=False) + "\n").encode("utf-8")
            self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
            self.wfile.flush()

        ticket = object()
        with _q_lock:
            if len(_queue) >= args.max_queue:
                emit({"type": "error", "error": "서버가 바빠요. 잠시 후 다시 시도해 주세요."})
                self.wfile.write(b"0\r\n\r\n")
                return
            _queue.append(ticket)
        try:
            last = None
            with _q_lock:
                while _queue[0] is not ticket:
                    pos = list(_queue).index(ticket)
                    if pos != last:
                        emit({"type": "queue", "position": pos})
                        last = pos
                    _q_lock.wait(timeout=1.0)
            # ---- our turn
            dev = resolve(want)
            if dev not in _engines:
                emit({"type": "loading", "device": dev})
            try:
                gen = engine(dev)
            except RuntimeError as e:  # e.g. out of GPU memory while training: fall back to the CPU
                if dev != "cuda":
                    raise
                print(f"  cuda engine failed ({e}); using the CPU", flush=True)
                torch.cuda.empty_cache()
                dev, gen = "cpu", engine("cpu")
            ids, dropped = fit(msgs, s["max_tokens"])
            emit({"type": "start", "prompt_tokens": len(ids), "dropped_messages": dropped, "device": dev})
            t_start = time.time()
            first, n_tok, reason, prefill = None, 0, "stop", 0
            sampling = dict(temperature=s["temperature"], top_k=s["top_k"], top_p=s["top_p"],
                            repetition_penalty=s["repetition_penalty"], exempt=EXEMPT)
            with torch.inference_mode():
                for ev in chat_stream(gen, fmt, ids, s["max_tokens"], **sampling):
                    prefill += getattr(gen, "prefilled", 0) if first is None else 0
                    if first is None:
                        first = time.time() - t_start
                    if ev[0] == "text":
                        emit({"type": "delta", "text": ev[1]})
                    elif ev[0] == "tool":
                        emit({"type": "tool", "expr": ev[1], "result": ev[2]})
                    else:
                        n_tok, reason = len(ev[1]), ev[2]
            dt = time.time() - t_start
            emit({"type": "done", "tokens": n_tok, "reason": reason, "seconds": round(dt, 2),
                  "first_token_ms": round((first or 0) * 1000), "tok_s": round(n_tok / max(dt, 1e-6), 1),
                  "prefilled": prefill, "device": dev})
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # the browser stopped reading: generation stops here, the GPU is free for the next one
        finally:
            with _q_lock:
                if ticket in _queue:
                    _queue.remove(ticket)
                _q_lock.notify_all()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64
    # On Windows SO_REUSEADDR lets a second server bind a port that is already in use, and the old one
    # keeps answering. Refuse instead, so "port in use" is reported.
    allow_reuse_address = os.name != "nt"


if __name__ == "__main__":
    srv = Server((args.host, args.port), Handler)
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{args.port}"
    print(f"DeluGPT chat on {url}" + (" (password required)" if args.key else ""), flush=True)
    if args.host == "0.0.0.0" and not args.key:
        print("warning: open to the network without --key", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
