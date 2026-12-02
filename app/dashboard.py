"""
Live training dashboard: loss curves, learning rate, speed, ETA, GPU status, samples, and a prompt box.

  .\.venv\Scripts\python.exe app/dashboard.py            # opens http://127.0.0.1:8765 in the browser
  .\.venv\Scripts\python.exe app/dashboard.py --port 9000 --no_browser

Run it in a second PowerShell window while training. It only reads ckpt/base/log.jsonl, logs/pretrain.log and
ckpt/base/model.pt; it never touches the training process. The prompt box runs app/generate.py on the CPU
(safe while training) or the GPU (fast; use it when training is not running).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
os.chdir(ROOT)
sys.path.insert(0, ROOT)

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--out", default="ckpt/base", help="training output dir (log.jsonl, model.pt)")
ap.add_argument("--console_log", default="logs/pretrain.log")
ap.add_argument("--warmup_steps", type=int, default=200)
ap.add_argument("--warmdown_frac", type=float, default=0.3)
ap.add_argument("--final_lr_frac", type=float, default=0.05)
ap.add_argument("--no_browser", action="store_true")
args = ap.parse_args()

LOG_JSONL = os.path.join(args.out, "log.jsonl")
MODEL_PT = os.path.join(args.out, "model.pt")


def _cached(fn):
    """Re-run fn(path) only when the file's mtime/size changed."""
    cache = {}

    def wrapper(path):
        try:
            st = os.stat(path)
        except OSError:
            return fn(None)
        key = (st.st_mtime_ns, st.st_size)
        if cache.get("key") != key:
            cache["key"], cache["val"] = key, fn(path)
        return cache["val"]
    return wrapper


@_cached
def read_train_log(path):
    """log.jsonl -> one clean run. A record with step 1 starts a new run (earlier test runs are dropped);
    a step that goes backwards is a resume from a checkpoint, so the replayed steps replace the old ones."""
    recs, restarts = [], []
    if path:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # line being written right now
                s = r["step"]
                if s == 1:
                    recs, restarts = [], []
                elif recs and s <= recs[-1]["step"]:
                    while recs and recs[-1]["step"] >= s:
                        recs.pop()
                    restarts.append(s)
                elif recs and r["time"] - recs[-1]["time"] > 300:  # resumed exactly where it stopped
                    restarts.append(s)
                recs.append(r)
    out = {"step": [], "loss": [], "lr": [], "tps": [], "time": [], "val_step": [], "val_loss": [],
           "restarts": sorted(set(restarts))}
    for r in recs:
        out["step"].append(r["step"])
        out["loss"].append(round(r["loss"], 5))
        out["lr"].append(round(r["lr_mult"], 5))
        out["tps"].append(round(r["tok_s"]))
        out["time"].append(round(r["time"], 1))
        if "val_loss" in r:
            out["val_step"].append(r["step"])
            out["val_loss"].append(round(r["val_loss"], 5))
    return out


STEP_RE = re.compile(r"^step\s+(\d+)/(\d+) (?:.*?\|\s*MFU ([\d.]+)%)?")  # sft.log has no MFU
BATCH_RE = re.compile(r"^batch (\d+) tok .*?\| (\d+) steps for")


@_cached
def read_console_log(path):
    """pretrain.log -> generated samples per step, total steps, batch size, latest MFU."""
    info = {"samples": {}, "total_steps": None, "total_batch": None, "mfu": None}
    if not path:
        return info
    cur = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("step"):
                m = STEP_RE.match(line)
                if m:
                    cur = int(m.group(1))
                    info["total_steps"] = int(m.group(2))
                    info["mfu"] = float(m.group(3)) if m.group(3) else None
            elif line.startswith("  > ") and cur is not None:
                lst = info["samples"].setdefault(cur, [])
                if len(lst) >= 4:  # replayed after a resume: keep the newest set
                    lst.clear()
                lst.append(line[4:].rstrip("\n"))
            elif line.startswith("batch "):
                m = BATCH_RE.match(line)
                if m:
                    info["total_batch"], info["total_steps"] = int(m.group(1)), int(m.group(2))
    return info


_gpu = {"t": 0, "val": None}


def gpu_status():
    if time.time() - _gpu["t"] < 4:
        return _gpu["val"]
    q = "temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,fan.speed,name"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        t, u, mu, mt, p, fan, name = [x.strip() for x in out.split(",")]
        num = lambda x: float(x) if x.replace(".", "", 1).isdigit() else None
        val = {"temp": num(t), "util": num(u), "mem_used": num(mu), "mem_total": num(mt),
               "power": num(p), "fan": num(fan), "name": name}
    except Exception:
        val = None
    _gpu.update(t=time.time(), val=val)
    return val


def api_data():
    d = dict(read_train_log(LOG_JSONL))
    c = read_console_log(args.console_log)
    d.update(samples=c["samples"], total_steps=c["total_steps"] or 34333, total_batch=c["total_batch"] or 2**18,
             mfu=c["mfu"], warmup_steps=args.warmup_steps, warmdown_frac=args.warmdown_frac,
             final_lr_frac=args.final_lr_frac, gpu=gpu_status(), now=time.time())
    try:
        d["model_mtime"] = os.path.getmtime(MODEL_PT)
    except OSError:
        d["model_mtime"] = None
    d["chat_model"] = os.path.exists(SFT_MODEL)
    return d


# ------------------------------------------------------------------ prompt box
# Generation runs app/generate.py --jsonl in a separate process with the project's .venv python, so this
# server itself needs no torch, and a GPU run gives all of its VRAM back the moment it finishes.
VENV_PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
PY = VENV_PY if os.path.exists(VENV_PY) else sys.executable
_gen_lock = threading.Lock()


def stream_generate(req, send):
    """Run generate.py and relay its events; send() raises when the page disconnects (stop button)."""
    import tempfile
    prompt = str(req.get("prompt", ""))[:2000]
    n_tok = max(1, min(int(req.get("tokens", 100)), 400))
    temp = max(0.0, min(float(req.get("temperature", 0.7)), 2.0))
    n = max(1, min(int(req.get("n", 1)), 4))
    dev = "cuda" if req.get("device") == "cuda" else "cpu"
    rp = max(1.0, min(float(req.get("repetition_penalty", 1.2)), 2.0))
    ng = max(0, min(int(req.get("no_repeat_ngram", 4)), 10))
    top_p = max(0.05, min(float(req.get("top_p", 0.95)), 1.0))
    cmd = [PY, "-u", "app/generate.py", prompt, "--jsonl", "--device", dev, "--tokens", str(n_tok),
           "--temperature", str(temp), "--n", str(n), "--ckpt", MODEL_PT, "--repetition_penalty", str(rp),
           "--no_repeat_ngram", str(ng), "--top_p", str(top_p)]
    if dev == "cpu":
        cmd += ["--threads", str(max(1, (os.cpu_count() or 2) // 2))]  # leave CPU for the training data loader
    with _gen_lock:
        send({"type": "status", "text": f"{'GPU' if dev == 'cuda' else 'CPU'}에 모델 불러오는 중…"})
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        with tempfile.TemporaryFile() as err:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, env=env, cwd=ROOT)
            try:
                for line in p.stdout:
                    try:
                        ev = json.loads(line.decode("utf-8"))
                    except ValueError:
                        continue
                    send(ev)
                p.wait()
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
            if p.returncode:
                err.seek(0)
                tail = err.read().decode("utf-8", "replace").strip().splitlines()[-3:]
                send({"type": "error", "text": " / ".join(tail) or f"exit code {p.returncode}"})


SFT_MODEL = os.path.join(ROOT, "ckpt", "sft", "model.pt")


def _clean_messages(raw):
    """Keep only well-formed messages; assistant content may be a list of text / {tool, result} parts."""
    out = []
    for m in (raw if isinstance(raw, list) else [])[-40:]:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = [p if isinstance(p, str) else {"tool": str(p.get("tool", ""))[:200], "result": str(p.get("result", ""))[:100]}
                 for p in c if isinstance(p, str) or (isinstance(p, dict) and "tool" in p)]
        elif not isinstance(c, str):
            continue
        out.append({"role": m["role"], "content": c[:8000] if isinstance(c, str) else c})
    return out


def stream_chat(req, send):
    """Run chat.py --jsonl with the conversation on stdin and relay its events."""
    import tempfile
    if not os.path.exists(SFT_MODEL):
        send({"type": "error", "text": "대화 모델(ckpt/sft/model.pt)이 아직 없습니다. sft.py로 먼저 학습하세요."})
        return
    dev = "cuda" if req.get("device") == "cuda" else "cpu"
    cmd = [PY, "-u", "app/chat.py", "--jsonl", "--ckpt", SFT_MODEL, "--device", dev,
           "--max_tokens", str(max(16, min(int(req.get("max_tokens", 400)), 1024))),
           "--temperature", str(max(0.0, min(float(req.get("temperature", 0.6)), 2.0))),
           "--top_p", str(max(0.05, min(float(req.get("top_p", 0.9)), 1.0))),
           "--repetition_penalty", str(max(1.0, min(float(req.get("repetition_penalty", 1.1)), 2.0)))]
    system = str(req.get("system", ""))[:2000].strip()
    if system:
        cmd += ["--system", system]
    if dev == "cpu":
        cmd += ["--threads", str(max(1, (os.cpu_count() or 2) // 2))]
    body = json.dumps({"messages": _clean_messages(req.get("messages"))}, ensure_ascii=False).encode("utf-8")
    with _gen_lock:
        send({"type": "status", "text": f"{'GPU' if dev == 'cuda' else 'CPU'}에 대화 모델 불러오는 중…"})
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        with tempfile.TemporaryFile() as err:
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=env, cwd=ROOT)
            try:
                p.stdin.write(body)
                p.stdin.close()
                for line in p.stdout:
                    try:
                        ev = json.loads(line.decode("utf-8"))
                    except ValueError:
                        continue
                    send(ev)
                p.wait()
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
            if p.returncode:
                err.seek(0)
                tail = err.read().decode("utf-8", "replace").strip().splitlines()[-3:]
                send({"type": "error", "text": " / ".join(tail) or f"exit code {p.returncode}"})


# ------------------------------------------------------------------ http
class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        b = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(ROOT, "app", "web", "dashboard.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif self.path.startswith("/api/data"):
            self._send(200, json.dumps(api_data()), "application/json")
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path not in ("/api/generate", "/api/chat"):
            return self._send(404, "not found", "text/plain")
        run = stream_chat if self.path == "/api/chat" else stream_generate
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def send(ev):
            self.wfile.write(("data: " + json.dumps(ev, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.flush()
        try:
            run(req, send)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # the page pressed "stop" or was closed: stop generating
        except Exception as e:
            try:
                send({"type": "error", "text": f"{type(e).__name__}: {e}"})
            except OSError:
                pass

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    url = f"http://127.0.0.1:{args.port}"
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"dashboard: {url}  (Ctrl+C to stop; training keeps running)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
