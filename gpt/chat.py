"""
Chat format shared by SFT data preparation, SFT training and chat inference.

A conversation is a list of messages {"role": "system"|"user"|"assistant", "content": ...}. An assistant
content is either a string or a list of parts, where a part is a string (text) or
{"tool": "12*2", "result": "24"} (a calculator call). Rendered tokens:

  <|bos|>
  <|system_start|> ... <|system_end|>                     (optional)
  <|user_start|> ... <|user_end|>
  <|assistant_start|> text <|tool_start|>12*2<|tool_end|>24 text <|assistant_end|>
  <|user_start|> ...

Only what the assistant writes is trained (mask 1): its text, the tool call and <|assistant_end|>. The
tool result (24) is written by the calculator at inference time, so it is in the context but not trained.
"""
import ast
import math
import operator
import re

SPECIALS = ["<|bos|>", "<|pad|>", "<|system_start|>", "<|system_end|>", "<|user_start|>", "<|user_end|>",
            "<|assistant_start|>", "<|assistant_end|>", "<|tool_start|>", "<|tool_end|>"]


def clean(s: str) -> str:
    """Text must never contain special-token strings (a user could type them)."""
    for t in SPECIALS:
        if t in s:
            s = s.replace(t, t.replace("|", ""))
    return s


# ------------------------------------------------------------------ calculator tool
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UN = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _ev(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return n.value
    if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
        return _UN[type(n.op)](_ev(n.operand))
    if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
        a, b = _ev(n.left), _ev(n.right)
        if isinstance(n.op, ast.Pow) and (abs(b) > 64 or abs(a) > 1e6):
            raise ValueError("too large")
        return _BIN[type(n.op)](a, b)
    raise ValueError("unsupported")


def fmt_number(v) -> str:
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError("not finite")
        if v.is_integer() and abs(v) < 1e15:
            return str(int(v))
        s = f"{v:.6f}".rstrip("0").rstrip(".")
        return s if s not in ("", "-0") else f"{v:.3g}"
    return str(v)


def calc(expr: str):
    """Safe arithmetic: numbers, + - * / // % ** and parentheses. Returns a string, or None if invalid."""
    e = expr.replace("×", "*").replace("÷", "/").replace("^", "**").replace(",", "").replace(" ", "")
    if not e or len(e) > 200 or not re.fullmatch(r"[0-9.+\-*/%()]+", e):
        return None
    try:
        v = _ev(ast.parse(e, mode="eval").body)
        if abs(v) > 1e18:
            return None
        return fmt_number(v)
    except Exception:
        return None


# ------------------------------------------------------------------ rendering
class ChatFormat:
    def __init__(self, tok):
        g = tok.token_to_id
        self.tok = tok
        self.bos, self.pad = g("<|bos|>"), g("<|pad|>")
        self.sys_s, self.sys_e = g("<|system_start|>"), g("<|system_end|>")
        self.usr_s, self.usr_e = g("<|user_start|>"), g("<|user_end|>")
        self.ast_s, self.ast_e = g("<|assistant_start|>"), g("<|assistant_end|>")
        self.tool_s, self.tool_e = g("<|tool_start|>"), g("<|tool_end|>")
        self.special_ids = {self.bos, self.pad, self.sys_s, self.sys_e, self.usr_s, self.usr_e,
                            self.ast_s, self.ast_e, self.tool_s, self.tool_e}

    def enc(self, s):
        return self.tok.encode(clean(s)).ids if s else []

    def plan(self, messages):
        """Flatten a conversation into [(kind, payload, mask)], kind 'tok' (payload = id) or 'text'.
        Text pieces are encoded later (in batches during data preparation)."""
        out = [("tok", self.bos, 0)]
        for m in messages:
            r, c = m["role"], m["content"]
            if r == "system":
                out += [("tok", self.sys_s, 0), ("text", c, 0), ("tok", self.sys_e, 0)]
            elif r == "user":
                out += [("tok", self.usr_s, 0), ("text", c, 0), ("tok", self.usr_e, 0)]
            elif r == "assistant":
                out.append(("tok", self.ast_s, 0))
                for part in ([c] if isinstance(c, str) else c):
                    if isinstance(part, str):
                        out.append(("text", part, 1))
                    else:
                        out += [("tok", self.tool_s, 1), ("text", part["tool"], 1), ("tok", self.tool_e, 1),
                                ("text", part["result"], 0)]
                out += [("tok", self.ast_e, 1), ("turn_end", None, 0)]
            else:
                raise ValueError(f"unknown role {r}")
        return out

    def render(self, messages, encoded=None):
        """-> (ids, mask, turn_ends). turn_ends = lengths after each assistant turn (for truncation)."""
        plan = self.plan(messages)
        texts = [p for k, p, _ in plan if k == "text"]
        enc = encoded if encoded is not None else [self.enc(t) for t in texts]
        ids, mask, ends, j = [], [], [], 0
        for k, p, mk in plan:
            if k == "tok":
                ids.append(p); mask.append(mk)
            elif k == "text":
                e = enc[j]; j += 1
                ids += e; mask += [mk] * len(e)
            else:
                ends.append(len(ids))
        return ids, mask, ends

    def prompt_ids(self, messages):
        """Tokens of a conversation so far, ending with <|assistant_start|> (ready for generation)."""
        ids, _, _ = self.render(messages)
        return ids + [self.ast_s]


def chat_stream(gen, fmt: ChatFormat, ids, max_new_tokens=512, max_tools=8, **sampling):
    """Generate one assistant reply after `ids` (which must end with <|assistant_start|>).
    Yields ("text", piece), ("tool", expr, result) and finally ("end", reply_ids, reason), where
    reply_ids are the reply's tokens including the tool results and <|assistant_end|>."""
    from .tokenizer import StreamDecoder
    reply, n_new, tools = [], 0, 0
    stop = (fmt.ast_e, fmt.tool_e, fmt.bos, fmt.usr_s, fmt.ast_s)
    while True:
        dec = StreamDecoder(fmt.tok)
        in_tool, expr_ids, ended = False, [], None
        for t in gen.stream(list(ids) + reply, max_new_tokens - n_new, stop_ids=stop, **sampling):
            n_new += 1
            if t == fmt.tool_s:
                reply.append(t)
                in_tool, expr_ids = True, []
                continue
            if t == fmt.tool_e:
                reply.append(t)
                ended = "tool"
                break
            if t in (fmt.ast_e, fmt.bos, fmt.usr_s, fmt.ast_s):
                ended = "stop"
                break
            reply.append(t)
            if in_tool:
                expr_ids.append(t)
            elif t not in fmt.special_ids:
                piece = dec.push(t)
                if piece:
                    yield ("text", piece)
        if ended == "tool" and in_tool and tools < max_tools and n_new < max_new_tokens:
            expr = fmt.tok.decode(expr_ids)
            res = calc(expr)
            res = res if res is not None else "error"
            res_ids = fmt.enc(res)
            reply += res_ids
            tools += 1
            yield ("tool", expr, res)
            continue
        reason = "stop" if ended == "stop" else "length"
        yield ("end", reply + [fmt.ast_e], reason)
        return
