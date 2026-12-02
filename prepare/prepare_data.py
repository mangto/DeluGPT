"""
Download pretraining text, train the tokenizer, and tokenize into uint16 shards.

  python prepare/prepare_data.py tokenizer          # downloads 1 parquet per source, trains tokenizer/tokenizer.json
  python prepare/prepare_data.py tokenize           # downloads + tokenizes up to the token targets (resumable)
  python prepare/prepare_data.py kobook             # Korean book corpus (AI Hub, data/raw/kobook) -> data/tokens_extra
  python prepare/prepare_data.py extra              # extra English (Wikipedia, more Cosmopedia) -> data/tokens_extra

Sources (default targets, ~9.0B tokens total):
  en      HuggingFaceFW/fineweb-edu    sample/10BT      3.5B  educational-quality English web
  ko      HuggingFaceFW/fineweb-2      kor_Hang         3.6B  filtered Korean web
  kowiki  wikimedia/wikipedia          20231101.ko      all   Korean Wikipedia (~0.3B)
  math    HuggingFaceTB/finemath       finemath-4plus   0.9B  high-quality math web pages
  cosmo   HuggingFaceTB/smollm-corpus  cosmopedia-v2    0.5B  synthetic textbooks (science etc.)
  arith   generated locally (gpt/arith.py)              0.2B  verified arithmetic worksheets

Added at step 10k (data/tokens_extra, mixed in by train/pretrain.py --mix; held-out docs are heldout_*.bin so
the original val_*.bin set, and therefore the val loss curve, stays comparable):
  kobook      AI Hub 029 book corpus, non-literature (KDC != 8xx)
  kobook_lit  same corpus, literature (KDC 8xx), capped
  enwiki      wikimedia/wikipedia 20231101.en
  cosmo       more Cosmopedia-v2 files (continuing after the ones already in data/tokens)
"""
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _ROOT)  # the gpt package lives in the project root
_os.chdir(_ROOT)  # data/, ckpt/, tokenizer/ are relative to the project root
import argparse
import functools
import glob
import io
import json
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from gpt import arith
from gpt.data import write_shard
from gpt.tokenizer import load_tokenizer, train_tokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

SOURCES = {
    "en": ("HuggingFaceFW/fineweb-edu", "sample/10BT/"),
    "ko": ("HuggingFaceFW/fineweb-2", "data/kor_Hang/train/"),
    "kowiki": ("wikimedia/wikipedia", "20231101.ko/"),
    "math": ("HuggingFaceTB/finemath", "finemath-4plus/"),
    "cosmo": ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/"),
    "enwiki": ("wikimedia/wikipedia", "20231101.en/"),
}
RAW = "data/raw"
TOK_DIR = "data/tokens"
EXTRA_DIR = "data/tokens_extra"
KOBOOK_RAW = "data/raw/kobook"
TOKENIZER_PATH = "tokenizer/tokenizer.json"


@functools.lru_cache(maxsize=None)
def list_files(src):
    repo, prefix = SOURCES[src]
    files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset")
             if f.startswith(prefix) and f.endswith(".parquet")]
    return repo, sorted(files)


def fetch(src, i):
    repo, files = list_files(src)
    if i >= len(files):
        return None
    return hf_hub_download(repo, files[i], repo_type="dataset", local_dir=os.path.join(RAW, src))


def iter_texts(path, batch_rows=4096):
    pf = pq.ParquetFile(path)
    try:
        for batch in pf.iter_batches(batch_size=batch_rows, columns=["text"]):
            yield batch.column(0).to_pylist()
    finally:
        pf.close()  # Windows can't delete a file that is still open


def doc_batches(src, fi):
    """Batches of documents for file index fi of a source (arith: one endless generated stream)."""
    if src == "arith":
        return arith.iter_docs(seed=1234), None
    path = fetch(src, fi)
    return iter_texts(path), path


# ---------------------------------------------------------------- tokenizer
def cmd_tokenizer(args):
    budget = {"en": args.chars_en, "ko": args.chars_ko, "kowiki": args.chars_kowiki,
              "math": args.chars_math, "cosmo": args.chars_cosmo, "arith": args.chars_arith}
    its = {s: doc_batches(s, 0)[0] for s in budget}

    def gen():
        # interleave sources batch by batch so the merges see a mix
        live = dict(its)
        used = {s: 0 for s in budget}
        while live:
            for s in list(live):
                try:
                    texts = next(live[s])
                except StopIteration:
                    del live[s]
                    continue
                for t in texts:
                    if used[s] >= budget[s]:
                        break
                    used[s] += len(t)
                    yield t
                if used[s] >= budget[s]:
                    del live[s]
        print("tokenizer training chars:", used)

    t0 = time.time()
    tok = train_tokenizer(gen(), vocab_size=args.vocab_size)
    os.makedirs(os.path.dirname(TOKENIZER_PATH), exist_ok=True)
    tok.save(TOKENIZER_PATH)
    print(f"saved {TOKENIZER_PATH} (vocab {tok.get_vocab_size()}) in {time.time()-t0:.0f}s")
    for s in budget:  # compression report on a fresh batch
        texts = next(doc_batches(s, 0)[0])[-200:]
        n_chars = sum(len(t) for t in texts)
        n_tok = sum(len(e.ids) for e in tok.encode_batch(texts))
        print(f"  {s:7s} chars/token = {n_chars / n_tok:.2f}")


# ---------------------------------------------------------------- tokenize
def encode_docs(tok, texts, bos):
    enc = tok.encode_batch_fast(texts) if hasattr(tok, "encode_batch_fast") else tok.encode_batch(texts)
    return [np.array([bos] + e.ids, dtype=np.uint16) for e in enc]


def tokenize_source(tok, src, target, val_docs, shard_tokens, keep_raw, tok_dir=TOK_DIR, val_name=None,
                    start_file=0):
    """Tokenize files of `src` until `target` tokens. Resumable via progress_{src}.json in tok_dir."""
    bos = tok.token_to_id("<|bos|>")
    os.makedirs(tok_dir, exist_ok=True)
    val_name = val_name or f"val_{src}.bin"
    prog_path = os.path.join(tok_dir, f"progress_{src}.json")
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {"files_done": start_file, "tokens": 0}
    n_files = 1 if src == "arith" else len(list_files(src)[1])
    # Download the next file in a background thread while this one is being tokenized
    # (tokenization itself is already multi-threaded inside the Rust tokenizer).
    pool = ThreadPoolExecutor(1) if src != "arith" else None
    prefetch = {}
    while prog["tokens"] < target and prog["files_done"] < n_files:
        fi = prog["files_done"]
        t0 = time.time()
        if pool is None:
            batches, path = doc_batches(src, fi)
        else:
            path = (prefetch.pop(fi) if fi in prefetch else pool.submit(fetch, src, fi)).result()
            if fi + 1 < n_files:
                prefetch[fi + 1] = pool.submit(fetch, src, fi + 1)
            batches = iter_texts(path)
        t_dl = time.time() - t0
        buf, buf_n, part, made = [], 0, 0, 0
        val_parts, n_seen = [], 0
        stop = False

        def flush():
            nonlocal buf, buf_n, part
            if buf_n:
                write_shard(os.path.join(tok_dir, f"train_{src}_{fi:04d}_{part:02d}.bin"), np.concatenate(buf))
                part += 1
                buf, buf_n = [], 0

        for texts in batches:
            if fi == start_file and n_seen < val_docs:  # first docs of the first file are held out
                k = min(val_docs - n_seen, len(texts))
                val_parts += encode_docs(tok, texts[:k], bos)
                texts, n_seen = texts[k:], n_seen + k
                if n_seen >= val_docs:
                    write_shard(os.path.join(tok_dir, val_name), np.concatenate(val_parts))
                if not texts:
                    continue
            for arr in encode_docs(tok, texts, bos):
                buf.append(arr)
                buf_n += len(arr)
                made += len(arr)
            if buf_n >= shard_tokens:
                flush()
            if prog["tokens"] + made >= target:
                stop = True
                break
        flush()
        prog["files_done"] += 1
        prog["tokens"] += made
        json.dump(prog, open(prog_path, "w"))
        dt = time.time() - t0
        print(f"[{src}] file {fi+1}/{n_files}: +{made/1e6:.0f}M tok "
              f"(total {prog['tokens']/1e9:.2f}B / {target/1e9:.2f}B) dl {t_dl:.0f}s, all {dt:.0f}s", flush=True)
        batches.close()
        if path and not keep_raw and fi > start_file:
            try:
                os.remove(path)
            except OSError as e:
                print(f"  (could not delete {path}: {e})")
        if stop:
            break
    if pool is not None:  # a prefetched file that is no longer needed
        for f in prefetch.values():
            try:
                p = f.result()
                if p and not keep_raw:
                    os.remove(p)
            except Exception:
                pass
        pool.shutdown()


# ---------------------------------------------------------------- Korean books (AI Hub 029)
# Each *_DATA.tsv line: sentence id (BOOK_CORPUS_<kdc>.<paragraph>.<sentence>), text, cleaned text,
# word count, char count, noise ratio. In the regular files the paragraphs are shuffled across books
# (copyright), so each paragraph becomes its own document. The "unscramble" archives hold whole books in
# their original order; they are written as long documents, and their sentences are removed from the
# shuffled files (which contain the same books) to avoid duplicates.
BOILERPLATE = re.compile(r"저작권|무단\s*전재|무단\s*복제|ISBN|펴낸\s*곳|펴낸\s*이|발행\s*처|발행\s*인|출판\s*등록|"
                         r"정가|값\s*[\d,]+\s*원|copyright|all rights reserved", re.I)


def is_literature(kdc):
    return kdc.startswith("8")


def kobook_members():
    """{kdc: [(zip_path, member, ordered)]}, unscramble (ordered) members first."""
    out = {}
    for zp in sorted(glob.glob(os.path.join(KOBOOK_RAW, "**", "*.zip"), recursive=True)):
        if not os.path.basename(zp).startswith(("TS_", "VS_")):  # raw text only (TL_/VL_ = same text + labels)
            continue
        ordered = "unscramble" in os.path.basename(zp)
        for m in zipfile.ZipFile(zp).namelist():
            if m.endswith("_DATA.tsv"):
                kdc = os.path.basename(m).split("_")[0]
                out.setdefault(kdc, []).append((zp, m, ordered))
    for v in out.values():
        v.sort(key=lambda t: not t[2])
    return out


def kobook_paragraphs(zp, member):
    """Yield the sentences of each paragraph in one TSV, dropping noisy and boilerplate sentences."""
    cur, sents = None, []
    with zipfile.ZipFile(zp).open(member) as fh:
        for line in io.TextIOWrapper(fh, encoding="utf-8", errors="replace"):
            c = line.rstrip("\n").split("\t")
            if len(c) < 2:
                continue
            pid = c[0].rsplit(".", 1)[0]
            if pid != cur:
                if sents:
                    yield sents
                cur, sents = pid, []
            text = c[1].strip()
            try:
                noise = float(c[5]) if len(c) > 5 else 0.0
            except ValueError:
                noise = 0.0
            if text and noise <= 0.3 and not BOILERPLATE.search(text):
                sents.append(text)
    if sents:
        yield sents


class ShardWriter:
    """Writes train_<name>_NNNN.bin shards; every heldout_every-th doc (up to heldout_docs) goes to
    heldout_<name>.bin instead."""

    def __init__(self, tok_dir, name, shard_tokens, heldout_docs=0, heldout_every=200):
        self.dir, self.name, self.shard_tokens = tok_dir, name, shard_tokens
        self.buf, self.n_buf, self.part, self.tokens, self.docs = [], 0, 0, 0, 0
        self.held, self.held_max, self.held_every = [], heldout_docs, heldout_every

    def add(self, arrs):
        for a in arrs:
            self.docs += 1
            if len(self.held) < self.held_max and self.docs % self.held_every == 0:
                self.held.append(a)
                continue
            self.buf.append(a)
            self.n_buf += len(a)
            self.tokens += len(a)
            if self.n_buf >= self.shard_tokens:
                self.flush()

    def flush(self):
        if self.n_buf:
            write_shard(os.path.join(self.dir, f"train_{self.name}_{self.part:04d}.bin"), np.concatenate(self.buf))
            self.part += 1
            self.buf, self.n_buf = [], 0

    def close(self):
        self.flush()
        if self.held:
            write_shard(os.path.join(self.dir, f"heldout_{self.name}.bin"), np.concatenate(self.held))


def cmd_kobook(args):
    tok = load_tokenizer(TOKENIZER_PATH)
    bos = tok.token_to_id("<|bos|>")
    os.makedirs(EXTRA_DIR, exist_ok=True)
    if glob.glob(os.path.join(EXTRA_DIR, "train_kobook*")):
        raise SystemExit("data/tokens_extra already has kobook shards; delete them to redo")
    members = kobook_members()
    # four sources so their shares can be set separately: whole books (long, coherent text) vs shuffled
    # single paragraphs, each for non-literature and literature
    caps = {"kobook_books": args.cap_nonlit, "kobook": args.cap_nonlit,
            "kobook_lit_books": args.cap_lit, "kobook_lit": args.cap_lit}
    writers = {k: ShardWriter(EXTRA_DIR, k, int(args.shard_tokens), heldout_docs=1000 if "books" in k else 2000,
                              heldout_every=50 if "books" in k else 200) for k in caps}
    stats = {}
    # literature: the huge Korean-literature class (810) last, so the cap leaves room for the others
    order = sorted(members, key=lambda k: (is_literature(k), k == "810", k))
    t0 = time.time()
    for kdc in order:
        lit = is_literature(kdc)
        seen_sent, seen_par = set(), set()
        st = stats.setdefault(kdc, {"book_docs": 0, "para_docs": 0, "dup": 0, "book_tokens": 0, "para_tokens": 0})
        for zp, m, ordered in members[kdc]:
            cat = ("kobook_lit" if lit else "kobook") + ("_books" if ordered else "")
            w = writers[cat]
            if w.tokens >= caps[cat]:
                continue
            tok_before = w.tokens
            docs, book = [], []

            def emit(force=False):
                if docs and (force or len(docs) >= 2000):
                    w.add(np.array([bos] + e.ids, dtype=np.uint16) for e in tok.encode_batch_fast(docs))
                    docs.clear()

            for sents in kobook_paragraphs(zp, m):
                if w.tokens >= caps[cat]:
                    break
                if ordered:  # whole books: ~6000-char documents of consecutive paragraphs
                    for t in sents:
                        if len(t) >= 25:
                            seen_sent.add(hash(t))
                    book.append(" ".join(sents))
                    if sum(len(p) for p in book) >= 6000:
                        docs.append("\n".join(book))
                        book = []
                        st["book_docs"] += 1
                else:
                    para = " ".join(sents)
                    if len(para) < 40:
                        continue
                    h = hash(para)
                    long = [t for t in sents if len(t) >= 25]
                    if h in seen_par or (long and sum(hash(t) in seen_sent for t in long) * 2 >= len(long)):
                        st["dup"] += 1
                        continue
                    seen_par.add(h)
                    docs.append(para)
                    st["para_docs"] += 1
                emit()
            if book:
                docs.append("\n".join(book))
                st["book_docs"] += 1
            emit(force=True)
            st["book_tokens" if ordered else "para_tokens"] += w.tokens - tok_before
        print(f"kdc {kdc}{' (lit)' if lit else ''}: books +{st['book_tokens']/1e6:.0f}M tok ({st['book_docs']} docs), "
              f"paragraphs +{st['para_tokens']/1e6:.0f}M tok ({st['para_docs']} docs, {st['dup']} dup skipped) | totals "
              + ", ".join(f"{k} {v.tokens/1e9:.3f}B" for k, v in writers.items()) + f" | {time.time()-t0:.0f}s",
              flush=True)
    for w in writers.values():
        w.close()
    summary = {k: {"tokens": w.tokens, "docs": w.docs, "heldout_docs": len(w.held)} for k, w in writers.items()}
    json.dump({"summary": summary, "per_kdc": stats}, open(os.path.join(EXTRA_DIR, "kobook_stats.json"), "w"),
              ensure_ascii=False, indent=1)
    print("done:", summary)


def cmd_extra(args):
    """More English: Wikipedia (facts) and further Cosmopedia files, into data/tokens_extra."""
    tok = load_tokenizer(TOKENIZER_PATH)
    if args.enwiki_tokens > 0:
        tokenize_source(tok, "enwiki", int(args.enwiki_tokens), 2000, int(args.shard_tokens), False,
                        tok_dir=EXTRA_DIR, val_name="heldout_enwiki.bin")
    if args.cosmo_tokens > 0:
        done = json.load(open(os.path.join(TOK_DIR, "progress_cosmo.json")))["files_done"]
        tokenize_source(tok, "cosmo", int(args.cosmo_tokens), 2000, int(args.shard_tokens), False,
                        tok_dir=EXTRA_DIR, val_name="heldout_cosmo.bin", start_file=done)


def cmd_tokenize(args):
    tok = load_tokenizer(TOKENIZER_PATH)
    targets = [("arith", args.arith_tokens), ("kowiki", args.kowiki_tokens), ("ko", args.ko_tokens),
               ("en", args.en_tokens), ("math", args.math_tokens), ("cosmo", args.cosmo_tokens)]
    for src, target in targets:
        if target > 0:
            tokenize_source(tok, src, int(target), args.val_docs, int(args.shard_tokens), args.keep_raw)
    total = sum(os.path.getsize(os.path.join(TOK_DIR, f)) // 2
                for f in os.listdir(TOK_DIR) if f.startswith("train_"))
    print(f"done: {total/1e9:.2f}B training tokens in {TOK_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("tokenizer")
    a.add_argument("--vocab_size", type=int, default=32768)
    a.add_argument("--chars_en", type=int, default=180_000_000)
    a.add_argument("--chars_ko", type=int, default=150_000_000)
    a.add_argument("--chars_kowiki", type=int, default=50_000_000)
    a.add_argument("--chars_math", type=int, default=50_000_000)
    a.add_argument("--chars_cosmo", type=int, default=30_000_000)
    a.add_argument("--chars_arith", type=int, default=5_000_000)
    b = sub.add_parser("tokenize")
    b.add_argument("--en_tokens", type=float, default=3.5e9)
    b.add_argument("--ko_tokens", type=float, default=3.6e9)
    b.add_argument("--kowiki_tokens", type=float, default=1.0e9)  # caps at full Korean Wikipedia
    b.add_argument("--math_tokens", type=float, default=0.9e9)
    b.add_argument("--cosmo_tokens", type=float, default=0.5e9)
    b.add_argument("--arith_tokens", type=float, default=0.2e9)
    b.add_argument("--val_docs", type=int, default=2000)
    b.add_argument("--shard_tokens", type=float, default=2e8)
    b.add_argument("--keep_raw", action="store_true")
    c = sub.add_parser("kobook")
    c.add_argument("--cap_nonlit", type=float, default=2.0e9)
    c.add_argument("--cap_lit", type=float, default=0.45e9)
    c.add_argument("--shard_tokens", type=float, default=2e8)
    d = sub.add_parser("extra")
    d.add_argument("--enwiki_tokens", type=float, default=0.45e9)
    d.add_argument("--cosmo_tokens", type=float, default=0.35e9)
    d.add_argument("--shard_tokens", type=float, default=2e8)
    args = ap.parse_args()
    {"tokenizer": cmd_tokenizer, "tokenize": cmd_tokenize, "kobook": cmd_kobook, "extra": cmd_extra}[args.cmd](args)
