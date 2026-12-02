"""
Long-document data for extending the context from 2048 to 4096 tokens (no download: it is cut out of the
already tokenized pretraining shards).

  .\.venv\Scripts\python.exe prepare/prepare_long.py            # -> data/tokens_long/

A context of 4096 only teaches something when the window holds one long document; most web pages are
shorter than 2048 tokens, so documents of at least --min_len tokens are copied into their own shards
(train_long_<src>_*.bin). Documents of at least 4096 tokens from the validation files, never trained on,
become held-out sets (heldout_long_<src>.bin) for checking that the model really uses the longer context.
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

from gpt.data import write_shard

OUT = "data/tokens_long"
BOS = 0  # <|bos|> starts every document

# source -> (shard patterns, token budget)
SOURCES = {
    "ko":     (["data/tokens/train_ko_*.bin"], 160e6),
    "en":     (["data/tokens/train_en_*.bin"], 110e6),
    "kowiki": (["data/tokens/train_kowiki_*.bin"], 60e6),
    "enwiki": (["data/tokens_extra/train_enwiki_*.bin"], 70e6),
    "math":   (["data/tokens/train_math_*.bin"], 50e6),
}
HELDOUT = {"ko": "data/tokens/val_ko.bin", "en": "data/tokens/val_en.bin", "kowiki": "data/tokens/val_kowiki.bin",
           "math": "data/tokens/val_math.bin", "enwiki": "data/tokens_extra/heldout_enwiki.bin"}


def long_docs(arr, min_len):
    """(start, end) of documents with at least min_len tokens."""
    b = np.flatnonzero(arr == BOS)
    if len(b) == 0:
        return []
    ends = np.append(b[1:], len(arr))
    keep = (ends - b) >= min_len
    return list(zip(b[keep], ends[keep]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_len", type=int, default=2500)
    ap.add_argument("--shard_tokens", type=float, default=1e8)
    ap.add_argument("--max_doc", type=int, default=32768, help="longer documents are cut (books etc.)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    stats = {}
    for name, (pats, budget) in SOURCES.items():
        files = sorted(f for p in pats for f in glob.glob(p))
        quota = budget / len(files)  # spread over all shards
        buf, n_buf, k, total, ndocs = [], 0, 0, 0, 0
        for f in files:
            arr = np.memmap(f, dtype=np.uint16, mode="r")
            got = 0
            for s, e in long_docs(arr, args.min_len):
                e = min(e, s + args.max_doc)
                buf.append(np.array(arr[s:e]))
                n_buf += e - s
                got += e - s
                ndocs += 1
                if n_buf >= args.shard_tokens:
                    write_shard(os.path.join(OUT, f"train_long_{name}_{k:03d}.bin"), np.concatenate(buf))
                    total += n_buf
                    buf, n_buf, k = [], 0, k + 1
                if got >= quota:
                    break
        if buf:
            write_shard(os.path.join(OUT, f"train_long_{name}_{k:03d}.bin"), np.concatenate(buf))
            total += n_buf
        ho = HELDOUT.get(name)
        n_ho = 0
        if ho and os.path.exists(ho):
            arr = np.memmap(ho, dtype=np.uint16, mode="r")
            docs = [np.array(arr[s:min(e, s + args.max_doc)]) for s, e in long_docs(arr, 4097)]
            if docs:
                h = np.concatenate(docs)
                write_shard(os.path.join(OUT, f"heldout_long_{name}.bin"), h)
                n_ho = len(h)
        stats[name] = {"tokens": int(total), "docs": ndocs, "heldout_tokens": n_ho}
        print(f"{name:7s} {total / 1e6:7.1f}M tokens in {ndocs:,} docs (>= {args.min_len} tok) | "
              f"held-out {n_ho / 1e6:.2f}M tokens", flush=True)
    json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
