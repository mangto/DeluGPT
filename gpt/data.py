"""Token shard loading. Shards are flat uint16 arrays; each document is prefixed with <|bos|>."""
import glob
import os

import numpy as np
import torch


class ShardedTokenLoader:
    """
    Splits every shard into non-overlapping (seq_len + 1)-token windows, shuffles all windows
    across all shards with a fixed seed, and walks through them. Fully deterministic, so resuming
    from a step count reproduces exactly the same data order.
    """

    def __init__(self, pattern, seq_len, batch_size, seed=1337, device="cuda"):
        self.files = sorted(glob.glob(pattern))
        if not self.files:
            raise FileNotFoundError(f"no shards match {pattern}")
        self.seq_len, self.batch_size, self.device = seq_len, batch_size, device
        self.maps = [np.memmap(f, dtype=np.uint16, mode="r") for f in self.files]
        counts = np.array([(len(m) - 1) // seq_len for m in self.maps], dtype=np.int64)
        self.cum = np.concatenate([[0], np.cumsum(counts)])
        self.n_windows = int(self.cum[-1])
        self.n_tokens = sum(len(m) for m in self.maps)
        self.perm = np.random.default_rng(seed).permutation(self.n_windows)
        self.pos = 0
        self.epoch = 0

    def state_dict(self):
        return {"pos": self.pos, "epoch": self.epoch}

    def load_state_dict(self, sd):
        self.pos, self.epoch = sd["pos"], sd["epoch"]

    def _window(self, w):
        f = int(np.searchsorted(self.cum, w, side="right") - 1)
        off = (w - self.cum[f]) * self.seq_len
        return self.maps[f][off: off + self.seq_len + 1]

    def next_batch(self):
        B, T = self.batch_size, self.seq_len
        buf = np.empty((B, T + 1), dtype=np.int64)
        for i in range(B):
            if self.pos >= self.n_windows:
                self.pos, self.epoch = 0, self.epoch + 1
            buf[i] = self._window(int(self.perm[self.pos]))
            self.pos += 1
        t = torch.from_numpy(buf)
        if self.device.startswith("cuda"):
            t = t.pin_memory().to(self.device, non_blocking=True)
        return t[:, :-1], t[:, 1:]


def _windows_index(files, seq_len):
    maps = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
    counts = np.array([(len(m) - 1) // seq_len for m in maps], dtype=np.int64)
    return maps, np.concatenate([[0], np.cumsum(counts)])


def legacy_unseen(pattern, seq_len, seed, pos):
    """Windows a ShardedTokenLoader(pattern, seed) has NOT yet served after `pos` windows (epoch 0),
    as {file path: sorted local window ids}."""
    files = sorted(glob.glob(pattern))
    _, cum = _windows_index(files, seq_len)
    n = int(cum[-1])
    seen = np.zeros(n, dtype=bool)
    seen[np.random.default_rng(seed).permutation(n)[:min(pos, n)]] = True
    return {f: np.flatnonzero(~seen[cum[i]:cum[i + 1]]) for i, f in enumerate(files)}


class _Source:
    """One data source: its own shuffled walk over (seq_len+1)-token windows. Epoch 0 serves `first`
    (e.g. windows not seen before the mixture started); later epochs reshuffle all windows."""

    def __init__(self, name, files, seq_len, seed, unseen=None):
        self.name, self.files, self.seq_len = name, files, seq_len
        self.maps, self.cum = _windows_index(files, seq_len)
        self.n_windows = int(self.cum[-1])
        self.n_tokens = sum(len(m) for m in self.maps)
        self.seed = seed
        if unseen is not None:
            first = np.concatenate([unseen[f] + self.cum[i] if f in unseen else np.arange(self.cum[i], self.cum[i + 1])
                                    for i, f in enumerate(files)])
            self.first = np.random.default_rng([seed, 0]).permutation(first)
        else:
            self.first = np.random.default_rng([seed, 0]).permutation(self.n_windows)
        self.pos, self.epoch, self._order = 0, 0, self.first

    def _set_order(self):
        self._order = self.first if self.epoch == 0 else \
            np.random.default_rng([self.seed, self.epoch]).permutation(self.n_windows)

    def next_window(self):
        if self.pos >= len(self._order):
            self.pos, self.epoch = 0, self.epoch + 1
            self._set_order()
        w = int(self._order[self.pos])
        self.pos += 1
        f = int(np.searchsorted(self.cum, w, side="right") - 1)
        off = (w - self.cum[f]) * self.seq_len
        return self.maps[f][off: off + self.seq_len + 1]


class MixtureLoader:
    """
    Draws every sequence from one of several sources with given weights (fraction of sequences, i.e. of
    tokens). Weights can change during training (set_weights). Deterministic and resumable: the source of
    sequence k is decided by an RNG seeded with (seed, k), and each source keeps its own position.

    `legacy` = {"pattern", "seed", "pos"} describes a plain ShardedTokenLoader run that came before; its
    already-served windows are skipped in epoch 0 of every source that owns those files.
    """

    def __init__(self, sources, seq_len, batch_size, weights, seed=2024, device="cuda", legacy=None):
        self.seq_len, self.batch_size, self.device, self.seed = seq_len, batch_size, device, seed
        self.legacy = legacy
        unseen = legacy_unseen(legacy["pattern"], seq_len, legacy["seed"], legacy["pos"]) if legacy else {}
        self.sources = {}
        for i, (name, patterns) in enumerate(sources.items()):
            files = sorted(f for p in patterns for f in glob.glob(p))
            if not files:
                raise FileNotFoundError(f"mixture source {name}: no shards match {patterns}")
            files = [os.path.normpath(f) for f in files]
            u = {os.path.normpath(k): v for k, v in unseen.items()}
            self.sources[name] = _Source(name, files, seq_len, seed + 1000 * (i + 1), u if legacy else None)
        self.names = list(self.sources)
        self.count = 0
        self.taken = {n: 0 for n in self.names}
        self.set_weights(weights)

    @property
    def n_tokens(self):
        return sum(s.n_tokens for s in self.sources.values())

    @property
    def files(self):
        return [f for s in self.sources.values() for f in s.files]

    def set_weights(self, weights):
        unknown = set(weights) - set(self.names)
        if unknown:
            raise KeyError(f"weights for unknown sources: {unknown}")
        w = np.array([max(0.0, float(weights.get(n, 0.0))) for n in self.names])
        self.cdf = np.cumsum(w / w.sum())

    def _pick(self):
        u = np.random.default_rng([self.seed, self.count]).random()
        self.count += 1
        return self.names[min(int(np.searchsorted(self.cdf, u, side="right")), len(self.names) - 1)]

    def next_batch(self):
        B, T = self.batch_size, self.seq_len
        buf = np.empty((B, T + 1), dtype=np.int64)
        for i in range(B):
            name = self._pick()
            self.taken[name] += 1
            buf[i] = self.sources[name].next_window()
        t = torch.from_numpy(buf)
        if self.device.startswith("cuda"):
            t = t.pin_memory().to(self.device, non_blocking=True)
        return t[:, :-1], t[:, 1:]

    def state_dict(self):
        return {"type": "mix", "count": self.count, "taken": dict(self.taken), "legacy": self.legacy,
                "sources": {n: {"pos": s.pos, "epoch": s.epoch} for n, s in self.sources.items()}}

    def load_state_dict(self, sd):
        self.count = sd["count"]
        self.taken.update(sd.get("taken", {}))
        for n, st in sd["sources"].items():
            if n in self.sources:  # a source added later simply starts from the beginning
                s = self.sources[n]
                s.pos, s.epoch = st["pos"], st["epoch"]
                s._set_order()

    def report(self):
        """Per-source: windows served, epochs, and how much of the source has been used."""
        return {n: {"seqs": self.taken[n], "epoch": s.epoch, "used": round(s.pos / max(1, len(s._order)), 3),
                    "tokens_B": round(s.n_tokens / 1e9, 3)} for n, s in self.sources.items()}


def fixed_val_batches(pattern, seq_len, batch_size, n_batches, device="cuda"):
    """Deterministic validation batches, drawn evenly from every val shard."""
    loader = ShardedTokenLoader(pattern, seq_len, batch_size, seed=0, device=device)
    return [loader.next_batch() for _ in range(n_batches)]


def write_shard(path, tokens: np.ndarray):
    tmp = path + ".tmp"
    tokens.astype(np.uint16).tofile(tmp)
    os.replace(tmp, path)
