"""Deterministic balanced batches for contiguous, equally sized band blocks."""

import math
import torch
from torch.utils.data import Sampler


class ConsumedBatchSampler(Sampler):
    """Deterministic dual-band traversal; only the consumer advances the cursor.

    Iteration/prefetch never commits progress. Each iterator snapshots its start,
    so advancing the consumer cannot affect batches already queued by workers.
    """
    def __init__(self, total_rows, row_indices, batch_size, seed=42, *, paired=False):
        self.rows = list(row_indices)
        if (not self.rows or len(set(self.rows)) != len(self.rows) or
                any(type(i) is not int or not 0 <= i < total_rows for i in self.rows)):
            raise ValueError("invalid fixed training rows")
        self.total_rows = total_rows
        self.base = BalancedBatchSampler(len(self.rows), 2, batch_size, seed, paired=paired)
        self.cursor = 0

    @property
    def epoch(self):
        return self.base.epoch

    def __len__(self):
        return len(self.base) - self.cursor

    def __iter__(self):
        start = self.cursor
        for number, indices in enumerate(self.base):
            if number >= start:
                yield [self.rows[i % len(self.rows)] + (i // len(self.rows))*self.total_rows for i in indices]

    def mark_consumed(self):
        if self.cursor >= len(self.base):
            raise ValueError("no unconsumed batch")
        self.cursor += 1

    def next_epoch(self):
        if self.cursor != len(self.base):
            raise ValueError("cannot finish an incomplete epoch")
        self.base.set_epoch(self.epoch + 1)
        self.cursor = 0

    def state_dict(self):
        return {"total_rows": self.total_rows, "row_indices": self.rows[:],
                "base": self.base.state_dict(), "cursor": self.cursor}

    def load_state_dict(self, state):
        if (set(state) != set(self.state_dict()) or state["total_rows"] != self.total_rows or
                state["row_indices"] != self.rows or type(state["cursor"]) is not int or
                not 0 <= state["cursor"] <= len(self.base)):
            raise ValueError("consumed sampler state mismatch")
        self.base.load_state_dict(state["base"])
        self.cursor = state["cursor"]


class BalancedBatchSampler(Sampler):
    def __init__(self, rows_per_band, num_bands, batch_size, seed=42, *, paired=False):
        for name, value in (("rows_per_band", rows_per_band), ("num_bands", num_bands),
                            ("batch_size", batch_size)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if batch_size % num_bands:
            raise ValueError("batch_size must be divisible by num_bands")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.rows_per_band, self.num_bands = rows_per_band, num_bands
        self.batch_size, self.seed, self.epoch = batch_size, seed, 0
        self.paired = paired

    def set_epoch(self, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self.epoch = epoch

    def __len__(self):
        return math.ceil(self.rows_per_band / (self.batch_size // self.num_bands))

    def __iter__(self):
        generator = torch.Generator().manual_seed((self.seed + self.epoch) % (2**63))
        if self.paired:
            order = torch.randperm(self.rows_per_band, generator=generator).tolist()
            orders = [order] * self.num_bands
        else:
            orders = [torch.randperm(self.rows_per_band, generator=generator).tolist()
                      for _ in range(self.num_bands)]
        per_band = self.batch_size // self.num_bands
        for start in range(0, self.rows_per_band, per_band):
            yield [orders[band][row] + band * self.rows_per_band
                   for row in range(start, min(start + per_band, self.rows_per_band))
                   for band in range(self.num_bands)]

    def state_dict(self):
        return {"rows_per_band": self.rows_per_band, "num_bands": self.num_bands,
                "batch_size": self.batch_size, "seed": self.seed, "epoch": self.epoch,
                "tail_policy": "keep_balanced", "resume_granularity": "epoch_boundary",
                **({"paired": True} if self.paired else {})}

    def load_state_dict(self, state):
        expected = self.state_dict()
        if set(state) != set(expected) or any(state[k] != v for k, v in expected.items() if k != "epoch"):
            raise ValueError("sampler configuration mismatch")
        self.set_epoch(state["epoch"])
