"""Synthetic next-token prediction with four known recurrence rules.

Rule IDs provide a proxy for specialization, not a uniquely optimal expert.
They are used only for alignment, calibration and evaluation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

VOCAB_SIZE = 64
SEQ_LEN = 8  # length of the input context (target is the token after it)


def _rule_increment(seq: list[int], v: int) -> int:
    return (seq[-1] + 1) % v


def _rule_decrement(seq: list[int], v: int) -> int:
    return (seq[-1] - 1) % v


def _rule_sum_last_two(seq: list[int], v: int) -> int:
    return (seq[-1] + seq[-2]) % v


def _rule_copy_lag_two(seq: list[int], v: int) -> int:
    return seq[-2]


RULES = [_rule_increment, _rule_decrement, _rule_sum_last_two, _rule_copy_lag_two]
RULE_NAMES = ["increment", "decrement", "sum_last_two", "copy_lag_two"]
NUM_RULES = len(RULES)


def generate_example(rule_id: int, seq_len: int, vocab_size: int, rng: random.Random) -> tuple[list[int], int]:
    return _from_prefix(rule_id, seq_len, vocab_size, rng.randrange(vocab_size), rng.randrange(vocab_size))


def _from_prefix(rule_id: int, seq_len: int, vocab_size: int, a: int, b: int):
    rule = RULES[rule_id]
    seq = [a, b]
    while len(seq) < seq_len + 1:
        seq.append(rule(seq, vocab_size))
    return seq[:seq_len], seq[seq_len]


@dataclass
class Example:
    input_ids: torch.Tensor  # (seq_len,) long
    target: int
    rule_id: int


class RuleMixtureDataset(Dataset):
    def __init__(self, examples: list[Example]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Example:
        return self.examples[idx]


def collate(batch: list[Example]) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.stack([e.input_ids for e in batch]),
        "target": torch.tensor([e.target for e in batch], dtype=torch.long),
        "rule_id": torch.tensor([e.rule_id for e in batch], dtype=torch.long),
    }


def make_splits(seed: int = 0, n_train: int = 4000, n_val: int = 500, n_test: int = 500):
    """Sample unique, unambiguous contexts without replacement.

    Group by the observed input, not just by its generating rule or RNG seed.
    Ambiguous contexts (multiple generating rules) are excluded because the
    routing target must be identifiable. All splits use the same rule family.
    """
    if min(n_train, n_val, n_test) <= 0:
        raise ValueError("split sizes must be positive")
    candidates = {}
    ambiguous = set()
    for rule_id in range(NUM_RULES):
        for a in range(VOCAB_SIZE):
            for b in range(VOCAB_SIZE):
                ids, target = _from_prefix(rule_id, SEQ_LEN, VOCAB_SIZE, a, b)
                key = tuple(ids)
                if key in candidates:
                    ambiguous.add(key)
                candidates[key] = (target, rule_id)
    keys = [key for key in candidates if key not in ambiguous]
    random.Random(seed).shuffle(keys)
    if n_train + n_val + n_test > len(keys):
        raise ValueError(f"requested more than {len(keys)} unique unambiguous contexts")
    def dataset(start, n):
        return RuleMixtureDataset([
            Example(torch.tensor(key, dtype=torch.long), *candidates[key])
            for key in keys[start:start + n]
        ])
    return dataset(0, n_train), dataset(n_train, n_val), dataset(n_train + n_val, n_test)
