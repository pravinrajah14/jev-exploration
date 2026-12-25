"""Fixed, stratified follow-up splits with untouched v2 test contexts."""
import random

import torch

from jev_gate.data import (
    Example, RuleMixtureDataset, NUM_RULES, SEQ_LEN, VOCAB_SIZE,
    _from_prefix, make_splits,
)


def fresh_splits(seed=2027):
    """Return 4000 train, 500 calibration, 500 policy and 1000 test examples.

    Calibration, policy selection and final evaluation use contexts never
    seen in any v2 experiment (including validation/test). All model seeds
    use the same split; the seed here controls only dataset partitioning.
    """
    prior = {tuple(e.input_ids.tolist()) for s in range(3)
             for ds in make_splits(s) for e in ds.examples}
    pool, ambiguous = {}, set()
    for r in range(NUM_RULES):
        for a in range(VOCAB_SIZE):
            for b in range(VOCAB_SIZE):
                ids, target = _from_prefix(r, SEQ_LEN, VOCAB_SIZE, a, b)
                key = tuple(ids)
                if key in pool:
                    ambiguous.add(key)
                pool[key] = (target, r)
    rng = random.Random(seed)
    parts = [[] for _ in range(4)]
    for r in range(NUM_RULES):
        old = [k for k, (_, rule) in pool.items() if rule == r and k in prior and k not in ambiguous]
        new = [k for k, (_, rule) in pool.items() if rule == r and k not in prior and k not in ambiguous]
        rng.shuffle(old)
        rng.shuffle(new)
        if len(old) < 1000 or len(new) < 500:
            raise ValueError("not enough unique contexts per rule")
        parts[0] += old[:1000]
        parts[1] += new[:125]
        parts[2] += new[125:250]
        parts[3] += new[250:500]
    for part in parts:
        rng.shuffle(part)
    return tuple(RuleMixtureDataset([
        Example(torch.tensor(key), *pool[key]) for key in part
    ]) for part in parts)


def fallback_splits(seed=2028):
    """V4: keep v3 training fixed; reserve entirely new balanced holdouts.

    None of calibration, policy, or test appeared in any v2 or v3 split.
    Reuse v3's training partition rather than selecting new training data
    after observing earlier results.
    """
    old_v3 = fresh_splits()
    prior = {tuple(e.input_ids.tolist()) for s in range(3)
             for ds in make_splits(s) for e in ds.examples}
    prior.update(tuple(e.input_ids.tolist()) for ds in old_v3 for e in ds.examples)
    pool, ambiguous = {}, set()
    for r in range(NUM_RULES):
        for a in range(VOCAB_SIZE):
            for b in range(VOCAB_SIZE):
                ids, target = _from_prefix(r, SEQ_LEN, VOCAB_SIZE, a, b)
                key = tuple(ids)
                if key in pool:
                    ambiguous.add(key)
                pool[key] = (target, r)
    rng = random.Random(seed)
    parts = [[] for _ in range(3)]
    for r in range(NUM_RULES):
        unused = [k for k, (_, rule) in pool.items()
                  if rule == r and k not in prior and k not in ambiguous]
        rng.shuffle(unused)
        if len(unused) < 500:
            raise ValueError("not enough never-used contexts per rule")
        parts[0] += unused[:125]
        parts[1] += unused[125:250]
        parts[2] += unused[250:500]
    for part in parts:
        rng.shuffle(part)
    return (old_v3[0], *(RuleMixtureDataset([
        Example(torch.tensor(key), *pool[key]) for key in part
    ]) for part in parts))
