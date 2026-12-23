from jev_gate.data import NUM_RULES, RULES, generate_example, make_splits
import random


def test_generate_example_is_deterministic_given_seed():
    rng1 = random.Random(0)
    rng2 = random.Random(0)
    ex1 = generate_example(0, seq_len=8, vocab_size=12, rng=rng1)
    ex2 = generate_example(0, seq_len=8, vocab_size=12, rng=rng2)
    assert ex1 == ex2


def test_each_rule_is_actually_consistent_with_its_own_recurrence():
    rng = random.Random(1)
    for rule_id in range(NUM_RULES):
        input_ids, target = generate_example(rule_id, seq_len=8, vocab_size=12, rng=rng)
        # Regenerate the target directly from the rule fn applied to the tail
        # of input_ids, confirming generate_example's iterative build matches
        # a direct application of the rule (catches an off-by-one in the
        # iterative generator).
        assert 0 <= target < 12
        recomputed = RULES[rule_id](input_ids, 12)
        assert recomputed == target


def test_make_splits_are_disjoint_inputs_and_right_sizes():
    train, val, test = make_splits(seed=0, n_train=100, n_val=20, n_test=20)
    assert len(train) == 100
    assert len(val) == 20
    assert len(test) == 20
    sets = [{tuple(ex.input_ids.tolist()) for ex in ds.examples}
            for ds in (train, val, test)]
    assert [len(s) for s in sets] == [100, 20, 20]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_rule_ids_are_roughly_balanced():
    train, _, _ = make_splits(seed=0, n_train=2000, n_val=1, n_test=1)
    counts = [0] * NUM_RULES
    for ex in train.examples:
        counts[ex.rule_id] += 1
    for c in counts:
        assert 2000 / NUM_RULES * 0.5 < c < 2000 / NUM_RULES * 1.5


def test_full_size_splits_are_unique_and_reproducible():
    splits = make_splits(seed=4)
    keys = [tuple(e.input_ids.tolist()) for ds in splits for e in ds.examples]
    assert len(keys) == len(set(keys)) == 5000
    assert keys == [tuple(e.input_ids.tolist()) for ds in make_splits(seed=4) for e in ds.examples]
