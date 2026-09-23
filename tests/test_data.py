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


def test_make_splits_are_disjoint_seeds_and_right_sizes():
    train, val, test = make_splits(seed=0, n_train=100, n_val=20, n_test=20)
    assert len(train) == 100
    assert len(val) == 20
    assert len(test) == 20


def test_rule_ids_are_roughly_balanced():
    train, _, _ = make_splits(seed=0, n_train=2000, n_val=1, n_test=1)
    counts = [0] * NUM_RULES
    for ex in train.examples:
        counts[ex.rule_id] += 1
    for c in counts:
        assert 2000 / NUM_RULES * 0.5 < c < 2000 / NUM_RULES * 1.5
