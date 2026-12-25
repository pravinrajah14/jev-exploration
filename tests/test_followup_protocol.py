from experiments.protocol import fresh_splits
from jev_gate.data import make_splits, NUM_RULES


def test_fresh_lockbox_and_all_splits_are_disjoint_balanced():
    splits = fresh_splits()
    keys = [{tuple(e.input_ids.tolist()) for e in d.examples} for d in splits]
    assert [len(k) for k in keys] == [4000, 500, 500, 1000]
    assert len(set.union(*keys)) == 6000
    prior = {tuple(e.input_ids.tolist()) for s in range(3)
             for ds in make_splits(s) for e in ds.examples}
    assert not set.union(*keys[1:]) & prior
    for ds in splits:
        counts = [sum(e.rule_id == r for e in ds.examples) for r in range(NUM_RULES)]
        assert len(set(counts)) == 1
    assert keys == [{tuple(e.input_ids.tolist()) for e in d.examples} for d in fresh_splits()]
