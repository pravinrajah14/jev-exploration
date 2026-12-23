# jev-gate

[![tests](https://github.com/pravinrajah14/jev-exploration/actions/workflows/tests.yml/badge.svg)](https://github.com/pravinrajah14/jev-exploration/actions/workflows/tests.yml)

Does a calibrated router make a Mixture-of-Experts (MoE) model's confidence more trustworthy, and what does it cost in accuracy?

This project replaces the usual linear-plus-softmax router in a small MoE transformer with a [Jev](https://www.jevai.org/)-style decision gate, which has an explicit "unsure" option and temperature-scaled confidence. It then measures the difference on a synthetic task where the correct routing is known.

![Accuracy and calibration error for four routers](assets/compare_all.png)

## Results

Mean of 3 seeds, 20 epochs. Expected calibration error (ECE) measures the gap between confidence and accuracy, so lower is better.

| Router | Accuracy | ECE | Abstain rate |
|---|---:|---:|---:|
| `standard`: linear + softmax | 0.997 | 0.450 | 0.0% |
| `standard_calibrated`: adds temperature scaling | 0.931 | 0.136 | 0.0% |
| `jev`: adds an "unsure" option | 0.930 | 0.108 | 4.1% |
| **`jev_decoupled`: temperature affects reported confidence only** | **0.997** | **0.115** | 3.9% |

- **Calibration does not have to cost accuracy.** The 7-point drop came from using one temperature both to route and to report confidence. Separating the two recovers the accuracy and keeps nearly all of the calibration gain.
- **Temperature scaling does most of the work.** The "unsure" option adds a smaller improvement on top.
- **The experts do not specialize.** Expert purity stays near 0.31, against a floor of 0.25. Hard top-1 routing with a load-balancing loss did not change that.
- **Load balancing and abstention interact badly.** Under hard routing, `jev_decoupled` abstains on 81% of examples, probably because abstaining is an easy way to satisfy the balancing loss.

This is a toy-scale study: about 30K parameters, 4 experts, and one synthetic task. The comparison between routers is the result, not the absolute numbers. The [research notes](docs/research_notes.md) have the full analysis and open questions.

## Quickstart

Requires Python 3.10 or later. Runs on a CPU; no GPU needed.

```bash
git clone https://github.com/pravinrajah14/jev-exploration.git
cd jev-exploration
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                                             # run the tests
python train.py --config configs/quick.json        # quick check of all four routers
python train.py --config configs/compare_all.json  # reproduce the table above
python train.py --config configs/hard_routing.json # reproduce the hard-routing experiment
```

Each run writes its metrics to `results/<config>.json` and, when it compares several routers, a plot to `assets/<config>.png`. Run `python train.py --help` for command-line overrides.

## Project structure

| Path | Contents |
|---|---|
| `jev_gate/routers.py` | The four routers |
| `jev_gate/model.py` | MoE transformer |
| `jev_gate/routing_utils.py` | Hard top-k routing and the load-balancing loss |
| `jev_gate/trainer.py` | Training, calibration, and evaluation |
| `jev_gate/data.py`, `metrics.py` | Synthetic task, expert purity, and ECE |
| `configs/` | One file per experiment |
| `results/`, `assets/` | Saved metrics and plots |

## License

MIT, see [LICENSE](LICENSE).
