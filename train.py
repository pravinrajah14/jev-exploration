#!/usr/bin/env python3
"""Run the router calibration comparison and save per-seed metrics and plots.

    python train.py --config configs/audit_quick.json
    python train.py --config configs/audit_soft.json --device cpu
    python train.py --config configs/audit_hard.json --device cpu
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import platform
import torch
import json
import statistics
import time
from pathlib import Path

from jev_gate.plotting import plot_router_comparison
from jev_gate.trainer import ROUTER_REGISTRY, train_router

DEFAULT_CONFIG = {
    "routers": ["standard", "jev"],
    "seeds": 1,
    "epochs": 15,
    "n_train": 4000,
    "n_val": 500,
    "n_test": 500,
    "top_k": None,  # None = soft mixing (original behavior); 1 or 2 = hard top-k routing
    "aux_loss_weight": 0.01,
}


def load_config(args: argparse.Namespace) -> tuple[dict, str]:
    config = dict(DEFAULT_CONFIG)
    name = "adhoc"
    if args.config:
        config.update(json.loads(Path(args.config).read_text()))
        name = Path(args.config).stem

    # CLI flags override the config file when explicitly passed.
    for key in ("seeds", "epochs", "n_train", "n_val", "n_test", "top_k"):
        cli_value = getattr(args, key)
        if cli_value is not None:
            config[key] = cli_value
    if args.aux_loss_weight is not None:
        config["aux_loss_weight"] = args.aux_loss_weight
    if args.routers:
        config["routers"] = [r.strip() for r in args.routers.split(",") if r.strip()]

    if not name.startswith("audit_"):
        name = "v2_" + name  # never overwrite legacy results
    return config, name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="path to a JSON config under configs/")
    parser.add_argument("--routers", default=None, help=f"comma-separated subset of {list(ROUTER_REGISTRY)} (overrides config)")
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--n-val", type=int, default=None)
    parser.add_argument("--n-test", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None, help="hard-route to top-k experts instead of soft mixing (unset = soft, the original behavior)")
    parser.add_argument("--aux-loss-weight", type=float, default=None, help="load-balancing loss coefficient, only used when --top-k is set (default 0.01)")
    parser.add_argument("--device", default=None, help="cpu/mps/cuda (default: auto-detect)")
    args = parser.parse_args()

    config, name = load_config(args)
    unknown = set(config["routers"]) - set(ROUTER_REGISTRY)
    if unknown:
        print(f"Unknown router(s) {unknown}, expected a subset of {list(ROUTER_REGISTRY)}")
        return 1

    print(f"Config: {json.dumps(config, indent=2)}")

    results_by_router: dict[str, list] = {r: [] for r in config["routers"]}
    for router_name in config["routers"]:
        for seed in range(config["seeds"]):
            print(f"[run] router={router_name} seed={seed}")
            result = train_router(
                router_name, seed=seed, epochs=config["epochs"],
                n_train=config["n_train"], n_val=config["n_val"], n_test=config["n_test"],
                top_k=config["top_k"], aux_loss_weight=config["aux_loss_weight"],
                device=args.device, log=lambda m: print(f"  {m}"),
            )
            results_by_router[router_name].append(result)
            print(
                f"  -> acc={result.test_accuracy:.3f} purity={result.expert_purity:.3f} "
                f"abstain={result.abstain_rate:.3f} ece={result.ece:.4f} temp={result.temperature:.3f}"
            )

    print(f"\n{'router':<10} {'n':>3} {'accuracy':>10} {'purity':>8} {'abstain':>9} {'ece':>8} {'temp':>7}")
    print("-" * 60)
    summary = {}
    for router_name, results in results_by_router.items():
        n = len(results)
        row = {
            "n": n,
            "accuracy_mean": statistics.mean(r.test_accuracy for r in results),
            "purity_mean": statistics.mean(r.expert_purity for r in results),
            "abstain_mean": statistics.mean(r.abstain_rate for r in results),
            "ece_mean": statistics.mean(r.ece for r in results),
            "temperature_mean": statistics.mean(r.temperature for r in results),
            "accuracy_std": statistics.stdev(r.test_accuracy for r in results) if n > 1 else 0.0,
            "ece_std": statistics.stdev(r.ece for r in results) if n > 1 else 0.0,
            "routing_nll_mean": statistics.mean(r.routing_nll for r in results),
            "routing_brier_mean": statistics.mean(r.routing_brier for r in results),
            "mean_experts_executed": statistics.mean(r.mean_experts_executed for r in results),
        }
        for metric in ("committed_ece", "committed_task_accuracy", "deferred_task_accuracy",
                       "committed_purity", "deferred_purity"):
            values = [getattr(r, metric) for r in results if getattr(r, metric) is not None]
            row[metric + "_mean"] = statistics.mean(values) if values else None
            row[metric + "_n"] = len(values)
        summary[router_name] = row
        print(f"{router_name:<10} {n:>3} {row['accuracy_mean']:>10.3f} {row['purity_mean']:>8.3f} "
              f"{row['abstain_mean']:>9.3f} {row['ece_mean']:>8.4f} {row['temperature_mean']:>7.3f}")

    results_path = Path("results") / f"{name}.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps({
        "protocol": "disjoint-v2", "torch": torch.__version__, "python": platform.python_version(),
        "device": args.device or "auto", "config": config,
        "runs": {name: [asdict(r) for r in rows] for name, rows in results_by_router.items()}, "summary": summary, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2))
    print(f"\nWrote {results_path}")

    if len(results_by_router) > 1:
        plot_path = plot_router_comparison(results_by_router, Path("assets") / f"{name}.png")
        print(f"Wrote {plot_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
