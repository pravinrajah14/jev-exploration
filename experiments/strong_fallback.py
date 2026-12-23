"""Fresh-lockbox cascaded inference with separate generalist fallbacks.

Train one sparse top-1 model and two independent dense generalists per seed.
Select deferrals only from initial-model signals; fallback is not queried to
decide whether to call it. Evaluate both matched deferral and MAC budgets.
"""
from __future__ import annotations
import argparse
import json
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from experiments.protocol import fallback_splits
from experiments.selective_routing import (
    train, collect, top1_correct, features, standardize, fit_binary,
    fit_utility, utility_predict, budget_mask, threshold_mask, binary_metrics,
)
from jev_gate.data import VOCAB_SIZE, SEQ_LEN, NUM_RULES, collate
from jev_gate.model import MoEModel
from jev_gate.routers import StandardGate

DEFER_BUDGETS = [0, .10, .25, .50, .75, 1]
MAC_BUDGETS = [1, 1.10, 1.25, 1.50, 2, 3, 4, 8]


def macs(d, layers, hidden, k, active=1):
    """Leading dense matmul MACs/example; excludes elementwise, bias, norm,
    embedding, dispatch overhead, score heads and hardware effects."""
    s = SEQ_LEN
    encoder = layers * (4*s*d*d + 2*s*s*d + 2*s*d*hidden)
    expert = 2*d*hidden
    return encoder + active*expert + d*k + d*VOCAB_SIZE


BASE_MAC = macs(32, 1, 64, 4)
COST = {
    "uniform": 3*2*32*64 + 32*VOCAB_SIZE,  # reuse initial expert and encoder; reapply head
    "small_generalist": macs(32, 1, 64, 1),
    "large_generalist": macs(64, 2, 128, 1),
}


def train_generalist(seed, epochs, training, large):
    torch.manual_seed(seed + 1000)
    d, depth, hidden, heads = (64, 2, 128, 4) if large else (32, 1, 64, 2)
    model = MoEModel(VOCAB_SIZE, 1, StandardGate, SEQ_LEN, d_model=d,
                     num_layers=depth, expert_hidden=hidden, nhead=heads)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(training, batch_size=64, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        model.train()
        for b in loader:
            logits, _, _ = model(b["input_ids"])
            loss = F.cross_entropy(logits, b["target"])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def correct(model, dataset):
    outcomes=[]
    model.eval()
    for b in DataLoader(dataset,batch_size=256,collate_fn=collate):
        logits, _, _=model(b["input_ids"])
        outcomes.append(logits.argmax(-1)==b["target"])
    return torch.cat(outcomes)


def policy_metrics(mask, base, fallback, additional_mac):
    f = mask.float().mean().item()
    wins = (~base & fallback & mask).sum().item()
    harms = (base & ~fallback & mask).sum().item()
    return {"accuracy": torch.where(mask,fallback,base).float().mean().item(),
            "defer_fraction": f, "relative_macs": 1 + f*additional_mac/BASE_MAC,
            "wins": wins, "harms": harms}


def allowed_fraction(relative_budget, additional_mac):
    return min(1., max(0., (relative_budget-1)*BASE_MAC/additional_mac))


def compute_budget_mask(scores, relative_budget, additional_mac):
    # Floor to avoid exceeding a hard matched-compute budget by even one row.
    n = min(len(scores), math.floor(len(scores)*allowed_fraction(relative_budget,additional_mac)+1e-9))
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask[scores.argsort(descending=True, stable=True)[:n]] = True
    return mask


def run_seed(seed, epochs, splits):
    initial=train(seed,epochs,splits[0])
    small=train_generalist(seed,epochs,splits[0],False)
    large=train_generalist(seed,epochs,splits[0],True)
    cal, policy, test=[collect(initial,d) for d in splits[1:]]
    base_cal, base_pol, base_test=[top1_correct(d) for d in (cal,policy,test)]
    inputs=[features(d) for d in (cal,policy,test)]
    x_cal,x_pol,x_test=standardize(*inputs)
    w,b=fit_binary(x_cal,~base_cal)
    shared_scores={
        "random": [torch.rand(len(x),generator=torch.Generator().manual_seed(seed+777+i)) for i,x in enumerate((x_pol,x_test))],
        "task_msp": [1-d["task_logits"].softmax(-1).max(-1).values for d in (policy,test)],
        "task_error_head": [(x@w+b).sigmoid() for x in (x_pol,x_test)],
    }
    fallback_predictions={
      "uniform": [d["fallback_logits"].argmax(-1)==d["targets"] for d in (cal,policy,test)],
      "small_generalist": [correct(small,d) for d in splits[1:]],
      "large_generalist": [correct(large,d) for d in splits[1:]],
    }
    row={"seed": seed, "base_accuracy":base_test.float().mean().item(),
         "parameters":{"base":sum(p.numel() for p in initial.parameters()),
                       "small_generalist":sum(p.numel() for p in small.parameters()),
                       "large_generalist":sum(p.numel() for p in large.parameters())},
         "task_error_calibration":binary_metrics(shared_scores["task_error_head"][1],~base_test),
         "fallbacks":{}}
    for name,(fc,fp,ft) in fallback_predictions.items():
        gain=ft.float()-base_test.float()
        gain_w=fit_utility(x_cal,fc.float()-base_cal.float())
        scores={**shared_scores,"utility_head":[utility_predict(x,gain_w) for x in (x_pol,x_test)],
                "oracle_utility":[None,gain]}
        entry={"standalone_accuracy":ft.float().mean().item(),
               "possible_wins":(~base_test & ft).sum().item(),
               "possible_harms":(base_test & ~ft).sum().item(),
               "additional_macs":COST[name],"policies":{}}
        for key,(ps,ts) in scores.items():
            def metric(mask): return policy_metrics(mask,base_test,ft,COST[name])
            p={"matched_defer":[metric(budget_mask(ts,f)) for f in DEFER_BUDGETS],
               "matched_compute":[metric(compute_budget_mask(ts,m,COST[name])) for m in MAC_BUDGETS]}
            if ps is not None:
                p["policy_threshold"]=[metric(threshold_mask(ps,ts,f)) for f in DEFER_BUDGETS]
                p["compute_threshold"]=[metric(threshold_mask(ps,ts,allowed_fraction(m,COST[name]))) for m in MAC_BUDGETS]
                # One deployable policy selection: maximize policy-split accuracy
                # subject to 2x estimated MACs. No final-test scores or labels used.
                max_f=allowed_fraction(2,COST[name])
                candidates=[f for f in DEFER_BUDGETS if f<=max_f]+[max_f]
                # Choose using policy data; tie-break lower budget.
                candidates=sorted(set(candidates))
                # Quantile threshold is evaluated consistently on policy and test.
                feasible=[f for f in candidates if
                    policy_metrics(threshold_mask(ps,ps,f),base_pol,fp,COST[name])["relative_macs"]<=2+1e-6]
                selected=max(feasible,key=lambda f:(policy_metrics(threshold_mask(ps,ps,f),base_pol,fp,COST[name])["accuracy"],-f))
                p["policy_selected_2x"]={"selected_nominal_defer":selected,
                       **metric(threshold_mask(ps,ts,selected))}
            entry["policies"][key]=p
        row["fallbacks"][name]=entry
    return row


def aggregate(runs):
    def avg(xs): return statistics.mean(xs)
    def stats(rows):
        keys=rows[0].keys()
        return {**{k:avg([r[k] for r in rows]) for k in keys},
                "accuracy_std":statistics.stdev([r["accuracy"] for r in rows]) if len(rows)>1 else 0,
                "paired_delta":avg([r["accuracy"]-run["base_accuracy"] for r,run in zip(rows,runs)]),
                "paired_delta_std":statistics.stdev([r["accuracy"]-run["base_accuracy"] for r,run in zip(rows,runs)]) if len(rows)>1 else 0,
                "positive_seeds":sum(r["accuracy"]>run["base_accuracy"] for r,run in zip(rows,runs))}
    summary={"base_accuracy":avg([r["base_accuracy"] for r in runs]),
             "parameters":runs[0]["parameters"],"base_macs":BASE_MAC,"fallbacks":{}}
    for name in runs[0]["fallbacks"]:
        es=[r["fallbacks"][name] for r in runs]
        result={k:avg([e[k] for e in es]) for k in ("standalone_accuracy","possible_wins","possible_harms","additional_macs")}
        result["policies"]={}
        for key in es[0]["policies"]:
            ps=[e["policies"][key] for e in es]
            result["policies"][key]={k:stats([p[k] for p in ps]) if isinstance(ps[0][k],dict)
                                      else [stats([p[k][j] for p in ps]) for j in range(len(ps[0][k]))]
                                      for k in ps[0]}
        summary["fallbacks"][name]=result
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,default=5)
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--output",default="results/strong_fallback.json")
    args=parser.parse_args()
    torch.set_num_threads(1)
    splits=fallback_splits()
    runs=[]
    for seed in range(args.seeds):
        r=run_seed(seed,args.epochs,splits)
        runs.append(r)
        print(seed, "base",r["base_accuracy"], [(n,x["standalone_accuracy"]) for n,x in r["fallbacks"].items()],flush=True)
    s=aggregate(runs)
    out=Path(args.output)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"protocol":"fresh-v4","split_seed":2028,"sizes":[len(x) for x in splits],
        "seeds":args.seeds,"epochs":args.epochs,"torch":torch.__version__,
        "defer_budgets":DEFER_BUDGETS,"mac_budgets":MAC_BUDGETS,"summary":s,"runs":runs},indent=2))
    print("wrote",out)

if __name__=="__main__":
    main()
