"""Iterative structured channel pruning with physical architecture reconstruction + fine-tuning."""
import argparse
import json
import os

import torch

from common import (CKPT_DIR, ckpt_path, evaluate, get_data, load_model, save_structured,
                    seed_everything)
from finetune import finetune
from prune_utils import count_macs, count_params, prune_channels, verify_equivalence

p = argparse.ArgumentParser()
p.add_argument("--ratio", type=float, default=0.5, help="final fraction of internal block channels removed")
p.add_argument("--rounds", type=int, default=3)
p.add_argument("--ft-epochs", type=int, default=2)
p.add_argument("--final-ft-epochs", type=int, default=8)
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--criterion", choices=["l1", "bn"], default="l1", help="channel importance: filter L1 norm or |BN gamma|")
p.add_argument("--min-channels", type=int, default=8)
p.add_argument("--data", default="./data")
p.add_argument("--ckpt-dir", default=CKPT_DIR)
p.add_argument("--out-dir", default="results")
p.add_argument("--workers", type=int, default=2)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--fake-data", action="store_true")
a = p.parse_args()

seed_everything(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
train_loader, _, test_set = get_data(a.data, 128, a.workers, a.fake_data, a.seed)
test_loader = torch.utils.data.DataLoader(test_set, 256)

model = load_model("fp32", a.ckpt_dir)
orig_mids = list(model.mids)
base_acc = evaluate(model.to(dev), test_loader, dev)
base_params, _ = count_params(model)
base_macs = count_macs(model)
print(f"baseline acc {base_acc:.2f}% | params {base_params:,} | MACs {base_macs:,}")

log = []
for r in range(a.rounds):
    keep = [max(a.min_channels, round(m * (1 - a.ratio * (r + 1) / a.rounds))) for m in orig_mids]
    before = model
    model, kept = prune_channels(before, keep, a.criterion)
    diff = verify_equivalence(before, model, kept)          # reconstruction == masking, or abort
    acc_pruned = evaluate(model.to(dev), test_loader, dev)
    ep = a.final_ft_epochs if r == a.rounds - 1 else a.ft_epochs
    finetune(model, train_loader, test_loader, ep, a.lr, device=dev, tag=f"struct r{r + 1}")
    acc_ft = evaluate(model, test_loader, dev)
    params, _ = count_params(model)
    log.append({"round": r + 1, "mids": model.mids, "params": params, "macs": count_macs(model),
                "equivalence_max_diff": diff, "acc_after_prune": round(acc_pruned, 2),
                "acc_after_finetune": round(acc_ft, 2)})
    print({k: v for k, v in log[-1].items() if k != "mids"}, "mids", model.mids, flush=True)

final_acc = evaluate(model, test_loader, dev)
params, _ = count_params(model)
macs = count_macs(model)
print(f"final acc {final_acc:.2f}% | params {params:,} ({100 * (1 - params / base_params):.1f}% fewer) | "
      f"MACs {macs:,} ({100 * (1 - macs / base_macs):.1f}% fewer)")

save_structured(model, ckpt_path("structured", a.ckpt_dir))
os.makedirs(a.out_dir, exist_ok=True)
with open(os.path.join(a.out_dir, "structured_log.json"), "w") as f:
    json.dump({"baseline_acc": base_acc, "final_acc": final_acc, "baseline_params": base_params,
               "final_params": params, "baseline_macs": base_macs, "final_macs": macs,
               "args": vars(a), "rounds": log}, f, indent=2)
print("saved", ckpt_path("structured", a.ckpt_dir))
