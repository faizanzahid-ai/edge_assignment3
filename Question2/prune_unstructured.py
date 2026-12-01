"""Iterative global magnitude pruning (unstructured) + masked fine-tuning + permanent removal of masks."""
import argparse
import json
import os

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from common import CKPT_DIR, ckpt_path, evaluate, get_data, load_model, seed_everything
from finetune import finetune
from prune_utils import count_params, weight_sparsity

p = argparse.ArgumentParser()
p.add_argument("--sparsity", type=float, default=0.8, help="final fraction of Conv/FC weights set to zero")
p.add_argument("--rounds", type=int, default=5, help="number of prune -> fine-tune iterations")
p.add_argument("--ft-epochs", type=int, default=2, help="fine-tune epochs after each intermediate round")
p.add_argument("--final-ft-epochs", type=int, default=6, help="fine-tune epochs after the last round")
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--scope", choices=["global", "layer"], default="global")
p.add_argument("--skip-first-last", action="store_true", help="do not prune the stem conv and the FC layer")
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

model = load_model("fp32", a.ckpt_dir).to(dev)
base_acc = evaluate(model, test_loader, dev)
print(f"baseline FP32 acc {base_acc:.2f}%")

layers = [(m, "weight") for n, m in model.named_modules()
          if isinstance(m, (nn.Conv2d, nn.Linear)) and not (a.skip_first_last and n in ("conv1", "fc"))]
log, prev = [], 0.0
for r in range(a.rounds):
    # Cubic schedule (Zhu & Gupta 2017): prune a lot early, little late.
    target = a.sparsity * (1 - (1 - (r + 1) / a.rounds) ** 3)
    amount = (target - prev) / (1 - prev)          # torch applies a float `amount` to the REMAINING weights
    if a.scope == "global":
        prune.global_unstructured(layers, pruning_method=prune.L1Unstructured, amount=amount)
    else:
        for m, n in layers:
            prune.l1_unstructured(m, n, amount=amount)
    prev = target
    acc_pruned = evaluate(model, test_loader, dev)
    ep = a.final_ft_epochs if r == a.rounds - 1 else a.ft_epochs
    finetune(model, train_loader, test_loader, ep, a.lr, device=dev, tag=f"unstruct r{r + 1}")
    acc_ft = evaluate(model, test_loader, dev)
    sp = weight_sparsity(model)
    log.append({"round": r + 1, "target_sparsity": round(target, 4), "achieved_sparsity": round(sp, 4),
                "acc_after_prune": round(acc_pruned, 2), "acc_after_finetune": round(acc_ft, 2)})
    print(log[-1], flush=True)

# Make pruning permanent: weight = weight_orig * mask is folded into a plain dense `weight`.
for m, n in layers:
    prune.remove(m, n)
assert not any("weight_orig" in n or "weight_mask" in n for n, _ in model.named_parameters()), "masks not removed"
assert not any("weight_mask" in n for n, _ in model.named_buffers()), "masks not removed"

final_acc = evaluate(model, test_loader, dev)
total, nz = count_params(model)
per_layer = {n: round(float((m.weight == 0).float().mean()), 4) for n, m in model.named_modules()
             if isinstance(m, (nn.Conv2d, nn.Linear))}
print(f"final acc {final_acc:.2f}% | weight sparsity {weight_sparsity(model):.3f} | nonzero params {nz}/{total}")

os.makedirs(a.ckpt_dir, exist_ok=True)
os.makedirs(a.out_dir, exist_ok=True)
torch.save(model.cpu().state_dict(), ckpt_path("unstructured", a.ckpt_dir))
with open(os.path.join(a.out_dir, "unstructured_log.json"), "w") as f:
    json.dump({"baseline_acc": base_acc, "final_acc": final_acc, "args": vars(a),
               "rounds": log, "per_layer_sparsity": per_layer}, f, indent=2)
print("saved", ckpt_path("unstructured", a.ckpt_dir))
