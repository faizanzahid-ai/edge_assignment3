"""Iterative global unstructured pruning with optional fine-tuning."""
import argparse
import json
import os

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from common import CKPT_DIR, ResNet18, ckpt_path, evaluate, get_data, seed_everything

p = argparse.ArgumentParser()
p.add_argument("--sparsity", type=float, default=0.8)
p.add_argument("--rounds", type=int, default=5)
p.add_argument("--ft-epochs", type=int, default=1)
p.add_argument("--final-ft-epochs", type=int, default=1)
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--batch-size", type=int, default=128)
p.add_argument("--data", default="./data")
p.add_argument("--ckpt-dir", default=CKPT_DIR)
p.add_argument("--out-dir", default="results")
p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--fake-data", action="store_true")
a = p.parse_args()

if not 0 <= a.sparsity < 1 or a.rounds < 1:
    raise ValueError("sparsity must be in [0, 1) and rounds must be positive")
seed_everything(a.seed)
train_loader, _, test_set = get_data(a.data, a.batch_size, a.workers, a.fake_data, a.seed)
test_loader = torch.utils.data.DataLoader(test_set, 256)
model = ResNet18()
model.load_state_dict(torch.load(ckpt_path("fp32", a.ckpt_dir), map_location="cpu"))
model.train()
parameters = [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
log = []


def fine_tune(epochs):
    if epochs <= 0:
        return
    optimizer = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            criterion(model(x), y).backward()
            optimizer.step()


for round_no in range(a.rounds):
    amount = 1 - (1 - a.sparsity) ** (1 / (a.rounds - round_no))
    prune.global_unstructured(parameters, pruning_method=prune.L1Unstructured, amount=amount)
    fine_tune(a.ft_epochs)
    zeros = sum(torch.count_nonzero(getattr(m, "weight_mask") == 0).item() for m, _ in parameters)
    total = sum(getattr(m, "weight_mask").numel() for m, _ in parameters)
    log.append({"round": round_no + 1, "sparsity_pct": 100 * zeros / total})

for module, _ in parameters:
    prune.remove(module, "weight")
model.eval()
os.makedirs(a.ckpt_dir, exist_ok=True)
path = ckpt_path("unstructured", a.ckpt_dir)
torch.save(model.state_dict(), path)
os.makedirs(a.out_dir, exist_ok=True)
with open(os.path.join(a.out_dir, "unstructured_log.json"), "w") as f:
    json.dump(log, f, indent=2)
print(f"saved {path}; test_acc {evaluate(model, test_loader):.2f}%")
