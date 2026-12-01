"""Step 1: train the FP32 ResNet-18 baseline on CIFAR-10 and save the checkpoint."""
import argparse
import os

import torch
import torch.nn as nn

from common import (CKPT_DIR, ResNet18, ckpt_path, evaluate, get_data,
                    seed_everything)

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--batch-size", type=int, default=128)
p.add_argument("--lr", type=float, default=0.1)
p.add_argument("--wd", type=float, default=5e-4)
p.add_argument("--data", default="./data")
p.add_argument("--ckpt-dir", default=CKPT_DIR)
p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--fake-data", action="store_true", help="offline smoke test; accuracy is meaningless")
a = p.parse_args()

seed_everything(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
train_loader, _, test_set = get_data(a.data, a.batch_size, a.workers, a.fake_data, a.seed)
test_loader = torch.utils.data.DataLoader(test_set, 256, num_workers=a.workers)

model = ResNet18().to(dev)
opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=a.wd, nesterov=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, epochs=a.epochs,
                                            steps_per_epoch=len(train_loader), pct_start=0.2)
scaler = torch.amp.GradScaler(enabled=(dev == "cuda"))
crit = nn.CrossEntropyLoss()

for ep in range(a.epochs):
    model.train()
    tot = 0.0
    for x, y in train_loader:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev, enabled=(dev == "cuda")):
            loss = crit(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        tot += loss.item()
    # Monitoring only. The FINAL epoch is saved - no checkpoint selection on the test set.
    print(f"epoch {ep + 1}/{a.epochs} loss {tot / len(train_loader):.4f} "
          f"test_acc {evaluate(model, test_loader, dev):.2f}%", flush=True)

os.makedirs(a.ckpt_dir, exist_ok=True)
torch.save(model.cpu().state_dict(), ckpt_path("fp32", a.ckpt_dir))
print("saved", ckpt_path("fp32", a.ckpt_dir))
