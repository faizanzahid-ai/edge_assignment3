"""Step 3: Quantization-Aware Training, initialised from the trained FP32 model."""
import argparse
import os

import torch
import torch.nn as nn
from torch.ao.quantization import (convert, disable_observer, get_default_qat_qconfig,
                                   prepare_qat)
from torch.nn.intrinsic.qat import freeze_bn_stats

from common import (CKPT_DIR, ResNet18, ckpt_path, evaluate, file_mb, fuse_model,
                    get_data, load_model, save_quantized, seed_everything, select_backend)

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=8)
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--wd", type=float, default=5e-4)
p.add_argument("--batch-size", type=int, default=128)
p.add_argument("--observer-freeze-epoch", type=int, default=3)
p.add_argument("--bn-freeze-epoch", type=int, default=4)
p.add_argument("--data", default="./data")
p.add_argument("--ckpt-dir", default=CKPT_DIR)
p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--fake-data", action="store_true")
a = p.parse_args()

seed_everything(a.seed)
backend = select_backend()
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("backend:", backend, "| train device:", dev)
train_loader, _, test_set = get_data(a.data, a.batch_size, a.workers, a.fake_data, a.seed)
test_loader = torch.utils.data.DataLoader(test_set, 256)

# 1) initialise from the pretrained FP32 weights
model = ResNet18()
model.load_state_dict(torch.load(ckpt_path("fp32", a.ckpt_dir), map_location="cpu"))
model.train()                                                  # QAT fusion requires train mode
fuse_model(model, qat=True)
model.qconfig = get_default_qat_qconfig(backend)
prepare_qat(model, inplace=True)                               # 2) insert fake-quant modules
model.to(dev)

# 3) fine-tune
opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(train_loader))
crit = nn.CrossEntropyLoss()
for ep in range(a.epochs):
    model.train()
    if ep >= a.observer_freeze_epoch:
        model.apply(disable_observer)      # freeze scales/zero-points
    if ep >= a.bn_freeze_epoch:
        model.apply(freeze_bn_stats)       # freeze BN running stats
    tot = 0.0
    for x, y in train_loader:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad(set_to_none=True)
        loss = crit(model(x), y)
        loss.backward()
        opt.step()
        sched.step()
        tot += loss.item()
    print(f"QAT epoch {ep + 1}/{a.epochs} loss {tot / len(train_loader):.4f}", flush=True)

# 4) convert to real INT8 (must happen on CPU, in eval mode)
model.cpu().eval()
int8 = convert(model)
path = save_quantized(int8, "qat", backend, a.ckpt_dir)        # 5) export
print(f"saved {path} ({file_mb(path):.1f} MB)")
print(f"QAT INT8 test acc: {evaluate(load_model('qat', a.ckpt_dir), test_loader):.2f}%")
