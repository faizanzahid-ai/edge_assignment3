"""Structured pruning of residual-block internal channels."""
import argparse
import json
import os

import torch
import torch.nn as nn

from common import CKPT_DIR, ResNet18, blocks, ckpt_path, evaluate, get_data, save_structured, seed_everything

p = argparse.ArgumentParser()
p.add_argument("--ratio", type=float, default=0.5)
p.add_argument("--rounds", type=int, default=3)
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

if not 0 <= a.ratio < 1 or a.rounds < 1:
    raise ValueError("ratio must be in [0, 1) and rounds must be positive")
seed_everything(a.seed)
train_loader, _, test_set = get_data(a.data, a.batch_size, a.workers, a.fake_data, a.seed)
test_loader = torch.utils.data.DataLoader(test_set, 256)
source = ResNet18()
source.load_state_dict(torch.load(ckpt_path("fp32", a.ckpt_dir), map_location="cpu"))
old_blocks = blocks(source)
mids = [max(1, int(round(m.conv1.out_channels * (1 - a.ratio)))) for m in old_blocks]
model = ResNet18(mids=mids)


def copy_bn(dst, src, indices=None):
    if indices is None:
        dst.load_state_dict(src.state_dict())
        return
    dst.weight.data.copy_(src.weight.data[indices])
    dst.bias.data.copy_(src.bias.data[indices])
    dst.running_mean.data.copy_(src.running_mean.data[indices])
    dst.running_var.data.copy_(src.running_var.data[indices])


model.conv1.load_state_dict(source.conv1.state_dict())
model.bn1.load_state_dict(source.bn1.state_dict())
model.fc.load_state_dict(source.fc.state_dict())
for dst, src, mid in zip(blocks(model), old_blocks, mids):
    indices = torch.topk(src.conv1.weight.detach().abs().sum((1, 2, 3)), mid).indices.sort().values
    dst.conv1.weight.data.copy_(src.conv1.weight.data[indices])
    copy_bn(dst.bn1, src.bn1, indices)
    dst.conv2.weight.data.copy_(src.conv2.weight.data[:, indices])
    copy_bn(dst.bn2, src.bn2)
    if dst.downsample is not None:
        dst.downsample[0].load_state_dict(src.downsample[0].state_dict())
        dst.downsample[1].load_state_dict(src.downsample[1].state_dict())

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=5e-4)
log = []
for round_no in range(a.rounds):
    for _ in range(a.ft_epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            criterion(model(x), y).backward()
            optimizer.step()
    model.eval()
    log.append({"round": round_no + 1, "test_accuracy_pct": evaluate(model, test_loader)})
for _ in range(a.final_ft_epochs):
    model.train()
    for x, y in train_loader:
        optimizer.zero_grad(set_to_none=True)
        criterion(model(x), y).backward()
        optimizer.step()
model.eval()
path = ckpt_path("structured", a.ckpt_dir)
save_structured(model, path)
os.makedirs(a.out_dir, exist_ok=True)
with open(os.path.join(a.out_dir, "structured_log.json"), "w") as f:
    json.dump(log, f, indent=2)
print(f"saved {path}; test_acc {evaluate(model, test_loader):.2f}%")
