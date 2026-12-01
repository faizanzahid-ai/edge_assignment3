"""Shared fine-tuning loop used by both pruning scripts (masks / reduced shapes are preserved)."""
import torch
import torch.nn as nn

from common import evaluate


def finetune(model, train_loader, test_loader, epochs, lr, wd=5e-4, device="cpu", tag="ft"):
    """SGD + cosine schedule. For unstructured pruning the model still carries weight_orig/weight_mask
    (torch.nn.utils.prune), so masked weights get zero gradient and stay zero.
    Test accuracy is logged for monitoring only; the final epoch is kept (no selection on test data)."""
    model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs * len(train_loader)))
    scaler = torch.amp.GradScaler(enabled=(device == "cuda"))
    crit = nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=(device == "cuda")):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        print(f"[{tag}] epoch {ep + 1}/{epochs} loss {tot / len(train_loader):.4f} "
              f"test_acc {evaluate(model, test_loader, device):.2f}%", flush=True)
    return model
