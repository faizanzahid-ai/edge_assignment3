"""Shared model, data, fusion and I/O utilities for the FP32 / PTQ / QAT pipeline."""
import json
import os
import platform
import random

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.ao.nn.quantized import FloatFunctional
from torch.ao.quantization import (DeQuantStub, QuantStub, fuse_modules,
                                   fuse_modules_qat)

CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)

CKPT_DIR = "checkpoints"
PATHS = {
    "fp32": "resnet18_fp32.pth",       # state_dict (needed as QAT/PTQ starting point)
    "ptq": "resnet18_ptq_int8.pt",     # TorchScript, self-contained
    "qat": "resnet18_qat_int8.pt",     # TorchScript, self-contained
    "unstructured": "resnet18_unstructured_pruned.pth",  # dense state_dict containing exact zeros
    "structured": "resnet18_structured_pruned.pth",      # {"mids": [...], "state_dict": ...}
}
FLOAT_KINDS = ("fp32", "unstructured", "structured")


# ----------------------------------------------------------------- reproducibility
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


# ----------------------------------------------------------------- model
class BasicBlock(nn.Module):
    """ResNet basic block written to be eager-mode-quantization friendly:
    separate ReLU modules (fusable) and FloatFunctional for the residual add."""

    def __init__(self, inp, out, stride=1, mid=None):
        super().__init__()
        mid = mid or out                      # internal width; < out after structured pruning
        self.conv1 = nn.Conv2d(inp, mid, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.relu1 = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(mid, out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out)
        self.downsample = None
        if stride != 1 or inp != out:
            self.downsample = nn.Sequential(
                nn.Conv2d(inp, out, 1, stride, bias=False), nn.BatchNorm2d(out))
        self.add_relu = FloatFunctional()  # quantized add + relu

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.add_relu.add_relu(out, identity)


class ResNet18(nn.Module):
    """CIFAR-style ResNet-18 (3x3 stem, no max-pool), with Quant/DeQuant stubs."""

    def __init__(self, num_classes=10, mids=None):
        super().__init__()
        self.mids = list(mids) if mids else [64, 64, 128, 128, 256, 256, 512, 512]
        self.quant = QuantStub()
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=False)
        cfg, layers, inp = [(64, 1), (128, 2), (256, 2), (512, 2)], [], 64
        for i, (out, stride) in enumerate(cfg):
            layers.append(nn.Sequential(BasicBlock(inp, out, stride, self.mids[2 * i]),
                                        BasicBlock(out, out, 1, self.mids[2 * i + 1])))
            inp = out
        self.layer1, self.layer2, self.layer3, self.layer4 = layers
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten(1)
        self.fc = nn.Linear(512, num_classes)
        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.fc(self.flatten(self.avgpool(x)))
        return self.dequant(x)


def blocks(model):
    """The 8 residual blocks in order."""
    return [b for layer in (model.layer1, model.layer2, model.layer3, model.layer4) for b in layer]


def save_structured(model, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"mids": model.mids, "state_dict": model.cpu().state_dict()}, path)


def fuse_model(model, qat=False):
    """Fuse Conv+BN(+ReLU). QAT fusion must be done in train mode, PTQ in eval mode."""
    fuse = fuse_modules_qat if qat else fuse_modules
    assert model.training == qat, "PTQ fusion needs model.eval(); QAT fusion needs model.train()"
    fuse(model, [["conv1", "bn1", "relu"]], inplace=True)
    for layer in (model.layer1, model.layer2, model.layer3, model.layer4):
        for blk in layer:
            fuse(blk, [["conv1", "bn1", "relu1"], ["conv2", "bn2"]], inplace=True)
            if blk.downsample is not None:
                fuse(blk, [["downsample.0", "downsample.1"]], inplace=True)
    return model


# ----------------------------------------------------------------- quantization backend
def select_backend():
    """fbgemm = x86 server/desktop CPUs, qnnpack = ARM (Apple silicon, phones)."""
    engines = torch.backends.quantized.supported_engines
    want = "qnnpack" if platform.machine().lower() in ("arm64", "aarch64") else "fbgemm"
    backend = want if want in engines else next(e for e in engines if e != "none")
    torch.backends.quantized.engine = backend
    return backend


# ----------------------------------------------------------------- data
def get_data(root="./data", batch_size=128, workers=2, fake=False, seed=42):
    """Returns train_loader (augmented), train_plain (un-augmented dataset, for calibration), test_set."""
    norm = T.Normalize(MEAN, STD)
    tf_train = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), norm])
    tf_test = T.Compose([T.ToTensor(), norm])
    if fake:  # offline smoke test only
        mk = lambda n, tf: torchvision.datasets.FakeData(n, (3, 32, 32), 10, tf, random_offset=0)
        train_aug, train_plain, test_set = mk(512, tf_train), mk(512, tf_test), mk(256, tf_test)
    else:
        C = torchvision.datasets.CIFAR10
        train_aug = C(root, True, tf_train, download=True)
        train_plain = C(root, True, tf_test, download=True)
        test_set = C(root, False, tf_test, download=True)
    g = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(train_aug, batch_size, shuffle=True, num_workers=workers,
                                         worker_init_fn=seed_worker, generator=g, drop_last=True)
    return loader, train_plain, test_set


def calibration_loader(train_plain, n=1024, batch_size=128, seed=0):
    """Fixed-seed random subset of the TRAIN set (never the test set), no augmentation."""
    idx = torch.randperm(len(train_plain), generator=torch.Generator().manual_seed(seed))[:n].tolist()
    return torch.utils.data.DataLoader(torch.utils.data.Subset(train_plain, idx), batch_size, shuffle=False)


@torch.no_grad()
def evaluate(model, loader, device="cpu"):
    model.eval()
    correct = total = 0
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        correct += (pred == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


# ----------------------------------------------------------------- checkpoint I/O
def ckpt_path(kind, ckpt_dir=CKPT_DIR):
    return os.path.join(ckpt_dir, PATHS[kind])


def save_quantized(int8_model, kind, backend, ckpt_dir=CKPT_DIR):
    """Export INT8 model as TorchScript + sidecar JSON (weights are packed for ONE backend)."""
    os.makedirs(ckpt_dir, exist_ok=True)
    int8_model.cpu().eval()
    ts = torch.jit.trace(int8_model, torch.randn(1, 3, 32, 32))
    path = ckpt_path(kind, ckpt_dir)
    ts.save(path)
    with open(path + ".json", "w") as f:
        json.dump({"backend": backend, "torch": torch.__version__}, f)
    return path


def load_model(kind, ckpt_dir=CKPT_DIR):
    """Load any of fp32 / ptq / qat for CPU inference (INT8 kernels are CPU-only)."""
    path = ckpt_path(kind, ckpt_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing - run the pipeline first (see run_all.sh)")
    if kind in ("fp32", "unstructured"):
        m = ResNet18()
        m.load_state_dict(torch.load(path, map_location="cpu"))
        return m.eval()
    if kind == "structured":
        ck = torch.load(path, map_location="cpu")
        m = ResNet18(mids=ck["mids"])
        m.load_state_dict(ck["state_dict"])
        return m.eval()
    with open(path + ".json") as f:
        meta = json.load(f)
    if meta["backend"] not in torch.backends.quantized.supported_engines:
        raise RuntimeError(f"{path} was packed for '{meta['backend']}', unsupported on this machine "
                           f"({torch.backends.quantized.supported_engines}). Re-run ptq.py/qat.py here.")
    torch.backends.quantized.engine = meta["backend"]
    return torch.jit.load(path, map_location="cpu").eval()


def file_mb(path):
    return os.path.getsize(path) / 1e6
