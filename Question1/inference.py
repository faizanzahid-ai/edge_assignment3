"""Unified inference for all five models: fp32, ptq, qat, unstructured, structured.

CLI:   python inference.py --model qat --images cat.png dog.jpg
Import: from inference import Predictor; Predictor("ptq").predict(tensor_batch)
"""
import argparse

import torch
import torchvision.transforms as T
from PIL import Image

from common import CLASSES, CKPT_DIR, MEAN, STD, PATHS, load_model

_tf = T.Compose([T.Resize((32, 32)), T.ToTensor(), T.Normalize(MEAN, STD)])


class Predictor:
    def __init__(self, kind, ckpt_dir=CKPT_DIR):
        assert kind in PATHS, f"kind must be one of {list(PATHS)}"
        self.kind, self.model = kind, load_model(kind, ckpt_dir)

    @torch.no_grad()
    def predict(self, x):
        """x: normalised float tensor [N,3,32,32] -> (pred [N], confidence [N], probs [N,10])."""
        probs = torch.softmax(self.model(x.float().cpu()), 1)
        conf, pred = probs.max(1)
        return pred, conf, probs

    def predict_files(self, paths):
        x = torch.stack([_tf(Image.open(p).convert("RGB")) for p in paths])
        pred, conf, _ = self.predict(x)
        return [(p, CLASSES[i], c.item()) for p, i, c in zip(paths, pred.tolist(), conf)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(PATHS), required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--ckpt-dir", default=CKPT_DIR)
    a = ap.parse_args()
    for path, label, conf in Predictor(a.model, a.ckpt_dir).predict_files(a.images):
        print(f"{path}: {label} ({conf:.3f})")
