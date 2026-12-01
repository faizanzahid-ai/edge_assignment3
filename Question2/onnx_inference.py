"""CPU inference / evaluation of exported ONNX models with ONNX Runtime.

  python onnx_inference.py --model onnx/resnet18_structured.onnx --images a.png b.jpg
  python onnx_inference.py --model onnx/resnet18_fp32.onnx --eval --csv results/onnx_summary.csv
"""
import argparse
import os
import time

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image

from common import CLASSES, MEAN, STD, get_data

_tf = T.Compose([T.Resize((32, 32)), T.ToTensor(), T.Normalize(MEAN, STD)])


class OnnxPredictor:
    def __init__(self, path, threads=1):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])

    def predict(self, x):
        logits = self.sess.run(None, {"input": np.asarray(x, dtype=np.float32)})[0]
        e = np.exp(logits - logits.max(1, keepdims=True))
        probs = e / e.sum(1, keepdims=True)
        return probs.argmax(1), probs.max(1), probs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", nargs="*")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--csv")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--data", default="./data")
    ap.add_argument("--fake-data", action="store_true")
    a = ap.parse_args()
    pr = OnnxPredictor(a.model, a.threads)
    if a.images:
        x = torch.stack([_tf(Image.open(f).convert("RGB")) for f in a.images]).numpy()
        for f, k, c in zip(a.images, *pr.predict(x)[:2]):
            print(f"{f}: {CLASSES[k]} ({c:.3f})")
    if a.eval:
        _, _, ts = get_data(a.data, 128, 0, a.fake_data)
        X = torch.stack([ts[i][0] for i in range(len(ts))]).numpy()
        Y = np.array([ts[i][1] for i in range(len(ts))])
        pred = np.concatenate([pr.predict(X[i:i + 128])[0] for i in range(0, len(X), 128)])
        for i in range(20):
            pr.predict(X[i:i + 1])
        lat = []
        for i in range(min(500, len(X))):
            t = time.perf_counter()
            pr.predict(X[i:i + 1])
            lat.append((time.perf_counter() - t) * 1e3)
        row = {"model": os.path.basename(a.model), "accuracy_pct": round(100 * float((pred == Y).mean()), 2),
               "size_mb": round(os.path.getsize(a.model) / 1e6, 2),
               "latency_bs1_mean_ms": round(float(np.mean(lat)), 3), "cpu_threads": a.threads,
               "onnxruntime": ort.__version__}
        print(row)
        if a.csv:
            os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
            pd.DataFrame([row]).to_csv(a.csv, mode="a", header=not os.path.exists(a.csv), index=False)
