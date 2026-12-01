"""Run an ONNX model and optionally evaluate it on CIFAR-10."""
import argparse
import csv
import os

import numpy as np
import onnxruntime as ort
import torch

from common import get_data, seed_everything

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--data", default="./data")
p.add_argument("--csv")
p.add_argument("--eval", action="store_true")
p.add_argument("--fake-data", action="store_true")
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

seed_everything(a.seed)
session = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
rows = []
if a.eval:
    _, _, test_set = get_data(a.data, 128, 0, a.fake_data, a.seed)
    correct = 0
    for i in range(len(test_set)):
        x, y = test_set[i]
        output = session.run(None, {input_name: x.unsqueeze(0).numpy()})[0]
        pred = int(np.argmax(output, axis=1)[0])
        correct += pred == y
    print(f"{a.model}: accuracy {100 * correct / len(test_set):.2f}%")
    rows.append({"model": a.model, "accuracy_pct": 100 * correct / len(test_set), "n_test": len(test_set)})
if a.csv and rows:
    exists = os.path.exists(a.csv)
    with open(a.csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
