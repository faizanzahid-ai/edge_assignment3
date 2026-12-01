"""Evaluate every model on the CIFAR-10 test set and write CSVs.

  results/predictions.csv : one row per test image; pred / confidence / correct for each model
  results/summary.csv     : one row per model: accuracy, size, params, MACs, latency, throughput
All models run on CPU with the same thread count so the comparison is like-for-like.
"""
import argparse
import gzip
import os
import platform
import time

import numpy as np
import pandas as pd
import torch

from common import CKPT_DIR, CLASSES, FLOAT_KINDS, PATHS, ckpt_path, file_mb, get_data, load_model, seed_everything
from prune_utils import count_macs, count_params, weight_sparsity

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", default=list(PATHS), choices=list(PATHS))
p.add_argument("--data", default="./data")
p.add_argument("--ckpt-dir", default=CKPT_DIR)
p.add_argument("--out-dir", default="results")
p.add_argument("--threads", type=int, default=1)
p.add_argument("--batch-size", type=int, default=128)
p.add_argument("--latency-samples", type=int, default=500)
p.add_argument("--repeats", type=int, default=3)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--fake-data", action="store_true")
a = p.parse_args()

kinds = ["fp32"] + [k for k in a.models if k != "fp32"]       # fp32 first: reference for agreement
seed_everything(a.seed)
torch.set_num_threads(a.threads)
os.makedirs(a.out_dir, exist_ok=True)

_, _, test_set = get_data(a.data, a.batch_size, 0, a.fake_data, a.seed)
X = torch.stack([test_set[i][0] for i in range(len(test_set))])    # preloaded: no I/O in timings
Y = torch.tensor([test_set[i][1] for i in range(len(test_set))])
N = len(Y)
pred_df = pd.DataFrame({"index": np.arange(N), "label": Y.numpy(),
                        "label_name": [CLASSES[i] for i in Y.tolist()]})
rows, ref = [], None

for kind in kinds:
    model = load_model(kind, a.ckpt_dir)
    path = ckpt_path(kind, a.ckpt_dir)
    preds, confs = [], []
    with torch.inference_mode():
        for i in range(0, N, a.batch_size):
            c, k = torch.softmax(model(X[i:i + a.batch_size]), 1).max(1)
            preds.append(k)
            confs.append(c)
        preds, confs = torch.cat(preds), torch.cat(confs)
        for i in range(20):
            model(X[i:i + 1])                                    # warm-up
        lat = []
        for i in range(min(a.latency_samples, N)):
            t = time.perf_counter()
            model(X[i:i + 1])
            lat.append((time.perf_counter() - t) * 1e3)
        tp = []
        for _ in range(a.repeats):
            t = time.perf_counter()
            for i in range(0, N, a.batch_size):
                model(X[i:i + a.batch_size])
            tp.append(N / (time.perf_counter() - t))
    correct = preds == Y
    pred_df[f"{kind}_pred"] = preds.numpy()
    pred_df[f"{kind}_conf"] = confs.numpy().round(5)
    pred_df[f"{kind}_correct"] = correct.numpy().astype(int)
    ref = preds if kind == "fp32" else ref

    with open(path, "rb") as f:
        gz_mb = len(gzip.compress(f.read(), 6)) / 1e6
    is_float = kind in FLOAT_KINDS                                # INT8 TorchScript hides packed params
    total, nz = count_params(model) if is_float else (np.nan, np.nan)
    rows.append({
        "model": kind,
        "accuracy_pct": round(100 * correct.float().mean().item(), 2),
        "agreement_with_fp32_pct": round(100 * (preds == ref).float().mean().item(), 2),
        "size_mb": round(file_mb(path), 2),
        "size_gzip_mb": round(gz_mb, 2),
        "params_total": total, "params_nonzero": nz,
        "weight_sparsity_pct": round(100 * weight_sparsity(model), 2) if is_float else np.nan,
        "dense_macs_M": round(count_macs(model) / 1e6, 1) if is_float else np.nan,
        "latency_bs1_mean_ms": round(float(np.mean(lat)), 3),
        "latency_bs1_p50_ms": round(float(np.percentile(lat, 50)), 3),
        "latency_bs1_p95_ms": round(float(np.percentile(lat, 95)), 3),
        f"throughput_bs{a.batch_size}_img_per_s": round(float(np.median(tp)), 1),
        "cpu_threads": a.threads, "cpu": platform.processor() or platform.machine(),
        "torch": torch.__version__, "n_test": N,
    })
    print(rows[-1], flush=True)

pred_df.to_csv(os.path.join(a.out_dir, "predictions.csv"), index=False)
summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(a.out_dir, "summary.csv"), index=False)
print("\n", summary[["model", "accuracy_pct", "size_mb", "size_gzip_mb", "weight_sparsity_pct",
                     "dense_macs_M", "latency_bs1_mean_ms"]].to_string(index=False))
