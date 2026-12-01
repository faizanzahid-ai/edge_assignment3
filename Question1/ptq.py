"""Step 2: Post-Training Static Quantization (eager mode) of the trained FP32 model."""
import argparse
import copy

import torch
from torch.ao.quantization import convert, get_default_qconfig, prepare

from common import (CKPT_DIR, evaluate, file_mb, fuse_model, get_data,
                    calibration_loader, load_model, save_quantized,
                    seed_everything, select_backend, ckpt_path)

p = argparse.ArgumentParser()
p.add_argument("--calib-samples", type=int, default=1024)
p.add_argument("--data", default="./data")
p.add_argument("--ckpt-dir", default=CKPT_DIR)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--fake-data", action="store_true")
a = p.parse_args()

seed_everything(a.seed)
backend = select_backend()                       # 1) quantization backend
print("backend:", backend)
_, train_plain, test_set = get_data(a.data, 128, 0, a.fake_data, a.seed)
test_loader = torch.utils.data.DataLoader(test_set, 256)

fp32 = load_model("fp32", a.ckpt_dir)            # CPU, eval mode
model = fuse_model(copy.deepcopy(fp32), qat=False)  # 2) Conv+BN(+ReLU) fusion
# Fusion must not change the FP32 function; verify instead of assuming.
x = next(iter(test_loader))[0][:32]
with torch.no_grad():
    diff = (fp32(x) - model(x)).abs().max().item()
print(f"max |fp32 - fused| logit diff: {diff:.2e}")
assert diff < 1e-3, "fusion changed model outputs"

model.qconfig = get_default_qconfig(backend)     # 3) qconfig: per-channel weights on fbgemm
prepare(model, inplace=True)                     # insert observers

print(f"calibrating on {a.calib_samples} training images ...")   # 4) calibration (no labels used)
with torch.no_grad():
    for xb, _ in calibration_loader(train_plain, a.calib_samples):
        model(xb)

convert(model, inplace=True)                     # 5) FP32 -> INT8
path = save_quantized(model, "ptq", backend, a.ckpt_dir)   # 6) save for deployment
print(f"saved {path} ({file_mb(path):.1f} MB; FP32 {file_mb(ckpt_path('fp32', a.ckpt_dir)):.1f} MB)")
print(f"PTQ INT8 test acc: {evaluate(load_model('ptq', a.ckpt_dir), test_loader):.2f}%")
