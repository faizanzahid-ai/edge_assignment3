"""Export the three float models to ONNX, verify against PyTorch, and build an ORT-INT8 ONNX model.

NOTE: the eager-mode PTQ/QAT INT8 checkpoints use PyTorch-specific quantized ops and are NOT exported
to ONNX. `resnet18_onnx_int8.onnx` is a SEPARATE model: the FP32 ONNX quantized by ONNX Runtime's own
static quantizer (QDQ format). It is not the same artifact as ptq.py / qat.py output.
"""
import argparse
import os

import numpy as np
import onnxruntime as ort
import torch

from common import CKPT_DIR, FLOAT_KINDS, calibration_loader, get_data, load_model

p = argparse.ArgumentParser()
p.add_argument("--data", default="./data")
p.add_argument("--ckpt-dir", default=CKPT_DIR)
p.add_argument("--onnx-dir", default="onnx")
p.add_argument("--opset", type=int, default=17)
p.add_argument("--calib-samples", type=int, default=512)
p.add_argument("--no-int8", action="store_true")
p.add_argument("--fake-data", action="store_true")
a = p.parse_args()
os.makedirs(a.onnx_dir, exist_ok=True)
_, train_plain, test_set = get_data(a.data, 128, 0, a.fake_data)
xs = torch.stack([test_set[i][0] for i in range(min(32, len(test_set)))])

for kind in FLOAT_KINDS:
    model = load_model(kind, a.ckpt_dir)
    path = os.path.join(a.onnx_dir, f"resnet18_{kind}.onnx")
    kw = dict(input_names=["input"], output_names=["logits"], opset_version=a.opset,
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    try:
        torch.onnx.export(model, torch.zeros(1, 3, 32, 32), path, dynamo=False, **kw)   # torch >= 2.5
    except TypeError:
        torch.onnx.export(model, torch.zeros(1, 3, 32, 32), path, **kw)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": xs.numpy()})[0]
    with torch.no_grad():
        diff = float(np.abs(out - model(xs).numpy()).max())
    print(f"{path}: max |onnx - torch| logits = {diff:.2e}")
    assert diff < 1e-3, "ONNX output disagrees with PyTorch"

if not a.no_int8:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"input": xb.numpy()} for xb, _ in calibration_loader(train_plain, a.calib_samples, 32)])

        def get_next(self):
            return next(self.it, None)

    src = os.path.join(a.onnx_dir, "resnet18_fp32.onnx")
    dst = os.path.join(a.onnx_dir, "resnet18_onnx_int8.onnx")
    quantize_static(src, dst, Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    print("wrote", dst)
