"""Export the FP32 model to ONNX and optionally create an ONNX Runtime INT8 model."""
import argparse
import os

import torch

from common import CKPT_DIR, ckpt_path, load_model

p = argparse.ArgumentParser()
p.add_argument("--ckpt-dir", default=CKPT_DIR)
p.add_argument("--out-dir", default="onnx")
p.add_argument("--fake-data", action="store_true")
a = p.parse_args()

os.makedirs(a.out_dir, exist_ok=True)
model = load_model("fp32", a.ckpt_dir)
fp32_path = os.path.join(a.out_dir, "resnet18_fp32.onnx")
torch.onnx.export(model, torch.randn(1, 3, 32, 32), fp32_path,
                  input_names=["images"], output_names=["logits"],
                  dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
                  opset_version=17, dynamo=False)
print("saved", fp32_path)
try:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    int8_path = os.path.join(a.out_dir, "resnet18_onnx_int8.onnx")
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)
    print("saved", int8_path)
except ImportError as exc:
    raise RuntimeError("onnxruntime is required for ONNX INT8 export") from exc
