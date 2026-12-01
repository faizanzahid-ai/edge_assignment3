# Edge AI Assignment 3 — ResNet-18 compression on CIFAR-10

Both questions compare five versions of a ResNet-18 image classifier for CPU inference. The FP32 baseline uses 32-bit weights. Post-training quantization (PTQ) converts a trained model to INT8 after calibration. Quantization-aware training (QAT) simulates rounding during training before conversion. Unstructured pruning zeros individual weights, while structured pruning removes channels and reduces the size of the network.

## What each question implements

| | [Question 1](Question1/) | [Question 2](Question2/) |
|---|---|---|
| Structured pruning | Builds a narrower model and fine-tunes it over several rounds. | Progressively reduces the channel count inside residual blocks, fine-tunes after each cut, and records accuracy before and after recovery. |
| ONNX export | Exports the FP32 baseline and applies ONNX Runtime dynamic weight quantization. | Exports the baseline and both pruned networks, checks their logits against PyTorch, and builds a separate INT8 model using static calibration. |
| Saved measurements | [PyTorch benchmark](Question1/results/summary.csv) · [ONNX evaluation](Question1/results/onnx_summary.csv) | [PyTorch benchmark](Question2/results/summary.csv) · [ONNX evaluation](Question2/results/onnx_summary.csv) |

## Run a prediction with a supplied checkpoint

From the assignment root, use the following PowerShell commands. Choose `Question1` or `Question2` on the first line. Replace the example image path with an existing image on your computer.

```powershell
cd Question1
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe inference.py --model fp32 --images "C:\images\cat.jpg"
```

The command resizes the image to 32 × 32 pixels and prints its predicted CIFAR-10 class and confidence. Use `fp32`, `ptq`, `qat`, `unstructured`, or `structured` to select a checkpoint. The supplied PyTorch INT8 checkpoints use the oneDNN CPU backend.

## Reproduce either experiment

Run these commands inside the chosen question folder with its dependencies installed. In the PowerShell environment above, activate it first with `.\.venv\Scripts\Activate.ps1`. The first real-data run downloads CIFAR-10. Training and benchmarking write to the same filenames as the supplied artifacts, so use a copy of the folder to preserve the original run.

```text
python train_fp32.py --epochs 30
python ptq.py
python qat.py --epochs 8
python prune_unstructured.py
python prune_structured.py
python benchmark.py
python export_onnx.py
python onnx_inference.py --model onnx/resnet18_fp32.onnx --eval
```

To test the workflow without downloading CIFAR-10, pass `--fake-data` to each command. Synthetic labels are suitable only for checking execution. Both Bash wrappers end by calling a missing `make_report.py` source file. The commands above run the experiments directly, and each question folder already contains its PDF report.

## Read the benchmark

The supplied PyTorch summaries cover 256 test examples using one CPU thread. The table shows the saved file sizes and mean batch-one latency from those runs. Use a full CIFAR-10 test run to assess classification accuracy.

| Model | Size in both runs (MB) | Q1 latency (ms/image) | Q2 latency (ms/image) |
|---|---:|---:|---:|
| FP32 | 44.78 | 19.471 | 28.219 |
| PTQ INT8 | 11.42 | 10.369 | 19.634 |
| QAT INT8 | 11.42 | 9.867 | 12.578 |
| Unstructured pruning | 44.78 | 20.039 | 26.496 |
| Structured pruning | 22.79 | 12.728 | 21.573 |

Unstructured pruning reached 80% weight sparsity in both runs. Its checkpoint still occupies 44.78 MB because the dense tensors retain the zero entries. Removing channels reduced the estimated multiply–accumulate count from 555.4 million to 281.7 million and lowered measured latency in both runs.

Each question stores PyTorch models in `checkpoints/`, exported models in `onnx/`, and measurements in `results/`. Open `summary.csv` for accuracy, agreement with FP32, size and timing, `predictions.csv` for individual predictions, and the pruning JSON logs for round-by-round measurements.
