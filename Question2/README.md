# ResNet-18 / CIFAR-10 model optimization: quantization, pruning, ONNX

## Install
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt        # Python 3.9+; a GPU is optional, training is slow without one

## Run everything
    ./run_all.sh                 # real run, downloads CIFAR-10 to ./data
    ./run_all.sh --fake-data     # offline smoke test of the code path only (meaningless accuracy)
Environment overrides: `EPOCHS=30 QAT_EPOCHS=8`.

## Step by step
| # | Command | Output |
|---|---|---|
| 1 | `python train_fp32.py --epochs 30` | checkpoints/resnet18_fp32.pth |
| 2 | `python ptq.py` | checkpoints/resnet18_ptq_int8.pt |
| 3 | `python qat.py --epochs 8` | checkpoints/resnet18_qat_int8.pt |
| 4 | `python prune_unstructured.py --sparsity 0.8 --rounds 5` | checkpoints/resnet18_unstructured_pruned.pth, results/unstructured_log.json |
| 5 | `python prune_structured.py --ratio 0.5 --rounds 3` | checkpoints/resnet18_structured_pruned.pth, results/structured_log.json |
| 6 | `python inference.py --model structured --images img.png` | any of fp32 ptq qat unstructured structured |
| 7 | `python benchmark.py` | results/predictions.csv, results/summary.csv |
| 8 | `python export_onnx.py` then `python onnx_inference.py --model onnx/resnet18_fp32.onnx --eval` | onnx/*.onnx |
| 9 | `python make_report.py` | REPORT.md (add screenshots yourself) |

## Things that will bite you
- INT8 PyTorch models are CPU-only and packed for one backend (fbgemm x86 / qnnpack ARM); rebuild on the target machine.
- Unstructured pruning leaves a dense file with zeros: same speed and size, only gzip size and nonzero count shrink.
- Structured pruning cuts only internal block channels (residual add forces equal widths elsewhere).
- PTQ/QAT INT8 models are not exported to ONNX; `resnet18_onnx_int8.onnx` is ONNX Runtime's own quantization.
- Prune/fine-tune hyperparameters are untuned defaults; checkpoints and CSVs are not included until you run the pipeline.
