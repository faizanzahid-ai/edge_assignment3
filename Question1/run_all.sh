#!/usr/bin/env bash
# Reproducible end-to-end pipeline.
#   ./run_all.sh                real CIFAR-10 (internet needed for the first download)
#   ./run_all.sh --fake-data    offline smoke test of the code path only (accuracy meaningless)
set -euo pipefail
cd "$(dirname "$0")"
FLAG="${1:-}"
EPOCHS="${EPOCHS:-30}"; QAT_EPOCHS="${QAT_EPOCHS:-8}"; QAT_ARGS=""; PR_ARGS=""
if [ "$FLAG" = "--fake-data" ]; then
  EPOCHS=1; QAT_EPOCHS=2; QAT_ARGS="--observer-freeze-epoch 1 --bn-freeze-epoch 1"
  PR_ARGS="--rounds 2 --ft-epochs 1 --final-ft-epochs 1"
fi

pip install -q -r requirements.txt
python train_fp32.py --epochs "$EPOCHS" $FLAG                 # 1 baseline
python ptq.py $FLAG                                           # 2 PTQ
python qat.py --epochs "$QAT_EPOCHS" $QAT_ARGS $FLAG          # 3 QAT
python prune_unstructured.py $PR_ARGS $FLAG                   # 4 unstructured
python prune_structured.py $PR_ARGS $FLAG                     # 5 structured
python benchmark.py $FLAG                                     # 7 all five models -> results/*.csv
python export_onnx.py $FLAG                                   # 8 ONNX + ORT INT8
rm -f results/onnx_summary.csv
for m in onnx/*.onnx; do python onnx_inference.py --model "$m" --eval --csv results/onnx_summary.csv $FLAG; done
python make_report.py                                         # 9 REPORT.md from the generated results
