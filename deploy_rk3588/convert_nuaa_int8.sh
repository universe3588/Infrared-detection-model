#!/usr/bin/env bash
# 在装有 rknn-toolkit2 的机器上运行。校准图目录需与本脚本中的相对路径一起拷过去。
#   cd deploy_rk3588
#   bash convert_nuaa_int8.sh
set -euo pipefail
cd "$(dirname "$0")"

ONNX="${ONNX:-outputs/student_nuaa.onnx}"
CALIB_DIR="${CALIB_DIR:-outputs/calib_nuaa_int8}"
OUT="${OUT:-outputs/student_nuaa_int8_imagenet.rknn}"

test -f "$ONNX"
test -f "$CALIB_DIR/calib_list.txt"

python convert_rknn.py \
  --onnx "$ONNX" \
  --out "$OUT" \
  --quantize \
  --dataset "$CALIB_DIR/calib_list.txt" \
  --mean 123.675 116.28 103.53 \
  --std 58.395 57.12 57.375

echo "[done] $OUT"
