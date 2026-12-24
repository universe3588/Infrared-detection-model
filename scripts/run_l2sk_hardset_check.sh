#!/usr/bin/env bash
# L2SKNet NUAA / SIRST-V2 复核：先查划分、尺寸、训练曲线，不重训。
# 用法：
#   cd ~/autodl-tmp/Infrared-detection-model
#   bash scripts/run_l2sk_hardset_check.sh
# 权重还在时加复测：
#   REEVAL=1 bash scripts/run_l2sk_hardset_check.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1

L2SK="$ROOT/Lightweight model comparison/L2SKNet"
DATA_ROOT="${DATA_ROOT:-$ROOT/RDANet-main/datasets}"
REEVAL="${REEVAL:-0}"
DEVICE="${DEVICE:-cuda:0}"

echo "[1/3] split files"
python - << PY
from pathlib import Path
l2 = Path(r"$L2SK")
rda = Path(r"$DATA_ROOT")
need = [
    rda / "NUAA-SIRST" / "trainval.txt",
    rda / "NUAA-SIRST" / "test.txt",
    rda / "SIRST-V2" / "trainval.txt",
    rda / "SIRST-V2" / "test.txt",
]
missing = [str(p) for p in need if not p.is_file()]
if missing:
    raise SystemExit("missing split: " + ", ".join(missing))
print("RDA splits ok")
PY

if [[ ! -f "$L2SK/data/NUAA-SIRST/img_idx/test_NUAA-SIRST.txt" || ! -f "$L2SK/data/SIRST-V2/img_idx/test_SIRST-V2.txt" ]]; then
  echo "[prep] L2SK img_idx missing, regenerating from RDANet splits"
  (cd "$L2SK" && python prepare_data.py --rda-root "$DATA_ROOT" --datasets NUAA-SIRST,SIRST-V2)
fi

echo "[2/3] protocol + training curves"
python -u scripts/check_l2sk_hardset.py --out-dir results/ex04_baselines/l2sk_hardset_check

if [[ "$REEVAL" == "1" ]]; then
  echo "[3/3] unified re-eval of existing best checkpoints"
  python -u scripts/eval_l2sk_unified.py \
    --l2sk-root "Lightweight model comparison/L2SKNet" \
    --data-root "$DATA_ROOT" \
    --datasets "NUAA-SIRST,SIRST-V2" \
    --device "$DEVICE" \
    --out-dir results/ex04_baselines/l2sk_hardset_check
else
  echo "[3/3] skip re-eval. To remeasure existing weights:"
  echo "  REEVAL=1 bash scripts/run_l2sk_hardset_check.sh"
fi

echo "[done] results/ex04_baselines/l2sk_hardset_check"
