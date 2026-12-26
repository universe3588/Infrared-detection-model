#!/usr/bin/env bash
# 官方 NUAA 划分上的两组恢复实验。
# 教师固定为公开 DNA-Net 权重，剪枝率固定为温和档 0.10,0.20,0.30,0.40,0.50。
# 只改输出蒸馏权重：
#   1) lambda_kd=0.5
#   2) lambda_kd=0，只保留 SoftIoU 和区域损失
#
# 用法：
#   cd ~/autodl-tmp/Infrared-detection-model
#   bash scripts/run_dna_strong_teacher_nuaa_kd_ablation.sh
#
# 只跑其中一组：
#   KD=0.5 bash scripts/run_dna_strong_teacher_nuaa_kd_ablation.sh
#   KD=0 bash scripts/run_dna_strong_teacher_nuaa_kd_ablation.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DNA="$ROOT/DNANet"
DATA_SRC="${DATA_SRC:-$ROOT/RDANet-main/datasets/NUAA-SIRST}"
SPLIT_SRC="${SPLIT_SRC:-$DNA/dataset/NUAA-SIRST/50_50}"
TEACHER="${TEACHER:-$DNA/result/public_nuaa/DNANet_resnet18_nuaa.pth.tar}"
VIEW="$ROOT/results/ex04_baselines/dna_strong_teacher/nuaa_official_root"
EPOCHS="${EPOCHS:-200}"
BATCH="${BATCH:-8}"
WORKERS="${WORKERS:-4}"
GPUS="${GPUS:-0}"
PRUNE_RATES="${PRUNE_RATES:-0.10,0.20,0.30,0.40,0.50}"
KD="${KD:-both}"

export PYTHONUNBUFFERED=1

need() {
  if [[ ! -e "$1" ]]; then
    echo "missing: $1" >&2
    exit 1
  fi
}

need "$TEACHER"
need "$DATA_SRC/images"
need "$DATA_SRC/masks"
need "$SPLIT_SRC/train.txt"
need "$SPLIT_SRC/test.txt"
need "$DNA/compress_train.py"

mkdir -p "$VIEW/NUAA-SIRST/50_50"
ln -sfn "$DATA_SRC/images" "$VIEW/NUAA-SIRST/images"
ln -sfn "$DATA_SRC/masks" "$VIEW/NUAA-SIRST/masks"
cp "$SPLIT_SRC/train.txt" "$VIEW/NUAA-SIRST/50_50/train.txt"
cp "$SPLIT_SRC/test.txt" "$VIEW/NUAA-SIRST/50_50/test.txt"
rm -f "$VIEW/NUAA-SIRST/trainval.txt" "$VIEW/NUAA-SIRST/test.txt"

python - << PY
from pathlib import Path
view = Path(r"$VIEW") / "NUAA-SIRST"
train = [x.strip() for x in (view / "50_50" / "train.txt").read_text().splitlines() if x.strip()]
test = [x.strip() for x in (view / "50_50" / "test.txt").read_text().splitlines() if x.strip()]
if len(train) != 213 or len(test) != 214:
    raise SystemExit(f"official split size mismatch: train={len(train)} test={len(test)}")
if set(train) & set(test):
    raise SystemExit("official train/test overlap")
missing = [i for i in train + test if not (view / "images" / f"{Path(i).stem}.png").is_file()]
if missing:
    raise SystemExit(f"missing images: {missing[:5]}")
print(f"official split ok: train={len(train)} test={len(test)}")
PY

run_one() {
  local kd="$1"
  local tag="$2"
  local work="$DNA/compress_runs/strong_teacher_nuaa_mild_${tag}"
  mkdir -p "$work"
  echo "===== lambda_kd=${kd}  work=${work} ====="
  (
    cd "$DNA"
    python -u compress_train.py --mode pipeline \
      --teacher_ckpt "$TEACHER" \
      --dataset NUAA-SIRST \
      --root "$VIEW" \
      --split_method 50_50 \
      --epochs "$EPOCHS" \
      --train_batch_size "$BATCH" \
      --test_batch_size "$BATCH" \
      --workers "$WORKERS" \
      --train_aug resize \
      --score_batches 50 \
      --alpha 0.7 \
      --dilate 3 \
      --prune_rates "$PRUNE_RATES" \
      --lambda_seg 1.0 \
      --lambda_kd "$kd" \
      --lambda_region 0.5 \
      --lr 0.05 \
      --optimizer Adagrad \
      --gpus "$GPUS" \
      --work_dir "$work"
  )
  local latest
  latest="$(ls -1dt "$work"/NUAA-SIRST_pipeline_* | head -n 1)"
  echo "[done] lambda_kd=${kd}"
  echo "[done] student: $latest/student_best.pth.tar"
  echo "next: python scripts/eval_dna_strong_teacher_nuaa.py --student-ckpt $latest/student_best.pth.tar --out-dir results/ex04_baselines/dna_strong_teacher_mild_${tag}"
}

case "$KD" in
  both)
    run_one 0.5 kd05
    run_one 0 kd0
    ;;
  0.5)
    run_one 0.5 kd05
    ;;
  0)
    run_one 0 kd0
    ;;
  *)
    echo "KD must be both, 0.5, or 0" >&2
    exit 1
    ;;
esac
