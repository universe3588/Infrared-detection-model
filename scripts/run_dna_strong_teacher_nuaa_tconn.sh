#!/usr/bin/env bash
# 轻剪枝学生的教师引导恢复。
# 起点：strong_teacher_nuaa_light_kd05 剪完后的 student_init.pth.tar
# 剪枝率和原来的蒸馏损失保持不变。
# 新增：教师概率已经超过 0.5 的像素，学生也要抬过 0.5。
# 选模：mIoU 不低于 0.7626，且距离本轮最佳 mIoU 不超过 0.01 的轮次里，保存 Fa 最低的权重。
# 测试口径不变：阈值 0.5，不做闭运算。
#
# 用法：
#   cd ~/autodl-tmp/Infrared-detection-model
#   bash scripts/run_dna_strong_teacher_nuaa_tconn.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DNA="$ROOT/DNANet"
DATA_SRC="${DATA_SRC:-$ROOT/RDANet-main/datasets/NUAA-SIRST}"
SPLIT_SRC="${SPLIT_SRC:-$DNA/dataset/NUAA-SIRST/50_50}"
TEACHER="${TEACHER:-$DNA/result/public_nuaa/DNANet_resnet18_nuaa.pth.tar}"
VIEW="$ROOT/results/ex04_baselines/dna_strong_teacher/nuaa_official_root"
SRC_RUN="${SRC_RUN:-$DNA/compress_runs/strong_teacher_nuaa_light_kd05/NUAA-SIRST_pipeline_20261226_114225}"
STUDENT="${STUDENT:-$SRC_RUN/student_init.pth.tar}"
KEEP="${KEEP:-$SRC_RUN/keep_masks.pt}"
WORK="$DNA/compress_runs/strong_teacher_nuaa_light_tconn"
EPOCHS="${EPOCHS:-200}"
BATCH="${BATCH:-8}"
WORKERS="${WORKERS:-4}"
GPUS="${GPUS:-0}"
LR="${LR:-0.005}"
LAMBDA_TCONN="${LAMBDA_TCONN:-0.05}"

export PYTHONUNBUFFERED=1

need() {
  if [[ ! -e "$1" ]]; then
    echo "missing: $1" >&2
    exit 1
  fi
}

need "$TEACHER"
need "$STUDENT"
need "$KEEP"
need "$DATA_SRC/images"
need "$DATA_SRC/masks"
need "$SPLIT_SRC/train.txt"
need "$SPLIT_SRC/test.txt"
need "$DNA/compress_train.py"

mkdir -p "$VIEW/NUAA-SIRST/50_50" "$WORK"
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

cd "$DNA"
python -u compress_train.py --mode distill \
  --teacher_ckpt "$TEACHER" \
  --student_ckpt "$STUDENT" \
  --keep_path "$KEEP" \
  --dataset NUAA-SIRST \
  --root "$VIEW" \
  --split_method 50_50 \
  --epochs "$EPOCHS" \
  --train_batch_size "$BATCH" \
  --test_batch_size "$BATCH" \
  --workers "$WORKERS" \
  --train_aug resize \
  --prune_rates 0.05,0.10,0.20,0.30,0.40 \
  --lambda_seg 1.0 \
  --lambda_kd 0.5 \
  --lambda_region 0.5 \
  --lambda_fill 0.0 \
  --lambda_bg 0.0 \
  --lambda_tconn "$LAMBDA_TCONN" \
  --iou_floor 0.7626 \
  --iou_slack 0.01 \
  --lr "$LR" \
  --optimizer Adagrad \
  --gpus "$GPUS" \
  --work_dir "$WORK"

latest="$(ls -1dt "$WORK"/NUAA-SIRST_distill_* | head -n 1)"
echo "[done] run dir: $latest"
echo "[done] best IoU: $latest/student_best.pth.tar"
echo "[done] best Fa near best IoU: $latest/student_fa.pth.tar"
echo "next: python scripts/eval_dna_strong_teacher_nuaa.py --student-ckpt $latest/student_fa.pth.tar --out-dir results/ex04_baselines/dna_strong_teacher_light_tconn"
echo "also eval student_best under the same 0.5 threshold"
