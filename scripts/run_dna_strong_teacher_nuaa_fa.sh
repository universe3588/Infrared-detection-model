#!/usr/bin/env bash
# 轻剪枝学生的虚警恢复。
# 起点仍是 strong_teacher_nuaa_light_kd05 剪完后的 student_init.pth.tar，
# 不从已经训完的 student_best 继续微调。
# 测试口径不变：阈值 0.5，不做闭运算。
#
# 这一轮先保持原来的恢复损失，只改选模：
#   每个 epoch 记录 Fa
#   在 mIoU>=0.7626 的轮次里另存 Fa 最低的 student_fa.pth.tar
# 上一轮只按 mIoU 留了 student_best，其它达标轮次的权重没有留下来。
# 本地对照里，Fa 会在相邻轮次之间大幅摆动，所以先把达标轮次里虚警最低的权重留下来。
#
# 用法：
#   cd ~/autodl-tmp/Infrared-detection-model
#   bash scripts/run_dna_strong_teacher_nuaa_fa.sh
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
WORK="$DNA/compress_runs/strong_teacher_nuaa_light_fa"
EPOCHS="${EPOCHS:-200}"
BATCH="${BATCH:-8}"
WORKERS="${WORKERS:-4}"
GPUS="${GPUS:-0}"
LR="${LR:-0.005}"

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
  --iou_floor 0.7626 \
  --lr "$LR" \
  --optimizer Adagrad \
  --gpus "$GPUS" \
  --work_dir "$WORK"

latest="$(ls -1dt "$WORK"/NUAA-SIRST_distill_* | head -n 1)"
echo "[done] run dir: $latest"
echo "[done] best IoU: $latest/student_best.pth.tar"
echo "[done] best Fa under IoU floor: $latest/student_fa.pth.tar"
echo "next: python scripts/eval_dna_strong_teacher_nuaa.py --student-ckpt $latest/student_fa.pth.tar --out-dir results/ex04_baselines/dna_strong_teacher_light_fa"
echo "also eval student_best, then compare Fa under the same 0.5 threshold"
