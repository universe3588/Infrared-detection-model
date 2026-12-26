#!/usr/bin/env bash
# 官方 NUAA 划分上的更轻剪枝恢复实验。
# 教师固定为公开 DNA-Net 权重。
# 剪枝率：0.05,0.10,0.20,0.30,0.40
# 蒸馏：lambda_seg=1，lambda_region=0.5，lambda_kd=0.5
# 这一档剪完后学生起点已经不低，继续用 lr=0.05 容易把预测打成全背景，mIoU 掉成 0。
# 因此默认学习率改为 0.005。
#
# 判定：官方 214 张上，公开教师 IoU=0.7926。
# 若学生仍低 3 个百分点以上，即 IoU < 0.7626，则当前 DNA-Net 压缩方案失败，不再扫蒸馏权重。
#
# 用法：
#   cd ~/autodl-tmp/Infrared-detection-model
#   bash scripts/run_dna_strong_teacher_nuaa_light.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DNA="$ROOT/DNANet"
DATA_SRC="${DATA_SRC:-$ROOT/RDANet-main/datasets/NUAA-SIRST}"
SPLIT_SRC="${SPLIT_SRC:-$DNA/dataset/NUAA-SIRST/50_50}"
TEACHER="${TEACHER:-$DNA/result/public_nuaa/DNANet_resnet18_nuaa.pth.tar}"
VIEW="$ROOT/results/ex04_baselines/dna_strong_teacher/nuaa_official_root"
WORK="$DNA/compress_runs/strong_teacher_nuaa_light_kd05"
EPOCHS="${EPOCHS:-200}"
BATCH="${BATCH:-8}"
WORKERS="${WORKERS:-4}"
GPUS="${GPUS:-0}"
LR="${LR:-0.005}"
PRUNE_RATES="${PRUNE_RATES:-0.05,0.10,0.20,0.30,0.40}"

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
  --lambda_kd 0.5 \
  --lambda_region 0.5 \
  --lr "$LR" \
  --optimizer Adagrad \
  --gpus "$GPUS" \
  --work_dir "$WORK"

latest="$(ls -1dt "$WORK"/NUAA-SIRST_pipeline_* | head -n 1)"
echo "[done] run dir: $latest"
echo "[done] student: $latest/student_best.pth.tar"
echo "next: python scripts/eval_dna_strong_teacher_nuaa.py --student-ckpt $latest/student_best.pth.tar --out-dir results/ex04_baselines/dna_strong_teacher_light_kd05"
echo "rule: official IoU < 0.7626 means this compression setting failed"
