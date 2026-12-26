#!/usr/bin/env bash
# 官方 NUAA 划分：沿用第 2 步轻剪枝配额，只改蒸馏损失。
# 起点：strong_teacher_nuaa_bnfreeze_taskbg_light_kd05 剪完后的 student_init.pth.tar
# 配额保持 0.05,0.10,0.20,0.30,0.40，宽度约为 15,29,51,90,154。
# 新增 logit 空间成对约束：
#   教师判为目标、学生 logit 仍低于 0 的像素，把学生抬起来；
#   教师判为背景、学生 logit 仍高于 0 的像素，把学生压下去。
# 这项损失用 BCE-with-logits，饱和像素仍有梯度。
# 原来的 seg / region / sigmoid-KD 保持不变。
# 选模仍按最佳 mIoU 保存 student_best；同时在 IoU>=0.7626 且距最佳不超过 0.01 的轮次里保存 student_fa。
# 主结果看 student_best。测试口径不变：阈值 0.5，不做闭运算。
#
# 用法：
#   cd ~/autodl-tmp/Infrared-detection-model
#   bash scripts/run_dna_strong_teacher_nuaa_bnfreeze_taskbg_light_logitpair.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DNA="$ROOT/DNANet"
DATA_SRC="${DATA_SRC:-$ROOT/RDANet-main/datasets/NUAA-SIRST}"
SPLIT_SRC="${SPLIT_SRC:-$DNA/dataset/NUAA-SIRST/50_50}"
TEACHER="${TEACHER:-$DNA/result/public_nuaa/DNANet_resnet18_nuaa.pth.tar}"
VIEW="$ROOT/results/ex04_baselines/dna_strong_teacher/nuaa_official_root"
SRC_RUN="${SRC_RUN:-$DNA/compress_runs/strong_teacher_nuaa_bnfreeze_taskbg_light_kd05/NUAA-SIRST_pipeline_20261226_184639}"
STUDENT="${STUDENT:-$SRC_RUN/student_init.pth.tar}"
KEEP="${KEEP:-$SRC_RUN/keep_masks.pt}"
WORK="$DNA/compress_runs/strong_teacher_nuaa_bnfreeze_taskbg_light_logitpair"
OUT="$ROOT/results/ex04_baselines/dna_strong_teacher_bnfreeze_taskbg_light_logitpair"
EPOCHS="${EPOCHS:-200}"
BATCH="${BATCH:-8}"
WORKERS="${WORKERS:-4}"
GPUS="${GPUS:-0}"
LR="${LR:-0.005}"
LAMBDA_LOGIT_PAIR="${LAMBDA_LOGIT_PAIR:-0.01}"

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
need "$DNA/compress/losses.py"
need "$ROOT/scripts/eval_dna_strong_teacher_nuaa.py"

mkdir -p "$VIEW/NUAA-SIRST/50_50" "$WORK" "$OUT"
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

echo "[logitpair] step2 init, rates=0.05,0.10,0.20,0.30,0.40, lambda_logit_pair=$LAMBDA_LOGIT_PAIR"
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
  --lambda_tconn 0.0 \
  --lambda_logit_pair "$LAMBDA_LOGIT_PAIR" \
  --iou_floor 0.7626 \
  --iou_slack 0.01 \
  --lr "$LR" \
  --optimizer Adagrad \
  --gpus "$GPUS" \
  --work_dir "$WORK"

latest="$(ls -1dt "$WORK"/NUAA-SIRST_distill_* | head -n 1)"
echo "[done] run dir: $latest"
echo "[done] best IoU: $latest/student_best.pth.tar"
if [[ -f "$latest/student_fa.pth.tar" ]]; then
  echo "[done] best Fa near best IoU: $latest/student_fa.pth.tar"
fi

python - << PY
import json
from pathlib import Path
run = Path(r"$latest")
args = json.loads((run / "args.json").read_text(encoding="utf-8"))
print("[check] prune_rates=", args.get("prune_rates"))
print("[check] lambda_logit_pair=", args.get("lambda_logit_pair"))
print("[check] student_ckpt=", args.get("student_ckpt"))
if args.get("prune_rates") != "0.05,0.10,0.20,0.30,0.40":
    raise SystemExit("unexpected prune_rates")
if float(args.get("lambda_logit_pair", -1)) != float("$LAMBDA_LOGIT_PAIR"):
    raise SystemExit("unexpected lambda_logit_pair")
if float(args.get("lambda_tconn", -1)) != 0.0:
    raise SystemExit("unexpected lambda_tconn")
PY

cd "$ROOT"
python -u scripts/eval_dna_strong_teacher_nuaa.py \
  --student-ckpt "$latest/student_best.pth.tar" \
  --out-dir "$OUT"

echo "[done] eval: $OUT/dna_strong_teacher_latest.json"
echo "check: official 214 IoU/Fa vs step2 0.7753/11.84, Misc_60 connectivity, leak-free 42 Fa"
