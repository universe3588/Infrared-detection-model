#!/usr/bin/env bash
# 官方 NUAA 划分：先冻住打分阶段 BN，再按原轻剪枝配额重跑。
# 教师固定为公开 DNA-Net 权重。
# 第 0 步：不剪枝切片，确认起点回到公开教师附近。
# 第 1 步：配额仍为 0.05,0.10,0.20,0.30,0.40，蒸馏配方与 0.7727 学生相同。
# 打分公式和蒸馏损失这一轮不改。
# 测试口径不变：阈值 0.5，不做闭运算。
#
# 用法：
#   cd ~/autodl-tmp/Infrared-detection-model
#   bash scripts/run_dna_strong_teacher_nuaa_bnfreeze_light.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DNA="$ROOT/DNANet"
DATA_SRC="${DATA_SRC:-$ROOT/RDANet-main/datasets/NUAA-SIRST}"
SPLIT_SRC="${SPLIT_SRC:-$DNA/dataset/NUAA-SIRST/50_50}"
TEACHER="${TEACHER:-$DNA/result/public_nuaa/DNANet_resnet18_nuaa.pth.tar}"
VIEW="$ROOT/results/ex04_baselines/dna_strong_teacher/nuaa_official_root"
WORK_INIT="$DNA/compress_runs/strong_teacher_nuaa_bnfreeze_noprune_init"
WORK="$DNA/compress_runs/strong_teacher_nuaa_bnfreeze_light_kd05"
OUT_INIT="$ROOT/results/ex04_baselines/dna_strong_teacher_bnfreeze_noprune_init"
OUT="$ROOT/results/ex04_baselines/dna_strong_teacher_bnfreeze_light_kd05"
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
need "$DNA/compress/importance.py"
need "$ROOT/scripts/eval_dna_strong_teacher_nuaa.py"

mkdir -p "$VIEW/NUAA-SIRST/50_50" "$WORK_INIT" "$WORK" "$OUT_INIT" "$OUT"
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

echo "[step0] no-prune init check with frozen BN"
cd "$DNA"
python -u compress_train.py --mode pipeline \
  --teacher_ckpt "$TEACHER" \
  --dataset NUAA-SIRST \
  --root "$VIEW" \
  --split_method 50_50 \
  --epochs 0 \
  --train_batch_size "$BATCH" \
  --test_batch_size "$BATCH" \
  --workers "$WORKERS" \
  --train_aug resize \
  --score_batches 50 \
  --alpha 0.7 \
  --dilate 3 \
  --prune_rates 0,0,0,0,0 \
  --lambda_seg 1.0 \
  --lambda_kd 0.5 \
  --lambda_region 0.5 \
  --lr "$LR" \
  --optimizer Adagrad \
  --gpus "$GPUS" \
  --work_dir "$WORK_INIT"

init_run="$(ls -1dt "$WORK_INIT"/NUAA-SIRST_pipeline_* | head -n 1)"
echo "[step0] init run: $init_run"

cd "$ROOT"
python -u scripts/eval_dna_strong_teacher_nuaa.py \
  --student-ckpt "$init_run/student_init.pth.tar" \
  --out-dir "$OUT_INIT"

python - << PY
import json
from pathlib import Path
rows = json.loads(Path(r"$OUT_INIT/dna_strong_teacher_latest.json").read_text(encoding="utf-8"))["rows"]
teacher = next(r for r in rows if r["model"] == "public_teacher" and r["split"] == "official_5050_test_214")
student = next(r for r in rows if r["model"] == "strong_student" and r["split"] == "official_5050_test_214")
print(
    f"[step0] teacher IoU={teacher['IoU']:.4f} Fa={teacher['Fa_1e6']:.2f}e-6 | "
    f"noprune init IoU={student['IoU']:.4f} Fa={student['Fa_1e6']:.2f}e-6"
)
if student["IoU"] < 0.790 or student["Fa_1e6"] > 3.0:
    raise SystemExit(
        "step0 failed: frozen-BN no-prune init did not return to the public teacher. "
        "Stop before light pruning."
    )
print("[step0] passed")
PY

echo "[step1] light prune with frozen BN"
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

cd "$ROOT"
python -u scripts/eval_dna_strong_teacher_nuaa.py \
  --student-ckpt "$latest/student_best.pth.tar" \
  --out-dir "$OUT"

echo "[done] eval: $OUT/dna_strong_teacher_latest.json"
echo "check: official 214 IoU/Fa, Misc_60/Misc_137 connectivity, and Fa vs previous 22.75"
