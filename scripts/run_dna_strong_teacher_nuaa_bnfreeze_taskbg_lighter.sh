#!/usr/bin/env bash
# 官方 NUAA 划分第 3 步：打分保持第 2 步设置，只把剪枝率再降一档。
# 教师固定为公开 DNA-Net 权重。
# 打分：冻住 BN，I_task 背景权重 1.0，I_contrast 不变。
# 配额改为 0.05,0.10,0.15,0.20,0.25。
# 这组配额是经验试探，不是搜索得到的最优值。
# 预期保留宽度约为 15,29,54,102,192。
# 蒸馏配方与第 2 步相同。
# 测试口径不变：阈值 0.5，不做闭运算。
#
# 用法：
#   cd ~/autodl-tmp/Infrared-detection-model
#   bash scripts/run_dna_strong_teacher_nuaa_bnfreeze_taskbg_lighter.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DNA="$ROOT/DNANet"
DATA_SRC="${DATA_SRC:-$ROOT/RDANet-main/datasets/NUAA-SIRST}"
SPLIT_SRC="${SPLIT_SRC:-$DNA/dataset/NUAA-SIRST/50_50}"
TEACHER="${TEACHER:-$DNA/result/public_nuaa/DNANet_resnet18_nuaa.pth.tar}"
VIEW="$ROOT/results/ex04_baselines/dna_strong_teacher/nuaa_official_root"
WORK="$DNA/compress_runs/strong_teacher_nuaa_bnfreeze_taskbg_lighter_kd05"
OUT="$ROOT/results/ex04_baselines/dna_strong_teacher_bnfreeze_taskbg_lighter_kd05"
EPOCHS="${EPOCHS:-200}"
BATCH="${BATCH:-8}"
WORKERS="${WORKERS:-4}"
GPUS="${GPUS:-0}"
LR="${LR:-0.005}"
PRUNE_RATES="${PRUNE_RATES:-0.05,0.10,0.15,0.20,0.25}"
SCORE_BG_WEIGHT="${SCORE_BG_WEIGHT:-1.0}"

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

echo "[step3] lighter prune, frozen BN, score_bg_weight=$SCORE_BG_WEIGHT, rates=$PRUNE_RATES"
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
  --score_bg_weight "$SCORE_BG_WEIGHT" \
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

python - << PY
import json
from pathlib import Path
run = Path(r"$latest")
args = json.loads((run / "args.json").read_text(encoding="utf-8"))
print("[check] prune_rates=", args.get("prune_rates"))
print("[check] score_bg_weight=", args.get("score_bg_weight"))
if args.get("prune_rates") != "0.05,0.10,0.15,0.20,0.25":
    raise SystemExit("unexpected prune_rates")
if float(args.get("score_bg_weight", -1)) != 1.0:
    raise SystemExit("unexpected score_bg_weight")
PY

cd "$ROOT"
python -u scripts/eval_dna_strong_teacher_nuaa.py \
  --student-ckpt "$latest/student_best.pth.tar" \
  --out-dir "$OUT"

echo "[done] eval: $OUT/dna_strong_teacher_latest.json"
echo "check: official 214 IoU/Fa, Misc_60/Misc_137 connectivity, Fa vs 11.84 and 4.99"
