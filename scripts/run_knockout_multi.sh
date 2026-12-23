#!/usr/bin/env bash
# =============================================================================
# Fig. 8 扩展：多骨干无重训敲除曲线
#   默认：DNA-Net/NUAA + MSHNet/NUAA + UIU-Net/NUAA
#   Random = 5 种子均值 ± 标准差
#   ℓ1     = Bottom-k by ℓ1（删最小权重通道）
#
# 用法（项目根目录）：
#   cd ~/autodl-tmp/Infrared-detection-model
#   bash scripts/run_knockout_multi.sh
#
# 可选：
#   JOBS="dna:NUAA-SIRST msh:NUAA-SIRST uiu:NUAA-SIRST dna:SIRST-V2" bash scripts/run_knockout_multi.sh
#   SMOKE=1 bash scripts/run_knockout_multi.sh        # 冒烟：少量比例 + 8 张图
#   RANDOM_SEEDS=0,1,2,3,4
#   DEVICE=cuda
#   覆盖权重：DNA_NUAA_SIRST_TEACHER=... 等（见下方 find_teacher）
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1
# 服务器上该变量可能是空值或非法值，libgomp 会报错；只接受正整数
if ! [[ "${OMP_NUM_THREADS:-}" =~ ^[1-9][0-9]*$ ]]; then
  export OMP_NUM_THREADS=4
fi

JOBS="${JOBS:-dna:NUAA-SIRST msh:NUAA-SIRST uiu:NUAA-SIRST dna:SIRST-V2}"
RANDOM_SEEDS="${RANDOM_SEEDS:-0,1,2,3,4}"
RATIOS="${RATIOS:-0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5}"
DEVICE="${DEVICE:-cuda}"
SMOKE="${SMOKE:-0}"
DATA_ROOT="${DATA_ROOT:-$ROOT/RDANet-main/datasets}"
OUT_ROOT="${OUT_ROOT:-$ROOT/outputs/knockout_multi}"
LIMIT=0
if [[ "$SMOKE" == "1" ]]; then
  RATIOS="0,0.1,0.3"
  LIMIT=8
  OUT_ROOT="${OUT_ROOT}_smoke"
fi
mkdir -p "$OUT_ROOT" logs

fmt_hms() {
  local s=$1
  printf "%02d:%02d:%02d" $((s/3600)) $(((s%3600)/60)) $((s%60))
}

repo_candidates() {
  case "$1" in
    dna) echo "DNANet Infrared-Small-Target-Detection-master" ;;
    # 服务器上的正式目录名是 MSHNet-main / IEEE_TIP_UIU-Net-main；
    # 同名的 MSHNet / UIUNet 可能只是空目录或代码副本，不能只看目录是否存在
    msh) echo "MSHNet-main MSHNet" ;;
    uiu) echo "IEEE_TIP_UIU-Net-main UIUNet" ;;
  esac
}

# 选出同时具备教师权重和 compress/ 包的仓库目录
repo_dir() {
  local bb="$1" ds="$2" d repo tch
  for d in $(repo_candidates "$bb"); do
    repo="$ROOT/$d"
    [[ -d "$repo/compress" ]] || continue
    tch="$(find_teacher "$bb" "$ds" "$repo")"
    if [[ -n "$tch" && -f "$tch" ]]; then
      echo "$repo"
      return
    fi
  done
}

report_missing_teacher() {
  local bb="$1" ds="$2" d repo
  echo "[err] teacher for $bb/$ds not found. searched:"
  for d in $(repo_candidates "$bb"); do
    repo="$ROOT/$d"
    if [[ ! -d "$repo" ]]; then
      echo "  - $repo  (目录不存在)"
    elif [[ ! -d "$repo/compress" ]]; then
      echo "  - $repo  (缺少 compress/)"
    else
      echo "  - $repo  teacher=$(find_teacher "$bb" "$ds" "$repo")"
    fi
  done
}

# 主实验使用的教师权重（目录名里的日期不是可排序格式，必须写死）
find_teacher() {
  local bb="$1" ds="$2" repo="$3" f=""
  local key="${bb}_${ds//-/_}_TEACHER"
  if [[ -n "${!key:-}" ]]; then echo "${!key}"; return; fi
  case "${bb}:${ds}" in
    dna:NUAA-SIRST) f="$repo/result/NUAA-SIRST_DNANet_14_10_2026_11_07_43_wDS/mIoU__DNANet_NUAA-SIRST_epoch.pth.tar" ;;
    dna:SIRST-V2)   f="$repo/result/SIRST-V2_DNANet_14_10_2026_23_22_42_wDS/mIoU__DNANet_SIRST-V2_epoch.pth.tar" ;;
    dna:NUDT-SIRST) f="$repo/result/NUDT-SIRST_DNANet_14_10_2026_13_20_32_wDS/mIoU__DNANet_NUDT-SIRST_epoch.pth.tar" ;;
    dna:IRSTD-1k)   f="$repo/result/IRSTD-1k_DNANet_14_10_2026_18_22_49_wDS/mIoU__DNANet_IRSTD-1k_epoch.pth.tar" ;;
    msh:*) f="$(ls -1d "$repo"/weight/MSHNet-${ds}-*/weight.pkl 2>/dev/null | tail -1 || true)" ;;
    uiu:*) f="$(ls -1d "$repo"/saved_models/uiunet_irstd/${ds}_*/uiunet_best.pth.tar 2>/dev/null | tail -1 || true)" ;;
  esac
  echo "$f"
}

# 主实验 scores.pt；找不到则由 eval 脚本现场计算
find_scores() {
  local bb="$1" ds="$2" repo="$3" f=""
  local key="${bb}_${ds//-/_}_SCORES"
  if [[ -n "${!key:-}" ]]; then echo "${!key}"; return; fi
  case "${bb}:${ds}" in
    dna:NUAA-SIRST) f="$repo/compress_runs/NUAA-SIRST_pipeline_20261029_181406/scores.pt" ;;
    dna:SIRST-V2)   f="$repo/compress_runs/SIRST-V2_pipeline_20261029_200429/scores.pt" ;;
    msh:NUAA-SIRST) f="$repo/compress_runs/NUAA-SIRST_pipeline_20261105_120118/scores.pt" ;;
    uiu:NUAA-SIRST) f="$repo/compress_runs/NUAA-SIRST_pipeline_20261104_143259/scores.pt" ;;
  esac
  if [[ -z "$f" || ! -f "$f" ]]; then
    f="$(ls -1d "$repo"/compress_runs/${ds}_pipeline_*/scores.pt "$repo"/compress_runs/${ds}_*/${ds}_score_*/scores.pt 2>/dev/null | tail -1 || true)"
  fi
  echo "$f"
}

read -r -a JOB_ARR <<< "$JOBS"
N=${#JOB_ARR[@]}
T0=$(date +%s)
I=0
echo "======== 敲除曲线：共 ${N} 组 ========"
for j in "${JOB_ARR[@]}"; do echo "  - $j"; done
echo "random seeds: $RANDOM_SEEDS"
echo "ratios: $RATIOS"
echo "out: $OUT_ROOT"

for j in "${JOB_ARR[@]}"; do
  I=$((I + 1))
  bb="${j%%:*}"
  ds="${j#*:}"
  repo="$(repo_dir "$bb" "$ds")"
  if [[ -z "$repo" ]]; then
    report_missing_teacher "$bb" "$ds"
    exit 1
  fi
  tch="$(find_teacher "$bb" "$ds" "$repo")"
  [[ -d "$DATA_ROOT/$ds" ]] || { echo "[err] dataset missing: $DATA_ROOT/$ds"; exit 1; }
  scores="$(find_scores "$bb" "$ds" "$repo")"
  out="$OUT_ROOT/${bb}_${ds}"
  mkdir -p "$out"

  now=$(date +%s)
  el=$((now - T0))
  echo ""
  echo "------------------------------------------------------------------------------"
  echo "[进度] ${I}/${N}  ${bb} / ${ds}   已用时=$(fmt_hms $el)"
  echo "  teacher: $tch"
  echo "  scores : ${scores:-<将现场计算>}"
  echo "------------------------------------------------------------------------------"

  cmd=(python -u scripts/eval_knockout_multi.py
    --backbone "$bb"
    --repo "$repo"
    --teacher-ckpt "$tch"
    --dataset "$ds"
    --data-root "$DATA_ROOT"
    --out-dir "$out"
    --ratios "$RATIOS"
    --random-seeds "$RANDOM_SEEDS"
    --device "$DEVICE"
    --limit "$LIMIT"
    --resume)
  if [[ -n "$scores" ]]; then
    cmd+=(--scores-path "$scores")
  fi
  "${cmd[@]}" 2>&1 | tee "$out/run.log"

  now=$(date +%s)
  el=$((now - T0))
  if (( I < N )); then
    rem=$(( el / I * (N - I) ))
    echo "[预估] 已完成 ${I}/${N}，剩余约 $(fmt_hms $rem)"
  fi
done

PLOT_JOBS="$(echo "$JOBS" | tr ' ' ',')"
python -u scripts/plot_knockout_multi.py --root "$OUT_ROOT" --jobs "$PLOT_JOBS" \
  --out "$OUT_ROOT/fig_knockout_multi"
# 论文 Fig. 8 推荐版：三个骨干 / NUAA 横排
python -u scripts/plot_knockout_multi.py --root "$OUT_ROOT" \
  --jobs "dna:NUAA-SIRST,msh:NUAA-SIRST,uiu:NUAA-SIRST" \
  --out "$OUT_ROOT/fig_knockout_nuaa" || true
echo "[done] $(date)  总耗时=$(fmt_hms $(( $(date +%s) - T0 )))  结果: $OUT_ROOT"
