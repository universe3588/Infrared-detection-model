#!/usr/bin/env bash
# Check and disable gitignore rules that hide weights, deploy artifacts, and training logs.
# Safe to re-run. Does not git add / commit / pull.
set -euo pipefail

if [[ -d .git ]]; then
  REPO_ROOT="$(pwd)"
elif [[ -d "${HOME}/autodl-tmp/Infrared-detection-model/.git" ]]; then
  REPO_ROOT="${HOME}/autodl-tmp/Infrared-detection-model"
elif [[ -d /root/autodl-tmp/Infrared-detection-model/.git ]]; then
  REPO_ROOT="/root/autodl-tmp/Infrared-detection-model"
else
  echo "ERROR: cannot find the git repo. cd into the project root and rerun."
  exit 1
fi

cd "$REPO_ROOT"
echo "REPO_ROOT=$REPO_ROOT"
echo

CHECK_PATHS=(
  "UIUNet/saved_models"
  "MSHNet/weight"
  "RDANet-main/weights"
  "DNANet/compress_runs"
  "UIUNet/compress_runs"
  "UIUNet/logs"
  "SCTransNet/log"
  "SCTransNet/otherlogs"
  "Lightweight model comparison/L2SKNet/log"
  "deploy_rk3588/outputs"
)

check_paths() {
  local title="$1"
  echo "===== ${title} ====="
  local p
  for p in "${CHECK_PATHS[@]}"; do
    if [[ ! -e "$p" ]]; then
      echo "MISSING  $p"
      continue
    fi
    if git check-ignore -q -- "$p"; then
      echo "IGNORED  $p  <= $(git check-ignore -v -- "$p" || true)"
    else
      echo "VISIBLE  $p"
    fi
  done
  echo
}

echo "===== 1) 检查当前屏蔽 ====="
echo "----- git status -sb -----"
git status -sb
echo
echo "----- 根目录 .gitignore -----"
if [[ -f .gitignore ]]; then
  cat .gitignore
else
  echo "(no .gitignore)"
fi
echo
echo "----- 相关忽略规则 -----"
grep -nE 'saved_models|weight/|weights/|\*\.pth|\*\.pt|\*\.ckpt|\*\.pkl|\*\.onnx|\*\.rknn|\*\.so|\*\.log|compress_runs|^logs/|^log/|otherlogs' \
  .gitignore DNANet/.gitignore "Lightweight model comparison/L2SKNet/.gitignore" 2>/dev/null || echo "(none)"
echo
echo "----- .git/info/exclude -----"
cat .git/info/exclude
echo
echo "----- core.excludesfile -----"
git config --get core.excludesfile || echo "(local unset)"
git config --global --get core.excludesfile || echo "(global unset)"
echo
check_paths "路径是否被忽略"

echo "===== 当前被忽略的权重/日志（最多 80 行） ====="
git status --ignored --short | grep -E 'saved_models|/weight|/weights|compress_runs|/logs/|/log/|otherlogs|\.pth|\.pt|\.pkl|\.onnx|\.rknn|\.so|\.log' | head -n 80 || echo "(none)"
echo

echo "===== 2) 关闭屏蔽 ====="
ts="$(date +%Y%m%d_%H%M%S)"
backup_dir=".gitignore_backup_${ts}"
mkdir -p "$backup_dir"

if [[ -f .gitignore ]]; then
  cp .gitignore "$backup_dir/root.gitignore"
fi
if [[ -f DNANet/.gitignore ]]; then
  cp DNANet/.gitignore "$backup_dir/DNANet.gitignore"
fi
if [[ -f "Lightweight model comparison/L2SKNet/.gitignore" ]]; then
  cp "Lightweight model comparison/L2SKNet/.gitignore" "$backup_dir/L2SKNet.gitignore"
fi
echo "backup dir: $REPO_ROOT/$backup_dir"

cat > .gitignore << 'EOF'
# Never commit GitHub tokens or AutoDL credential files
.git-credentials
*.token
.env
.env.*
# ===== 缓存 =====
__pycache__/
*.pyc
*.pyo
# 数据集大文件（如被误 add）
RDANet-main/datasets/**/images/
RDANet-main/datasets/**/masks/

# 论文独立 git 仓库 / 备份，外层不跟踪
面向边缘部署的红外弱小目标检测可迁移压缩框架/
面向边缘部署的红外弱小目标检测可迁移压缩框架.zip
knockout_iou_nuaa.csv.bak
EOF

if [[ -f DNANet/.gitignore ]]; then
  sed -i '/^\*\.so$/d; /^\*\.log$/d; /^# C extensions$/d' DNANet/.gitignore
fi
if [[ -f "Lightweight model comparison/L2SKNet/.gitignore" ]]; then
  sed -i '/^log\/$/d' "Lightweight model comparison/L2SKNet/.gitignore"
fi

echo "已更新:"
echo "  .gitignore"
echo "  DNANet/.gitignore"
echo "  Lightweight model comparison/L2SKNet/.gitignore"
echo

echo "===== 3) 复查 ====="
echo "----- 新的根目录 .gitignore -----"
cat .gitignore
echo
check_paths "关闭后路径是否可见"

echo "===== git 现在能看到的未跟踪权重/日志（最多 80 行） ====="
git status --short | grep -E 'saved_models|/weight|/weights|compress_runs|/logs/|/log/|otherlogs|\.pth|\.onnx|\.rknn|\.log' | head -n 80 || echo "(none)"
echo

still_ignored=0
for p in "${CHECK_PATHS[@]}"; do
  if [[ -e "$p" ]] && git check-ignore -q -- "$p"; then
    still_ignored=1
  fi
done

if [[ "$still_ignored" -eq 0 ]]; then
  echo "DONE: 权重、部署产物、训练日志已对 Git 可见。"
  echo "注意: 这只是取消忽略，还没有 git add / commit。"
  echo "注意: 现在不要 git pull，远程 origin/master 可能仍是旧 .gitignore。"
else
  echo "WARN: 仍有路径被忽略，请把上面 IGNORED 行发回来。"
  exit 2
fi
