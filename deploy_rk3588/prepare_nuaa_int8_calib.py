#!/usr/bin/env python3
"""从 NUAA-SIRST 训练集生成 INT8 校准图。

只用 trainval.txt，排除 test.txt。图像按部署输入做 RGB 双线性缩放到 256x256。
校准列表写成相对路径，方便整目录拷到转换机。

用法：
  python deploy_rk3588/prepare_nuaa_int8_calib.py --num 100 --seed 42
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def stems(path: Path) -> list[str]:
    return [Path(x.strip()).stem for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "RDANet-main" / "datasets" / "NUAA-SIRST"))
    ap.add_argument("--out", default=str(ROOT / "deploy_rk3588" / "outputs" / "calib_nuaa_int8"))
    ap.add_argument("--num", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()

    data = Path(args.data)
    out = Path(args.out)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    train = stems(data / "trainval.txt")
    test = set(stems(data / "test.txt"))
    train = [s for s in train if s not in test]
    if len(train) < args.num:
        raise SystemExit(f"train images {len(train)} < {args.num}")
    rng = random.Random(args.seed)
    picked = sorted(rng.sample(train, args.num))

    lines = []
    for stem in picked:
        img = Image.open(data / "images" / f"{stem}.png").convert("RGB")
        img = img.resize((args.size, args.size), Image.BILINEAR)
        img.save(img_dir / f"{stem}.png")
        # 相对 deploy_rk3588/，便于在该目录执行 convert_rknn.py
        lines.append(f"outputs/calib_nuaa_int8/images/{stem}.png")

    (out / "calib_list.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "calib_ids.txt").write_text("\n".join(picked) + "\n", encoding="utf-8")
    print(f"[save] {out}  n={len(picked)}  seed={args.seed}  overlap_with_test=0")


if __name__ == "__main__":
    main()
