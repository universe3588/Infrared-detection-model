#!/usr/bin/env python3
"""把 NUAA-SIRST 测试集准备成板端可直接读取的原始文件。

板上没有 numpy / PIL，因此在 PC 上完成与 DNA-Net 测试相同的几何变换：
  - 图像：RGB，双线性缩放到 256x256，保存为 uint8 NHWC 原始字节
  - 掩膜：最近邻缩放到 256x256，保存为 0/1 原始字节

用法：
  python deploy_rk3588/prepare_nuaa_board_eval.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "RDANet-main" / "datasets" / "NUAA-SIRST"))
    ap.add_argument("--out", default=str(ROOT / "deploy_rk3588" / "outputs" / "board_eval_nuaa"))
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()

    data = Path(args.data_root)
    out = Path(args.out)
    img_out = out / "images"
    mask_out = out / "masks"
    img_out.mkdir(parents=True, exist_ok=True)
    mask_out.mkdir(parents=True, exist_ok=True)

    ids = [x.strip() for x in (data / "test.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    ids = [Path(x).stem for x in ids]
    for stem in ids:
        img = Image.open(data / "images" / f"{stem}.png").convert("RGB")
        mask = Image.open(data / "masks" / f"{stem}.png").convert("L")
        img = img.resize((args.size, args.size), Image.BILINEAR)
        mask = mask.resize((args.size, args.size), Image.NEAREST)
        (img_out / f"{stem}.rgb").write_bytes(img.tobytes())
        mask_bin = bytes(1 if p > 127 else 0 for p in mask.tobytes())
        (mask_out / f"{stem}.bin").write_bytes(mask_bin)

    (out / "ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    print(f"[save] {out}  n={len(ids)}  size={args.size}")


if __name__ == "__main__":
    main()
