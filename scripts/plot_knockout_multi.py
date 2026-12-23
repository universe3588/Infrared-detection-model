#!/usr/bin/env python3
"""Fig. 8：多骨干无重训敲除曲线（Random = 多种子 mean ± std）。

python scripts/plot_knockout_multi.py --root outputs/knockout_multi --out outputs/knockout_multi/fig_knockout_multi
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = {"dna": "DNA-Net", "msh": "MSHNet", "uiu": "UIU-Net", "sctrans": "SCTransNet"}
SHORT = {"NUAA-SIRST": "NUAA", "NUDT-SIRST": "NUDT", "IRSTD-1k": "IRSTD-1k", "SIRST-V2": "SIRST-V2"}

C_TOP = (0.75, 0.15, 0.15)
C_BOT = (0.15, 0.55, 0.25)
C_RND = (0.40, 0.40, 0.40)
C_L1 = (0.20, 0.40, 0.75)


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    col = lambda k: np.array([float(r[k]) for r in rows])
    return {
        "x": col("remove_ratio") * 100,
        "topk_I": col("topk_I"),
        "bottomk_I": col("bottomk_I"),
        "bottomk_l1": col("bottomk_l1"),
        "random_mean": col("random_mean"),
        "random_std": col("random_std"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/knockout_multi")
    ap.add_argument("--jobs", default="dna:NUAA-SIRST,msh:NUAA-SIRST,uiu:NUAA-SIRST",
                    help="backbone:dataset 逗号分隔，按子图顺序")
    ap.add_argument("--out", default="")
    ap.add_argument("--ymax", type=float, default=0.85)
    args = ap.parse_args()

    jobs = []
    for spec in [s for s in args.jobs.split(",") if s.strip()]:
        bb, ds = spec.split(":")
        d = os.path.join(args.root, f"{bb}_{ds}")
        if os.path.isfile(os.path.join(d, "knockout.csv")):
            jobs.append((bb, ds, d))
        else:
            print(f"[skip] no data for {bb}/{ds}")
    if not jobs:
        raise SystemExit("no knockout csv found")

    n = len(jobs)
    ncols = n if n <= 3 else 2
    nrows = int(np.ceil(n / ncols))
    plt.rcParams["font.family"] = "serif"
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.0 * nrows), squeeze=False)

    n_seeds = 5
    for i, (bb, ds, d) in enumerate(jobs):
        ax = axes[i // ncols][i % ncols]
        D = read_csv(os.path.join(d, "knockout.csv"))
        meta_p = os.path.join(d, "meta.json")
        if os.path.isfile(meta_p):
            n_seeds = len(json.load(open(meta_p, encoding="utf-8")).get("random_seeds", [])) or n_seeds
        x = D["x"]
        ax.fill_between(x, np.clip(D["random_mean"] - D["random_std"], 0, None),
                        np.clip(D["random_mean"] + D["random_std"], 0, None),
                        color=C_RND, alpha=0.25, linewidth=0)
        ax.plot(x, D["topk_I"], "-o", color=C_TOP, lw=1.6, ms=4, label="Top-$k$ by $I$ (remove important)")
        ax.plot(x, D["bottomk_I"], "-s", color=C_BOT, lw=1.6, ms=4, label="Bottom-$k$ by $I$ (remove redundant)")
        ax.plot(x, D["random_mean"], "--d", color=C_RND, lw=1.4, ms=3.5,
                label=f"Random ({n_seeds} seeds, mean$\\pm$std)")
        ax.plot(x, D["bottomk_l1"], "-.^", color=C_L1, lw=1.4, ms=3.5,
                label=r"Bottom-$k$ by $\ell_1$ (remove smallest)")
        ax.set_xlim(0, x.max())
        ax.set_ylim(0, args.ymax)
        ax.set_xlabel("Removed channels (%)")
        ax.set_ylabel("IoU")
        ax.grid(True, ls=":", alpha=0.6)
        ax.set_title(f"({chr(97 + i)}) {NAMES.get(bb, bb)} / {SHORT.get(ds, ds)}", fontsize=11)
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2 if n > 1 else 1, fontsize=8.5,
               frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.86 if nrows == 1 else 0.92))
    out = args.out or os.path.join(args.root, "fig_knockout_multi")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    print(f"[save] {out}.png / .pdf")


if __name__ == "__main__":
    main()
