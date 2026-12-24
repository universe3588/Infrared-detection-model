#!/usr/bin/env python3
"""RK3588 板端：对已准备好的 NUAA 测试原始输入逐张推理，保存 float32 输出。

板上无 numpy。输入为 prepare_nuaa_board_eval.py 生成的 .rgb 文件。
输出为同名 .f32，供 PC 端按统一口径计算 IoU / Pd / Fa。

用法：
  python3 eval_iou_board.py --rknn student_nuaa.rknn --data board_eval_nuaa --out board_eval_nuaa/pred_fp16
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rknn_ctypes_bench as base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rknn", required=True)
    ap.add_argument("--data", required=True, help="含 ids.txt 与 images/*.rgb 的目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--core_mask", type=int, default=7)
    ap.add_argument("--lib", default=base.LIB_PATH)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ids = [x.strip() for x in open(os.path.join(args.data, "ids.txt"), encoding="utf-8") if x.strip()]
    if args.limit:
        ids = ids[: args.limit]
    os.makedirs(args.out, exist_ok=True)

    lib = ctypes.CDLL(args.lib)
    base.bind_lib(lib)
    ctx = ctypes.c_uint64(0)
    path = ctypes.c_char_p(os.path.abspath(args.rknn).encode("utf-8"))
    base.check(lib.rknn_init(ctypes.byref(ctx), path, 0, base.RKNN_FLAG_PRIOR_HIGH, None), "rknn_init")
    if hasattr(lib, "rknn_set_core_mask"):
        lib.rknn_set_core_mask(ctx.value, int(args.core_mask))

    in_attr = base.RKNNTensorAttr()
    in_attr.index = 0
    base.check(
        lib.rknn_query(ctx.value, base.RKNN_QUERY_INPUT_ATTR, ctypes.byref(in_attr), ctypes.sizeof(in_attr)),
        "query input",
    )
    out_attr = base.RKNNTensorAttr()
    out_attr.index = 0
    base.check(
        lib.rknn_query(ctx.value, base.RKNN_QUERY_OUTPUT_ATTR, ctypes.byref(out_attr), ctypes.sizeof(out_attr)),
        "query output",
    )
    in_dims = list(in_attr.dims[: in_attr.n_dims])
    out_dims = list(out_attr.dims[: out_attr.n_dims])
    print("input_dims", in_dims, "output_dims", out_dims, "out_elems", out_attr.n_elems, flush=True)

    expect = 256 * 256 * 3
    t0 = time.time()
    for i, stem in enumerate(ids, 1):
        raw = open(os.path.join(args.data, "images", stem + ".rgb"), "rb").read()
        if len(raw) != expect:
            raise SystemExit("%s rgb size %d != %d" % (stem, len(raw), expect))
        buf = ctypes.create_string_buffer(raw)
        inputs = (base.RKNNInput * 1)()
        inputs[0].index = 0
        inputs[0].buf = ctypes.cast(buf, ctypes.c_void_p)
        inputs[0].size = len(raw)
        inputs[0].pass_through = 0
        inputs[0].type = base.RKNN_TENSOR_UINT8
        inputs[0].fmt = base.RKNN_TENSOR_NHWC
        base.check(lib.rknn_inputs_set(ctx.value, 1, inputs), "inputs_set")
        base.check(lib.rknn_run(ctx.value, None), "run")
        outs = (base.RKNNOutput * 1)()
        outs[0].want_float = 1
        outs[0].is_prealloc = 0
        outs[0].index = 0
        base.check(lib.rknn_outputs_get(ctx.value, 1, outs, None), "outputs_get")
        pred = ctypes.string_at(outs[0].buf, outs[0].size)
        lib.rknn_outputs_release(ctx.value, 1, outs)
        open(os.path.join(args.out, stem + ".f32"), "wb").write(pred)
        if i == 1 or i == len(ids) or i % 10 == 0:
            dt = time.time() - t0
            print("[board] %d/%d %s  %.1fs" % (i, len(ids), stem, dt), flush=True)

    meta = os.path.join(args.out, "meta.txt")
    with open(meta, "w", encoding="utf-8") as f:
        f.write("rknn=%s\n" % os.path.abspath(args.rknn))
        f.write("n=%d\n" % len(ids))
        f.write("input_dims=%s\n" % in_dims)
        f.write("output_dims=%s\n" % out_dims)
        f.write("out_elems=%d\n" % out_attr.n_elems)
    lib.rknn_destroy(ctx.value)
    print("[done]", args.out, flush=True)


if __name__ == "__main__":
    main()
