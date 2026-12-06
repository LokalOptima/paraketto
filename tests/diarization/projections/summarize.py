#!/usr/bin/env -S uv run python
"""Aggregate paired CUDA durations and per-element SDK-referenced drift."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("prefix",type=Path)
p.add_argument("output",type=Path)
args=p.parse_args()
def records(suffix):
    with Path(f"{args.prefix}.{suffix}").open() as f:
        return list(csv.DictReader(f))

orders={order: records(order+".csv") for order in ["forward","reverse"]}
errors=records("forward.errors.csv")
assert errors==sorted(records("reverse.errors.csv"),key=lambda r:(int(r["rows"]),int(r["layer"]),
        ["attn.w_qkv","attn.out_proj","ffn.net.0","ffn.net.3"].index(r["projection"]),
        ["cutlass_acc16","cutlass_acc32"].index(r["method"])))
result={}
for rows in ["265","530"]:
    result[rows]={}
    for projection in ["attn.w_qkv","attn.out_proj","ffn.net.0","ffn.net.3","all"]:
        stats={}
        result[rows][projection]=stats
        for method in ["tuned_q8","cutlass_acc16","cutlass_acc32"]:
            stats[method]={}
            for run,table in orders.items():
                subset=[r for r in table if r["rows"]==rows and r["projection"]==projection]
                assert len(subset)==31
                control=median(float(r["encoder_ms"]) for r in subset if r["mode"]=="encoder")
                vals=[r for r in subset if r["method"]==method]
                settings={}
                for mode in ["solo","shared"]:
                    measured=[r for r in vals if r["mode"]==mode]
                    assert len(measured)==4
                    repeats=int(measured[0]["window_replays"])
                    stages=124 if projection=="all" else 31
                    settings[mode]={
                        "per_window_ms":median(float(r["projection_ms"])/repeats for r in measured),
                        "per_matrix_us":median(1000*float(r["projection_ms"])/(repeats*stages) for r in measured),
                        "encoder_ms":median(float(r["encoder_ms"]) for r in measured),
                        "joint_ms":median(float(r["wall_ms"]) for r in measured),
                        "fraction_projection_interval_overlapping_encoder":median(
                            float(r["overlap_ms"])/float(r["projection_ms"]) for r in measured),
                        "window_replays":repeats,
                    }
                settings["encoder_alone_ms"]=control
                stats[method][run]=settings
            if method!="tuned_q8":
                e=[r for r in errors if r["method"]==method and r["rows"]==rows and
                   (projection=="all" or r["projection"]==projection)]
                d=sum(float(r["delta_sum_squares"]) for r in e); ref=sum(float(r["reference_sum_squares"]) for r in e)
                stats[method]["errors_vs_tuned_q8"]={
                    "relative_rms":(d/ref)**.5,
                    "rmse":(d/sum(int(r["values"]) for r in e))**.5,
                    "max_absolute":max(float(r["max_absolute"]) for r in e),
                }
args.output.write_text(json.dumps(result,indent=2)+"\n")
for rows,shapes in result.items():
    for shape,methods in shapes.items():
        def val(rec,mode,key):
            return median(rec[order][mode][key] for order in orders)
        print(rows,shape, " | ".join(
            f"{method}: {val(v,'solo','per_window_ms'):.3f}/{val(v,'shared','per_window_ms'):.3f} ms, "
            f"ASR {val(v,'shared','encoder_ms'):.2f} ms, joint {val(v,'shared','joint_ms'):.2f} ms"
            for method,v in methods.items()))
