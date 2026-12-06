"""Measure simultaneous ASR and diarizer kernel execution from a node-level Nsight Systems trace."""
import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path


def union(intervals):
    merged = []
    for begin, end in sorted(intervals):
        if begin >= end:
            raise ValueError("invalid GPU kernel timestamps")
        if merged and begin <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((begin, end))
    return merged


def duration(intervals):
    return sum(end - begin for begin, end in intervals)


def overlap(asr, diar):
    # Inclusion/exclusion applies to the two unions, even if a future branch
    # schedules concurrent kernels on multiple streams.
    return duration(union(asr)) + duration(union(diar)) - duration(union(asr + diar))


def projection_kind(name, symbol):
    if name.startswith("skq8_quant"):
        return "q8_activation_quantization"
    elif name.startswith("skq8_gemm"):
        return "q8_matrix_product_with_scales_bias"
    elif name == "skq8_reduce_splitk":
        return "q8_separate_split_reduction"
    elif name == "to_half":
        return "fp16_activation_cast"
    elif name == "from_half":
        return "fp16_output_cast_and_bias"
    elif "cutlass::Kernel<" in symbol:
        return "fp16_cutlass_matrix_product"
    elif name.startswith("skq8_"):
        raise ValueError(f"unclassified Q8 projection kernel {name}")
    else:
        return "other_diarization_kernels"


def projection_stages(db, diar_streams):
    # Sorting by start identifies each original Sortformer window, even while
    # ASR runs. The first and last window have different cache/context shapes.
    windows = []
    kernels = db.execute("""
        SELECT streamId, start, end, gridX, gridY, s.value, d.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName JOIN StringIds d ON d.id=k.demangledName
        ORDER BY start
    """)
    for stream, start, end, gx, gy, name, symbol in kernels:
        if stream not in diar_streams:
            continue
        if name == "extract" and "paraketto::diarization::" in symbol:
            windows.append({"mel_frames": gx, "head_tiles": set(), "events": []})
        if not windows:
            raise ValueError(f"{name} preceded the first diarization window")
        if name == "head_linear":
            windows[-1]["head_tiles"].add(gy)
        kind = projection_kind(name, symbol)
        windows[-1]["events"].append((kind, end - start))

    def summarize(selected):
        by_kind = defaultdict(list)
        for w in selected:
            for kind, elapsed in w["events"]:
                by_kind[kind].append(elapsed)
        return {
            "windows": len(selected),
            "sum_kernel_ms": round(sum(sum(v) for v in by_kind.values()) / 1e6, 3),
            "stages": {k: {"kernels": len(v), "sum_ms": round(sum(v) / 1e6, 3)}
                       for k, v in sorted(by_kind.items())}
        }

    result = {"all_windows": summarize(windows)}
    if len(windows) >= 3:
        full = windows[1:-1]
        shapes = {(w["mel_frames"], tuple(sorted(w["head_tiles"]))) for w in full}
        if len(shapes) != 1 or any(len(w["head_tiles"]) != 1 for w in full):
            raise ValueError("interior windows differ in mel count or speaker-head row geometry")
        mel, head = shapes.pop()
        result["steady_middle_windows"] = {"mel_frames_per_window": mel, "head_grid_y": head[0], **summarize(full)}
    return result


def measure(db, run, precision):
    if db.execute("SELECT COUNT(*) FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_GRAPH_TRACE'").fetchone()[0]:
        if db.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE").fetchone()[0]:
            raise ValueError("graph envelopes do not measure executed kernels: capture with --cuda-graph-trace=node")
    contexts = list(db.execute("SELECT DISTINCT globalPid,deviceId,contextId FROM CUPTI_ACTIVITY_KIND_KERNEL"))
    if len(contexts) != 1:
        raise ValueError("expected a single CUDA process, device and context")
    gpu, = db.execute("SELECT name FROM TARGET_INFO_GPU WHERE cuDevice=?", (contexts[0][1],)).fetchone()
    version, = db.execute("SELECT value FROM META_DATA_EXPORT WHERE name='EXPORT_PRODUCT_VERSION'").fetchone()

    streams = defaultdict(list)
    markers = defaultdict(set)
    graph_nodes = defaultdict(int)
    # Stream numbers vary by process. Use names unique to each branch, then
    # attribute generic CUTLASS and CUB kernels through their owning stream.
    asr_markers = ("paraketto::lstm_cell_kernel(", "paraketto::depthwise_conv1d_k9_silu_kernel(",
                   "paraketto::fft512_mel_log_kernel(", "paraketto::mel_normalize_kernel(")
    rows = db.execute("""
        SELECT streamId, start, end, graphNodeId, s.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
    """)
    for stream, begin, end, node, symbol in rows:
        streams[stream].append((begin, end))
        if node:
            graph_nodes[stream] += 1
        if "paraketto::diarization::" in symbol:
            markers[stream].add("diar")
        if any(name in symbol for name in asr_markers):
            markers[stream].add("asr")

    times = defaultdict(list)
    nodes = defaultdict(int)
    for stream, intervals in streams.items():
        if len(markers[stream]) != 1:
            raise ValueError(f"CUDA stream {stream} has uncertain branch ownership: {markers[stream]}")
        branch = next(iter(markers[stream]))
        times[branch].extend(intervals)
        nodes[branch] += graph_nodes[stream]
    if run["parity"] != "1":
        raise ValueError("the profiled instance differs from its single-branch references")
    isolated = run["mode"] == "isolated_diar"
    if not nodes["diar"] or (not isolated and not nodes["asr"]):
        raise ValueError("expected actual graph-node timestamps on each profiled branch")
    stages = projection_stages(db, {s for s, m in markers.items() if m == {"diar"}})
    if isolated:
        if times["asr"]:
            raise ValueError("isolated diarization capture contained ASR kernels")
        return {"gpu": gpu, "nsight_systems": version, "diarization_precision": precision,
                "mode": "isolated", "output_parity": True,
                "diarization_graph_node_kernels": nodes["diar"], "diarization_work": stages}

    asr, diar = times["asr"], times["diar"]
    asr_time, diar_time = duration(union(asr)), duration(union(diar))
    both = overlap(asr, diar)
    busy = union(asr + diar)
    span = busy[-1][1] - busy[0][0]
    ms = lambda ns: round(ns / 1e6, 3)
    return {
        "gpu": gpu, "nsight_systems": version, "diarization_precision": precision,
        "asr_batch_width": int(run["width"]), "diarization_queue_depth": int(run["depth"]),
        "asr_lookahead": bool(int(run["ahead"])), "asr_high_priority": bool(int(run["asr_high"])),
        "diarization_high_priority": bool(int(run["diar_high"])), "output_parity": True,
        "asr_kernels": len(asr), "diarization_kernels": len(diar),
        "asr_graph_node_kernels": nodes["asr"], "diarization_graph_node_kernels": nodes["diar"],
        "asr_kernel_union_ms": ms(asr_time), "diarization_kernel_union_ms": ms(diar_time),
        "simultaneous_kernel_ms": ms(both), "asr_only_kernel_ms": ms(asr_time - both),
        "diarization_only_kernel_ms": ms(diar_time - both), "no_kernel_ms_within_span": ms(span - duration(busy)),
        "gpu_first_to_last_kernel_ms": ms(span),
        "pct_diarization_active_with_asr": round(100 * both / diar_time, 2),
        "pct_asr_active_with_diarization": round(100 * both / asr_time, 2),
        "instrumented_result_ready_ms": round(float(run["ready_s"]) * 1000, 3),
        "diarization_work": stages
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("benchmark_csv", type=Path)
    parser.add_argument("precision", choices=("q8", "fp16"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with args.benchmark_csv.open() as handle:
        runs = list(csv.DictReader(handle))
    if len(runs) != 1:
        parser.error("profile suite must contain exactly one capture")
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        result = measure(db, runs[0], args.precision)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(rendered)
    else:
        print(rendered, end="")
