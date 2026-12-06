"""Join the host timer, CUDA events, and graph-node activities for one identical model replay."""
import argparse
import csv
import hashlib
from pathlib import Path
import sqlite3
from collections import Counter

from kernel_overlap import projection_kind


def read_run(path):
    with path.open() as source:
        row, = csv.DictReader(source)
    if row['parity'] != '1' or row['rows'] != '530':
        raise ValueError(f'{path}: wrong shape or failed parity')
    return row


def account(prefix):
    plain_path = Path(str(prefix)+'-plain.csv')
    trace_path = Path(str(prefix)+'-traced.csv')
    plain, trace = read_run(plain_path), read_run(trace_path)
    for key in ('precision','rows','graph_nodes','replays'):
        if plain[key] != trace[key]:
            raise ValueError(f'{prefix}: plain/traced {key} differ')
    a, b = [Path(str(p)+'.posterior').read_bytes() for p in (plain_path,trace_path)]
    if a != b:
        raise ValueError(f'{prefix}: profiler changed posterior bytes')
    copies, stages, counts = 0, Counter(), Counter()
    replays = int(trace['replays'])
    with sqlite3.connect(Path(str(prefix)+'.sqlite').resolve().as_uri()+'?mode=ro', uri=True) as db:
        kernels = db.execute('''SELECT k.graphNodeId, k.streamId, k.start, k.end, s.value, d.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
            JOIN StringIds d ON d.id=k.demangledName ORDER BY k.start''')
        streams, previous = set(), 0
        for node, stream, start, end, name, symbol in kernels:
            if not node or start < previous or end <= start:
                raise ValueError('expected serialized, graph-node CUDA kernels')
            streams.add(stream)
            previous = end
            counts[node] += 1
            stages[projection_kind(name,symbol)] += end-start
        for node,stream,start,end in db.execute('SELECT graphNodeId,streamId,start,end FROM CUPTI_ACTIVITY_KIND_MEMCPY'):
            counts[node] += 1
            streams.add(stream)
            copies += end-start
    if len(streams)!=1 or len(counts)!=int(trace['graph_nodes']) or set(counts.values())!={replays}:
        raise ValueError(f'{prefix}: incomplete or overlapping graph capture')
    unit = replays*1e6
    def ms(ns): return round(ns/unit, 6)
    return {
        'precision':trace['precision'], 'rows':trace['rows'], 'replays':replays, 'graph_nodes':len(counts),
        'untraced_host_ms':plain['host_ms_per_window'], 'untraced_event_ms':plain['event_ms_per_window'],
        'traced_host_ms':trace['host_ms_per_window'], 'traced_event_ms':trace['event_ms_per_window'],
        'kernel_sum_ms':ms(sum(stages.values())), 'graph_copy_ms':ms(copies),
        'q8_product_ms':ms(stages['q8_matrix_product_with_scales_bias']),
        'fp16_product_ms':ms(stages['fp16_cutlass_matrix_product']),
        'input_quant_or_cast_ms':ms(stages['q8_activation_quantization']+stages['fp16_activation_cast']),
        'output_cast_bias_ms':ms(stages['fp16_output_cast_and_bias']),
        'other_kernels_ms':ms(stages['other_diarization_kernels']),
        'posterior_sha256':hashlib.sha256(a).hexdigest(),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix',nargs='+',type=Path,help='prefix of -traced.csv, -plain.csv and .sqlite')
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    rows = [dict(trial=p.name,**account(p)) for p in args.prefix]
    with args.out.open('w') as f:
        w=csv.DictWriter(f, fieldnames=rows[0],lineterminator='\n'); w.writeheader(); w.writerows(rows)
