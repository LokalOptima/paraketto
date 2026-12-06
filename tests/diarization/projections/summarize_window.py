#!/usr/bin/env -S uv run python
"""Summarize true native window performance and posterior drift on emitted rows."""
from argparse import ArgumentParser
from array import array
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median
from struct import unpack, pack

parser = ArgumentParser(description=__doc__)
parser.add_argument('prefix', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('fixtures', type=Path, nargs='+')
args = parser.parse_args()


def as_floats(data):
    values = array('f')
    values.frombytes(data)
    if not all(map(isfinite, values)):
        raise ValueError('nonfinite model output')
    return values


# The released model's duration clock is stored in float32.
frame_seconds, = unpack('f', pack('f', .01))
onset, = unpack('f', pack('f', .641))
offset, = unpack('f', pack('f', .561))


def turns(flat):
    frames = len(flat)//8
    out = []
    for slot in range(8):
        start = None
        merged = []
        for t in range(frames+1):
            if start is None:
                if t < frames and flat[8*t+slot] > onset:
                    start = t
            elif t == frames or flat[8*t+slot] < offset:
                a = max(0., start*frame_seconds-.229)
                b = min(frames*frame_seconds, t*frame_seconds+.079)
                if merged and a-merged[-1][1] < .296:
                    merged[-1][1] = max(b, merged[-1][1])
                else:
                    merged.append([a,b])
                start = None
        out.extend((slot, round(a*16000), round(b*16000)) for a,b in merged if b-a >= .511)
    return out


def compare(x, y):
    assert len(x) == len(y) and len(x)%8 == 0
    delta = [abs(a-b) for a,b in zip(x,y)]
    reference, candidate = turns(x), turns(y)
    counts_match = [t[0] for t in reference] == [t[0] for t in candidate]
    return {
        'mean_absolute': sum(delta)/len(delta),
        'max_absolute': max(delta),
        'emitted_slot_values': len(delta),
        'threshold_0.5_flips': sum((a>.5)!=(b>.5) for a,b in zip(x,y)),
        'onset_flips': sum((a>onset)!=(b>onset) for a,b in zip(x,y)),
        'offset_flips': sum((a<offset)!=(b<offset) for a,b in zip(x,y)),
        'reference_turns': len(reference), 'candidate_turns': len(candidate),
        'exact_turns_in_common': len(set(reference)&set(candidate)),
        'max_boundary_delta_ms_same_order': max((abs(a-b)/16 for r,c in zip(reference,candidate)
            for a,b in zip(r[1:],c[1:])), default=0) if counts_match else None,
    }


orders = ('forward','reverse')
trials = {}
for order in orders:
    with Path(f'{args.prefix}.{order}.csv').open() as f:
        trials[order] = list(csv.DictReader(f))
result = {}
for fixture in args.fixtures:
    raw = fixture.read_bytes()
    name = fixture.stem
    index = int(name.split('-')[-1])
    n,s,t,length = unpack('4i',raw[:16])
    assert t == (n+7)//8 and length == (s+t)*8
    oracle = as_floats(raw[16+(n*128+s*512+t*512)*4:])
    assert len(oracle)==length*8
    left = 8 if index else 0
    emitted = min(264*8,n-left)
    crop = slice((s*8+left)*8,(s*8+left+emitted)*8)
    values = {'sdk': oracle[crop]}
    for backend in ('q8','fp16'):
        outputs = [Path(f'{args.prefix}.{o}.{name}.{backend}.f32').read_bytes() for o in orders]
        if outputs[0] != outputs[1]:
            raise ValueError(f'nondeterministic independent runs: {backend} {name}')
        all_values = as_floats(outputs[0]); assert len(all_values)==len(oracle)
        values[backend] = all_values[crop]
    summary = {'mel':n,'state':s,'emitted':emitted,'timings':{},'errors':{}}
    for a,b in [('sdk','q8'),('sdk','fp16'),('q8','fp16')]:
        summary['errors'][f'{a}_to_{b}'] = compare(values[a],values[b])
    for backend,mode in [('none','encoder'),('q8','solo'),('q8','shared'),('fp16','solo'),('fp16','shared')]:
        summary['timings'][f'{backend}_{mode}'] = {}
        for order,table in trials.items():
            rows=[r for r in table if r['window']==name and r['mode']==mode and r['projection']==backend]
            assert len(rows)==4
            summary['timings'][f'{backend}_{mode}'][order] = {
                k:median(float(r[k]) for r in rows) for k in ['wall_ms','encoder_ms','per_window_ms','overlap_ms']
            }
    result[name] = summary
args.output.write_text(json.dumps(result, indent=2)+'\n')
