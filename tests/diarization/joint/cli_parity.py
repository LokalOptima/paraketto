#!/usr/bin/env -S uv run python
"""Check optional meeting output against the normal file CLI across models and lengths."""
import argparse
import json
from itertools import groupby
from pathlib import Path
import subprocess
import wave

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cli',type=Path)
    parser.add_argument('cache_dir',type=Path)
    parser.add_argument('wavs',nargs='+',type=Path)
    args = parser.parse_args()
    for model in ('v2', 'v3', 'ultra'):
        options = [args.cli.resolve(), '--model', model, '--cache-dir', args.cache_dir]
        def run(extra):
            p = subprocess.run([*options,*extra,*args.wavs],text=True,capture_output=True)
            if p.returncode: raise RuntimeError(f'{model}: {p.stderr[-1200:]}')
            return p.stdout.splitlines()
        plain = run([])
        labeled = [json.loads(row) for row in run(['--diarize', '--jsonl'])]
        readable = run(['--diarize'])
        if len(plain)!=len(args.wavs) or len(plain)!=len(labeled): raise RuntimeError('missing files')
        expected = []
        for path,text,record in zip(args.wavs,plain,labeled):
            if record['file'] != str(path):
                raise RuntimeError(f'{model}: incorrect JSONL input path')
            if len(args.wavs) > 1:
                if expected:
                    expected.append('')
                header = readable[len(expected)]
                if not (header.startswith('==> ') and header.endswith(' <==') and
                        json.loads('"' + header[4:-4] + '"') == str(path)):
                    raise RuntimeError(f'{model}: incorrect readable input path')
                expected.append(header)
            for ids, words in groupby(record['words'], key=lambda w: w['speakers']):
                label = ' or '.join(f'S{s}' for s in ids) or 'S?'
                expected.append(label + ': ' + ' '.join(w['word'] for w in words))
            if not record['words']:
                expected.append('[No transcribed words]' if len(args.wavs) > 1 else '')
            if record['text']!=text or record['sample_rate']!=16000:
                raise RuntimeError(f'{model}/{path.name}: ordinary and diarized text differ')
            with wave.open(str(path),'rb') as wav:
                end = round(wav.getnframes()*16000/wav.getframerate())
            speakers = {turn['speaker'] for turn in record['turns']}
            if any(not (0 <= t['start_sample'] < t['end_sample'] <= end and 1 <= t['speaker'] <= 8)
                   for t in record['turns']):
                raise RuntimeError('invalid speaker interval')
            for w in record['words']:
                if not (0 <= w['start_sample'] <= w['end_sample'] <= end):
                    raise RuntimeError('word outside original recording')
                if w['speakers']!=sorted(set(w['speakers'])) or set(w['speakers'])-speakers:
                    raise RuntimeError('unexpected word speaker')
                if any(not (0 <= a < b <= end) for a,b in w['source_spans']):
                    raise RuntimeError('source span outside original recording')
            print(f"{model} {path.name}: {len(record['words'])} words, {len(record['turns'])} turns",flush=True)
        if readable != expected:
            raise RuntimeError(f'{model}: speaker-labeled text differs from JSONL word attribution')
if __name__=='__main__': main()
