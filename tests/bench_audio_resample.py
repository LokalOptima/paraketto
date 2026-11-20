"""Compare CPU/GPU conversion, requiring identical output samples on every run."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time
import wave


def compare_ffmpeg(root, source):
    """Time complete processes, including startup, WAV reading and PCM writing."""
    with tempfile.TemporaryDirectory(prefix='paraketto-ffmpeg-bench-') as directory:
        native, reference = (Path(directory) / name for name in ('native.pcm', 'ffmpeg.pcm'))
        commands = {
            'native': [str(root / 'scratch/dump_audio'), str(source), str(native)],
            'ffmpeg': ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
                       '-i', str(source), '-ac', '1', '-ar', '16000',
                       '-c:a', 'pcm_s16le', '-f', 's16le', str(reference)],
        }
        times = {'native': [], 'ffmpeg': []}
        for run in range(3):
            for mode in (('native', 'ffmpeg') if run % 2 == 0 else ('ffmpeg', 'native')):
                start = time.perf_counter()
                subprocess.run(commands[mode], check=True, capture_output=True)
                times[mode].append(time.perf_counter() - start)
            digest = hashlib.sha256()
            with native.open('rb') as actual, reference.open('rb') as expected:
                while True:
                    block = actual.read(1 << 20)
                    if block != expected.read(1 << 20):
                        raise RuntimeError('Native output differs from the FFmpeg command')
                    if not block:
                        break
                    digest.update(block)
        medians = {mode: statistics.median(values) for mode, values in times.items()}
        print(json.dumps({'samples': native.stat().st_size // 2, 'sha256': digest.hexdigest(),
                          'process_seconds': times, 'median_seconds': medians,
                          'speedup': medians['ffmpeg'] / medians['native']}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wav', type=Path)
    parser.add_argument('--ffmpeg', action='store_true',
                        help='also compare every sample and total process time with the FFmpeg command')
    args = parser.parse_args()
    source = args.wav.resolve()
    with wave.open(str(source), 'rb') as wav:
        rate = wav.getframerate()
        if rate not in (24000, 44100, 48000) or (wav.getnchannels(), wav.getsampwidth()) != (2, 2):
            parser.error('benchmark input must be 24, 44.1 or 48 kHz stereo int16 WAV')
        offset = wav._data_chunk.offset + 8
        frames = wav.getnframes()
    root = Path(__file__).resolve().parent.parent
    subprocess.run(['make', 'scratch/bench_audio_resample', 'scratch/dump_audio'], cwd=root, check=True)
    subprocess.run(['nvidia-smi'], check=True)
    subprocess.run([str(root / 'scratch/bench_audio_resample'), str(source),
                    str(offset), str(frames), str(rate)], check=True)
    if args.ffmpeg:
        compare_ffmpeg(root, source)


if __name__ == '__main__':
    main()
