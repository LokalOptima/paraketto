"""Compare CPU/GPU conversion, requiring identical output samples on every run."""
import argparse
from pathlib import Path
import subprocess
import wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wav', type=Path)
    args = parser.parse_args()
    source = args.wav.resolve()
    with wave.open(str(source), 'rb') as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (44100, 2, 2):
            parser.error('benchmark input must be 44.1 kHz stereo int16 WAV')
        offset = wav._data_chunk.offset + 8
        frames = wav.getnframes()
    root = Path(__file__).resolve().parent.parent
    subprocess.run(['make', 'scratch/bench_audio_resample'], cwd=root, check=True)
    subprocess.run(['nvidia-smi'], check=True)
    subprocess.run([str(root / 'scratch/bench_audio_resample'), str(source),
                    str(offset), str(frames)], check=True)


if __name__ == '__main__':
    main()
