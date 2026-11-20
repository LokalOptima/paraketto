"""Compare the production WAV loader byte-for-byte with the FFmpeg command."""

import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent


def write_wav(path, values, channels, floats, rate):
    pcm = struct.pack('<' + ('f' if floats else 'h') * len(values), *values)
    width = 4 if floats else 2
    path.write_bytes(struct.pack('<4sI4s4sIHHIIHH4sI', b'RIFF', len(pcm) + 36,
        b'WAVE', b'fmt ', 16, 3 if floats else 1, channels, rate,
        rate * channels * width, channels * width, width * 8, b'data', len(pcm)) + pcm)


class FFmpegEquivalence(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='paraketto-resample-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def compare(self, values, channels, floats, rate):
        source = self.root / 'source.wav'
        actual = self.root / 'actual.pcm'
        expected = self.root / 'ffmpeg.pcm'
        write_wav(source, values, channels, floats, rate)
        subprocess.run([str(ROOT / 'scratch/dump_audio'), str(source), str(actual)],
                       check=True, capture_output=True)
        subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error',
                        '-y', '-i', str(source), '-ac', '1', '-ar', '16000',
                        '-c:a', 'pcm_s16le', '-f', 's16le', str(expected)],
                       check=True, capture_output=True)
        self.assertEqual(actual.read_bytes(), expected.read_bytes(),
                         'PCM samples, boundaries, length or rounding differ from FFmpeg')

    def test_random_pcm_and_fractional_tails(self):
        randomizer = random.Random(147)
        for rate in [24000, 44100, 48000]:
            for frames in [1, 2, 3, 17, 31, 45, 46, 47, 50, 92, 93, 94, 98, 99, 100, 101, 127, 128, 129,
                           440, 441, 442, 4095, 4096, 4097, 65535, 65536, 65537, 131071]:
                for channels in [1, 2]:
                    for floats in [False, True]:
                        with self.subTest(rate=rate, frames=frames, channels=channels, floats=floats):
                            values = ([randomizer.uniform(-1.25, 1.25) for _ in range(frames * channels)]
                                      if floats else
                                      [randomizer.randint(-32768, 32767) for _ in range(frames * channels)])
                            self.compare(values, channels, floats, rate)

    def test_tones_impulses_silence_and_clipping(self):
        for rate in [24000, 44100, 48000]:
            for hz in [1000, 7000, 8000, 9000, rate / 2 - 100]:
                # A nonzero phase prevents a false pass at output Nyquist.
                with self.subTest(rate=rate, hz=hz):
                    self.compare([0.5 * math.sin(2 * math.pi * hz * i / rate + 0.7)
                                  for i in range(rate * 12 + 1)], 1, True, rate)
            self.compare([0] * (rate * 10), 2, False, rate)
            self.compare(([32767, -32768] + [0] * 200 + [-32768, 32767]) * 1500, 2, False, rate)
            self.compare([-2.0, 1.5, -1.0, 0.0, 1.0, -1.5, 2.0, 0.5] * 60000, 2, True, rate)

    def test_multiple_gpu_blocks(self):
        for rate in [24000, 44100, 48000]:
            for floats in [False, True]:
                count = (rate * 70 + 17) * 2
                pattern = [(i * 7919) % 65536 - 32768 for i in range(1009)]
                if floats:
                    pattern = [x / 26214.0 for x in pattern]
                self.compare((pattern * ((count + 1008) // 1009))[:count], 2, floats, rate)


if __name__ == '__main__':
    unittest.main()
