#!/usr/bin/env -S uv run python
"""Capture actual activations/single-op reference hashes outside any timed run."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import wave

parser = argparse.ArgumentParser(description=__doc__)
for name in ("sdk", "module", "adapter", "pcm", "model", "output"):
    parser.add_argument(name, type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
if any(args.output.iterdir()):
    parser.error("Choose an empty capture directory")
env = os.environ.copy()
env.update(GGML_CUDA_DISABLE_GRAPHS="1", PROJECTION_CAPTURE_DIR=str(args.output.resolve()),
           PROJECTION_Q8_MODULE=str(args.module.resolve()),
           LD_LIBRARY_PATH=str((args.sdk / "lib").resolve()) + ":" + env.get("LD_LIBRARY_PATH", ""))
cpp = subprocess.check_output([os.environ.get("CXX", "g++"), "-print-file-name=libstdc++.so.6"], text=True).strip()
env["LD_PRELOAD"] = ":".join([cpp, str(args.adapter.resolve()), str(args.module.resolve())])
with tempfile.TemporaryDirectory() as tmp:
    wav = Path(tmp)/"first-48s.wav"
    with wave.open(str(args.pcm)) as src, wave.open(str(wav), "wb") as dst:
        if (src.getframerate(),src.getnchannels(),src.getsampwidth()) != (16000,1,2) or src.getnframes()<48*16000:
            parser.error("Expected at least 48 seconds of 16 kHz mono PCM16")
        dst.setparams(src.getparams())
        dst.writeframes(src.readframes(48*16000))
    subprocess.run([args.sdk/"bin"/"nemo-speech", "diarize", wav, "--model", args.model,
                    "--device", "cuda:0", "--preset", "v3-offline", "--format", "rttm",
                    "-o", Path(tmp)/"turns.rttm"], env=env, check=True)
for rows in (265,530):
    count = len(list(args.output.glob(f"encoder.layers.*.weight.{rows}")))
    if count != 31*4:
        raise RuntimeError(f"Expected {31*4} projection inputs with {rows} rows, observed {count}")
    print(f"{count} SDK activation tensors observed at {rows} rows")
