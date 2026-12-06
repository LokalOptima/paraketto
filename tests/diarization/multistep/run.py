#!/usr/bin/env -S uv run python
"""Build a benchmark-only decoder overlay and run the pinned Nemotron comparison."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("direct", "conditional", "fused"))
    for name in ("sdk", "wav", "asr_weights", "diar_weights", "output_csv"):
        parser.add_argument(name, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true", help="one trial per mode")
    group.add_argument("--confirm", action="store_true", help="reverse trial order")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    sdk = args.sdk.resolve()
    if not (sdk / "include/nemo_speech/diar.h").is_file():
        parser.error("Expected the extracted NeMo-Speech.cpp v0.3.1 CUDA SDK")

    # Stage only the few instrumented files. The engine sources and normal
    # binaries stay usable while the experimental harness is being built.
    scratch = root / "scratch" / "diarization"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="steps-") as directory:
        build = Path(directory)
        for src in ("src/kernels.cu", "src/conformer.cpp", "src/conformer.h",
                    "src/paraketto.h", "tests/diarization/bench.cpp"):
            dest = build / src
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / src, dest)
        with (here / "instrument.patch").open("rb") as patch:
            subprocess.run(["patch", "--batch", "--fuzz=0", "-p1"], cwd=build, stdin=patch, check=True)
        subprocess.run(["make", "-f", "Makefile", "-f", str(here / "bench.mk"),
                        f"NEMO_SDK={sdk}", f"STEP_BUILD={build}", str(build / "bench")],
                       cwd=root, check=True)
        env = os.environ.copy()
        compiler = env.get("CXX", "g++")
        host_cpp = subprocess.check_output([compiler, "-print-file-name=libstdc++.so.6"], text=True).strip()
        paths = (("LD_PRELOAD", [host_cpp, str(scratch / "hooks.so")]),
                 ("LD_LIBRARY_PATH", [str(scratch), str(sdk / "lib")]))
        for key, prefix in paths:
            env[key] = ":".join(prefix + ([env[key]] if env.get(key) else []))
        suite = args.method + ("-quick" if args.quick else "-confirm" if args.confirm else "")
        subprocess.run([build / "bench", args.wav, args.asr_weights, args.diar_weights,
                        args.output_csv, suite], env=env, check=True)


if __name__ == "__main__":
    main()
