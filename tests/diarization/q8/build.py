#!/usr/bin/env -S uv run python
"""Build a single Q8 CUDA module against the patched v0.3.1 ggml source and SDK."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
KERNEL_SHA256 = "90cfb7c7efb40fe0981a1fa5a5828dd19ecae86ecb392039cffcecce37d6b4c0"
MODES = {
    "stock": (),
    "one_stage": ("ONE_STAGE",),
    "quant4": ("WIDE_QUANT",),
    "reduce4": ("WIDE_REDUCE",),
    "combined": ("WIDE_QUANT", "WIDE_REDUCE", "ONE_STAGE"),
    "local_reduce": ("LOCAL_REDUCE",),
    "local32": ("LOCAL_REDUCE", "NARROW_TILE"),
    "local_quant4": ("LOCAL_REDUCE", "WIDE_QUANT"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("ggml", type=Path, help="patched llama.cpp/ggml directory")
    parser.add_argument("sdk", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--nvcc", default="/usr/local/cuda-12.9/bin/nvcc")
    parser.add_argument("--arch", default="sm_120")
    args = parser.parse_args()
    ggml = args.ggml.resolve()
    cu = ggml / "src/ggml-cuda"
    source = cu / "skinny-q8.cu"
    if hashlib.sha256(source.read_bytes()).hexdigest() != KERNEL_SHA256:
        parser.error("Expected the pinned, patched NVIDIA v0.3.1 skinny-q8.cu")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    enabled = MODES[args.mode]
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        if enabled:
            source = Path(tmp) / source.name
            shutil.copyfile(cu / source.name, source)
            with (HERE / "kernels.patch").open("rb") as patch:
                subprocess.run(["patch", "--batch", "--fuzz=0", "-p1"], stdin=patch, cwd=tmp, check=True)
        switches = ("ONE_STAGE", "WIDE_QUANT", "WIDE_REDUCE", "LOCAL_REDUCE", "NARROW_TILE")
        subprocess.run([args.nvcc, "-std=c++17", "-O3", f"-arch={args.arch}", "-use_fast_math",
                        "-extended-lambda", "-DGGML_CUDA_USE_GRAPHS", "-Xcompiler=-fPIC", "-shared",
                        "--cudart", "shared", *(f"-DQ8_{s}={int(s in enabled)}" for s in switches),
                        f"-I{HERE}", f"-I{ggml / 'include'}", f"-I{ggml / 'src'}", f"-I{cu}",
                        str(source), f"-L{args.sdk.resolve() / 'lib'}", "-lggml-cuda", "-lggml-base",
                        "-o", str(Path(tmp) / "kernel.so")], check=True)
        (Path(tmp) / "kernel.so").replace(args.output)


if __name__ == "__main__":
    main()
