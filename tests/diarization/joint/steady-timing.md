# Reconciling steady-window kernel and wall time

The standalone window benchmark previously rebuilt Sortformer using `/usr/local/cuda` (12.9.86 here). The production Makefile selected CUDA 13.1.115. Both compiled the same Q8_0 arithmetic for `sm_120`; the Q8 machine code differed. The window benchmark now links the same compiled CUDA objects as the production engine.

## Identical input and timing boundary

The input is one captured 530-row steady window (2,128 mel frames and 264 cache rows). Every run uses the same mel, cache and weights. Each executable warms the captured model graph 24 times, then replays it 12 times on one stream with ASR idle. CPU wall and CUDA-event timers bracket the same 12 completed launches. Nsight traces graph nodes, and the analyzer checks that every node executed exactly 12 times. Models, validation copies, graph capture, PCM frontend, speaker-cache selection and turn processing are outside the measured interval. The table gives milliseconds per window, using the median of three fresh processes per build and precision. Each process group has a matching unprofiled run. All posteriors matched byte-for-byte within each precision across toolchains, capture settings and launch-bound controls. [Per-process kernel sums, event clocks and host times](../results/native-steady-same-run.csv)

| Build on RTX 5070 Ti | Precision | Projection products¹ | All kernels | GPU event, traced | CPU wall, traced | CPU wall, untraced |
|---|---|---:|---:|---:|---:|---:|
| CUDA 12.9, original benchmark | Q8 | 2.48 | 4.59 | 4.68 | 4.68 | 4.57 |
| CUDA 12.9, original benchmark | FP16 | 1.73 | 4.34 | 4.45 | 4.46 | 4.23 |
| CUDA 13.1, production | Q8 | 3.98 | 6.10 | 6.20 | 6.20 | 6.06 |
| CUDA 13.1, production | FP16 | 1.72 | 4.38 | 4.49 | 4.49 | 4.25 |
| CUDA 13.1, experimental four-block hint | Q8 | 2.33 | 4.44 | 4.53 | 4.53 | 4.41 |

¹ The Q8 matrix kernel includes per-block scaling, bias and accumulation. The FP16 figure includes the two remaining small Q8 products. On 13.1, FP16 CUTLASS products alone took 1.70 ms. FP16 input conversions including the two small Q8 quantizers took 0.29 ms; output conversion and bias took 0.45 ms. Q8 input quantization took 0.19 ms. Other kernels occupied 1.92 ms with either precision. The difference between the kernel sum and CUDA event includes two device copies (about 0.003 ms) and time between nodes. CPU wall includes the completion wait. The older 27-window CUDA 13.1 session trace yielded median GPU spans of 6.10 ms Q8 and 4.45 ms FP16 from the first to last model kernel, or 6.25 and 4.60 ms respectively from PCM upload to mask download. The earlier unprofiled 4.60 ms Q8 fixture result used the 12.9 build. [Session trace](kernel-profiling.md)

## What changed in Q8

With `__launch_bounds__(256, 5)`, both compilers allocate 48 registers per thread. The 12.9 assembler reports a 16-byte stack with zero spill stores or loads. The 13.1 assembler reports a 96-byte stack with 220 bytes of spill stores and 108 bytes of spill loads. These are compiler-reported code generation quantities. Both binaries still execute native signed INT8 tensor-core `IMMA`. Static SASS has 2 local loads and 1 local store in 12.9, versus 29 and 56 in 13.1. With 30,208 bytes of dynamic shared memory per block and 102,400 bytes available per SM, shared memory already caps this launch at three resident blocks on the tested GPU.

Changing only the occupancy hint to four blocks in a scratch CUDA 13.1 build allowed 64 registers with zero reported spills. Warm Q8 meeting time fell from 2.988 to 2.674 s at the same scheduler settings, and the complete 87-minute JSON matched production Q8 exactly. Production FP16 took 2.645 s across eight trials. This check uses the released checkpoint and the same block scales and tile. It establishes sensitivity to the compiler's register allocation. The individual contributions of memory traffic, tensor-core utilization and instruction issue require hardware counters. The available FP16 conversion-and-bias kernel time is an upper bound on the savings from moving bias into the GEMM or keeping more intermediate values in FP16. Changes to rounding or precision require an accuracy check. [Four full-meeting trials](../results/native-q8-launch-bound-trial.csv)

## Reproduction

Build the same checked-out source separately under each toolkit. Set `fixture` to the captured `window-2.bin`, `model` to the Q8_0 GGUF and use a scratch directory for the raw posterior and trace. The following measures one Q8 pair. Repeat for FP16 and each toolkit with a fresh prefix.

```bash
out=scratch/diarization/steady-audit
mkdir -p "$out"
tests/diarization/projections/build_steady.sh /usr/local/cuda-13.1 "$out/13"
pre="$out/13-q8"
nvidia-smi
"$out/13/steady" "$model" "$fixture" q8 "$pre-plain.csv"
nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-event-trace=false \
    --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
    --output="$pre" "$out/13/steady" "$model" "$fixture" q8 "$pre-traced.csv"
uv run python tests/diarization/joint/audit_steady.py "$pre" --out "$pre-accounting.csv"
```

The `clean12` and `clean13` trial IDs identify unmodified 12.9 and 13.1 builds. `bounds3` and `bounds4` are 13.1 recompilations with only the second argument of `skq8_gemm_local`’s `__launch_bounds__` changed to three or four. `model-ptxas.log` in each build directory contains the register and spill diagnostics.
