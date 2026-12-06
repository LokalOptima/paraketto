# GPU speaker-cache parity

Run `tests/diarization/state/run.sh NEMO_SOURCE LLAMA_SOURCE` from the repository root on an idle CUDA device. Use NeMo-Speech.cpp v0.3.1 and its pinned llama.cpp submodule. The fixture compiles the original CPU AoscState implementation into the test only and compares every element of the 264 × 512 GPU cache after 24 windows. It covers the first uncompressed window, first compression, subsequent cache reuse, an incomplete final window, all-silent inputs, exact score ties, variable posteriors, and resetting the session.

The v3-offline preset’s zero-length FIFO makes cache growth and shape transitions deterministic on the host. Selection, averaging the eight native subframes, score boosting, tie ordering and gathering the chosen embeddings all execute on the device. Only the test reads the resulting cache back to the CPU.
