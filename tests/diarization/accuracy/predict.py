"""Generate predictions locally for the public recordings downloaded by prepare.py."""
import argparse
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--sdk-cli", type=Path)
    parser.add_argument("--native-cli", type=Path)
    args = parser.parse_args()
    if not (args.native_cli or args.sdk_cli):
        parser.error("supply a native or SDK executable")
    gguf = args.cache_dir / "Nemotron-3-Diarization.q8_0.gguf"
    if args.sdk_cli and not gguf.is_file():
        parser.error(f"SDK inference needs {gguf}")
    for record in json.loads((args.data / "manifest.json").read_text()):
        name = record["id"]
        folder = args.data / name
        wav = folder / "audio.wav"
        if args.sdk_cli:
            subprocess.run([args.sdk_cli.resolve(), "diarize", wav, "--model", gguf,
                            "--device", "cuda:0", "--preset", "v3-offline", "--format", "rttm",
                            "--recording-id", name, "--force", "-o", folder / "sdk.rttm"], check=True)
        if not args.native_cli:
            continue
        for variant, precision in (("native", "q8"), ("fp16", "fp16")):
            command = [args.native_cli.resolve(), "--model", "ultra", "--cache-dir", args.cache_dir,
                       "--diarize", "--jsonl", "--diarize-precision", precision, wav]
            out = subprocess.check_output(command, text=True)
            result = json.loads(out)
            if result["sample_rate"] != 16000:
                raise ValueError(f"{name}: incorrect output sample rate")
            lines = []
            for turn in result["turns"]:
                speaker = turn["speaker"]
                a, b = turn["start_sample"], turn["end_sample"]
                if a < 0 or a >= b:
                    raise ValueError(f"{name}: invalid native turn {turn}")
                lines.append(f"SPEAKER {name} 1 {a/16000:.8f} {(b-a)/16000:.8f} <NA> <NA> speaker_{speaker} <NA> <NA>\n")
            (folder / (variant + ".rttm")).write_text("".join(lines))
            word_file = "asr-words.json" if variant == "native" else "fp16-words.json"
            (folder / word_file).write_text(json.dumps(result["words"]) + "\n")


if __name__ == "__main__":
    main()
