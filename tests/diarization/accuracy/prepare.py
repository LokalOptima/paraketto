"""Prepare the published human references and pinned public evaluation audio."""
import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

NEMO_REV = "abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8"
NOTSOFAR_REV = "ba8fd0f034ce185fe4d24f47e53b4b8194795f07"
NOTSOFAR = f"https://huggingface.co/datasets/microsoft/NOTSOFAR/resolve/{NOTSOFAR_REV}/benchmark-datasets/eval_set/240825.1_eval_full_with_GT/MTG"
AMI = f"https://raw.githubusercontent.com/NVIDIA/NeMo-Speech.cpp/{NEMO_REV}/test_files/diar"
MEETINGS = ("MTG_32000", "MTG_32003", "MTG_32004", "MTG_32101", "MTG_32346")
AMI_ID = "ami_en2002d_2132"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def retrieve(url, target, expected, local_source=None):
    if target.exists() and digest(target) == expected:
        return
    temp = target.with_suffix(target.suffix + ".partial")
    if local_source:
        shutil.copyfile(local_source, temp)
    else:
        with urllib.request.urlopen(url, timeout=60) as incoming, temp.open("wb") as out:
            shutil.copyfileobj(incoming, out)
    if digest(temp) != expected:
        raise ValueError(f"public input differs from pinned SHA-256: {url}")
    temp.replace(target)


def prepare(output, nemo_source):
    output.mkdir(parents=True, exist_ok=True)
    records = []
    expected = json.loads(Path(__file__).with_name("input-hashes.json").read_text())
    for name in (AMI_ID, *MEETINGS):
        folder = output / name
        folder.mkdir(exist_ok=True)
        wav = folder / "audio.wav"
        ref = folder / "reference.rttm"
        if name == AMI_ID:
            for target, ext in ((wav, "wav"), (ref, "rttm")):
                source = nemo_source / "test_files" / "diar" / f"{name}.{ext}" if nemo_source else None
                retrieve(f"{AMI}/{name}.{ext}", target, expected[name][target.name], source)
            record = {"id": name, "source": AMI}
        else:
            retrieve(f"{NOTSOFAR}/{name}/sc_meetup_0/ch0.wav", wav, expected[name][wav.name])
            annotated = folder / "gt_transcription.json"
            retrieve(f"{NOTSOFAR}/{name}/gt_transcription.json", annotated, expected[name][annotated.name])
            segments = json.loads(annotated.read_text())
            lines = []
            words = []
            for segment in segments:
                speaker = segment["speaker_id"]
                start, end = segment["start_time"], segment["end_time"]
                if start < end:
                    lines.append(f"SPEAKER {name} 1 {start:.6f} {end-start:.6f} <NA> <NA> {speaker} <NA> <NA>\n")
                for word, begin, finish in segment["word_timing"]:
                    if begin < finish:
                        words.append({"word": word, "start": begin, "end": finish, "speaker": speaker})
            ref.write_text("".join(lines))
            (folder / "reference-words.json").write_text(json.dumps(words) + "\n")
            record = {"id": name, "source": f"{NOTSOFAR}/{name}", "transcription_sha256": digest(annotated)}
        record.update(wav_sha256=digest(wav), reference_sha256=digest(ref))
        records.append(record)
        print(f"{name} {record['wav_sha256']}", flush=True)
    (output / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--nemo-source", type=Path, help="Reuse the pinned AMI test fixture from an existing checkout")
    args = parser.parse_args()
    prepare(args.output, args.nemo_source)
