"""Score overlapping speaker activity and single-speaker word attribution on public references."""
import argparse
import json
import re
import subprocess
import tempfile
import wave
from collections import Counter, defaultdict
from pathlib import Path

from scipy.optimize import linear_sum_assignment

RATE = 16000
COLLARS = {"strict": 0, "collar_250ms_each_side": RATE // 4}


def merge(ranges):
    merged = []
    for start, end in sorted(ranges):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def read_turns(path, duration):
    by_speaker = defaultdict(list)
    for line in path.read_text().splitlines():
        if line.startswith("SPEAKER "):
            fields = line.split()
            start = float(fields[3])
            last = start + float(fields[4])
            by_speaker[fields[7]].append((max(0, round(start * RATE)), min(duration, round(last * RATE))))
    return {speaker: intervals for speaker, ranges in by_speaker.items() if (intervals := merge(ranges))}


def score_activity(ref, hyp, duration, collar):
    # All times in samples. Evaluate each interval where the two active speaker sets are constant.
    events = defaultdict(list)
    events[0] = []
    events[duration] = []
    for lane, turns in enumerate((ref, hyp)):
        for speaker, ranges in turns.items():
            for begin, end in ranges:
                events[begin].append((lane, speaker, +1))
                events[end].append((lane, speaker, -1))
    excluded = merge((max(0, boundary - collar), min(duration, boundary + collar))
                     for ranges in ref.values() for span in ranges for boundary in span)
    for begin, end in excluded:
        events[begin].append((2, "collar", +1))
        events[end].append((2, "collar", -1))

    active = [set(), set(), set()]
    counts = Counter()
    together = Counter()
    previous = 0
    for boundary, changes in sorted(events.items()):
        length = boundary - previous
        if length and not active[2]:
            r, h = active[0], active[1]
            counts["reference"] += length * len(r)
            counts["overlap"] += length * (len(r) >= 2)
            counts["scored"] += length
            counts["miss"] += length * max(0, len(r) - len(h))
            counts["false_alarm"] += length * max(0, len(h) - len(r))
            counts["confusion"] += length * min(len(r), len(h))
            for ri in r:
                for hi in h:
                    together[ri, hi] += length
        for lane, speaker, change in changes:
            if change == 1:
                active[lane].add(speaker)
            else:
                active[lane].remove(speaker)
        previous = boundary
    ref_ids, hyp_ids = sorted(ref), sorted(hyp)
    mapping = {}
    if ref_ids and hyp_ids:
        agreement = [[together[r, h] for h in hyp_ids] for r in ref_ids]
        rows, cols = linear_sum_assignment(agreement, maximize=True)
        for i, j in zip(rows, cols):
            if agreement[i][j]:
                counts["confusion"] -= agreement[i][j]
                mapping[hyp_ids[j]] = ref_ids[i]
    return counts, mapping


def normalize(word):
    if re.fullmatch(r"<[^>]*>", word.strip()):
        return ""
    return re.sub(r"[^a-z0-9]", "", word.casefold())


def read_words(folder):
    word_path = folder / "reference-words.json"
    if not word_path.exists():
        return [], []
    ref = []
    for item in json.loads(word_path.read_text()):
        text = normalize(item["word"])
        if text:
            span = (round(item["start"] * RATE), round(item["end"] * RATE))
            ref.append((text, [span], item["speaker"]))
    asr_path = folder / "asr-words.json"
    if not asr_path.exists():
        return ref, []
    asr = []
    for item in json.loads(asr_path.read_text()):
        text = normalize(item["word"])
        if not text:
            continue
        spans = [tuple(span) for span in item["source_spans"]]
        if not spans:
            start = item["start_sample"]
            spans = [(start, start + 1)]
        asr.append((text, spans))

    # Require reciprocal, unique same-word matches. Repeated and unmatched words
    # cannot get a trustworthy speaker reference from this inexpensive matching rule.
    groups = defaultdict(list)
    for j, (name, spans) in enumerate(asr):
        midpoint = (spans[0][0] + spans[-1][1]) / 2
        groups[name].append((midpoint, j))
    candidates = defaultdict(list)
    uses = Counter()
    for i, (name, spans, _) in enumerate(ref):
        midpoint = sum(spans[0]) / 2
        for center, j in groups[name]:
            if abs(center - midpoint) <= 0.75 * RATE:
                candidates[i].append(j)
                uses[j] += 1
    matches = []
    for i, options in candidates.items():
        if len(options) == 1 and uses[options[0]] == 1:
            name, spans = asr[options[0]]
            matches.append((name, spans, ref[i][2]))
    return ref, matches


def word_winners(hyp, spans):
    support = {s: sum(max(0, min(b, end) - max(a, start)) for a, b in spans for start, end in ranges)
               for s, ranges in hyp.items()}
    best = max(support.values(), default=0)
    return {s for s, value in support.items() if value == best and value > 0}


def native_word_track(folder, hyp, filename):
    records = json.loads((folder / filename).read_text())
    for item in records:
        start = item["start_sample"]
        spans = item["source_spans"] or [(start, start + 1)]
        winners = word_winners(hyp, spans)
        actual = {f"speaker_{i}" for i in item["speakers"]}
        if winners != actual:
            raise ValueError(f"{folder.name}: native word speaker output disagreed with its own turn timeline at {start}")
    return [(w["word"], w["start_sample"], w["end_sample"], w["source_spans"]) for w in records]


def score_words(hyp, mapping, words):
    counts = Counter()
    for _, spans, speaker in words:
        winners = word_winners(hyp, spans)
        if not winners:
            counts["uncovered"] += 1
        elif len(winners) > 1:
            counts["tied"] += 1
            if any(mapping.get(turn_id) == speaker for turn_id in winners):
                counts["tied_contains_true"] += 1
        elif mapping.get(next(iter(winners))) == speaker:
            counts["correct"] += 1
        else:
            counts["wrong_speaker"] += 1
        counts["total"] += 1
    return counts


def summarize(activity, words):
    out = {}
    for key, counts in activity.items():
        out[key] = {k + "_s": round(counts[k] / RATE, 5)
                    for k in ("scored", "reference", "overlap", "miss", "false_alarm", "confusion")}
        errors = sum(counts[k] for k in ("miss", "false_alarm", "confusion"))
        out[key]["der_pct"] = round(100 * errors / counts["reference"], 3) if counts["reference"] else None
    for key, counts in words.items():
        out[key] = {k: counts[k] for k in ("total", "correct", "wrong_speaker", "uncovered", "tied", "tied_contains_true")}
        total = counts["total"]
        single = counts["correct"] + counts["wrong_speaker"]
        out[key]["correct_pct"] = round(100 * counts["correct"] / total, 3) if total else None
        out[key]["correct_among_single_pct"] = round(100 * counts["correct"] / single, 3) if single else None
        any_correct = counts["correct"] + counts["tied_contains_true"]
        out[key]["contains_true_pct"] = round(100 * any_correct / total, 3) if total else None
    return out


def verify_nist(script, recordings, totals):
    """Run the NIST Perl reference scorer on identical merged turns and full-file UEMs."""
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        uem = base / "full.uem"
        uem.write_text("".join(f"{name} 1 0 {duration / RATE:.8f}\n"
                               for name, duration, _ in recordings))
        for model in ["reference", *totals]:
            with (base / (model + ".rttm")).open("w") as out:
                for name, _, tracks in recordings:
                    for speaker, spans in tracks[model].items():
                        for a, b in spans:
                            out.write(f"SPEAKER {name} 1 {a/RATE:.8f} {(b-a)/RATE:.8f} "
                                      f"<NA> <NA> {speaker} <NA> <NA>\n")
        for model, result in totals.items():
            for kind, collar in COLLARS.items():
                log = subprocess.check_output(
                    ["perl", script, "-c", str(collar / RATE), "-r", base / "reference.rttm",
                     "-s", base / (model + ".rttm"), "-u", uem], text=True)
                labels = {"reference": "SCORED SPEAKER", "miss": "MISSED SPEAKER",
                          "false_alarm": "FALARM SPEAKER", "confusion": "SPEAKER ERROR"}
                for field, label in labels.items():
                    value = re.search(rf"^{label} TIME\s*=\s*([0-9.]+)", log, re.MULTILINE)
                    expected = result[kind][field] / RATE
                    if not value or abs(float(value[1]) - expected) > 0.0001:
                        raise ValueError(f"{model} {kind}: NIST {label} disagrees with {expected}")
                print(f"{model} {kind}: NIST components matched")


def self_test():
    duration = 8 * RATE
    ref = {"a": [(0, 4 * RATE)], "b": [(2 * RATE, 6 * RATE)]}
    hyp = {"x": [(0, 3 * RATE), (6 * RATE, 7 * RATE)], "y": [(3 * RATE, 4 * RATE), (5 * RATE, 6 * RATE)]}
    strict, mapping = score_activity(ref, hyp, duration, 0)
    assert (strict["reference"], strict["miss"], strict["false_alarm"], strict["confusion"], strict["overlap"]) == tuple(RATE*x for x in (8, 3, 1, 0, 2))
    assert mapping == {"x": "a", "y": "b"}
    wrong = {"x": [(0, 4 * RATE), (5 * RATE, 6 * RATE)], "y": [(2 * RATE, 5 * RATE)]}
    counts, _ = score_activity(ref, wrong, duration, 0)
    assert counts["confusion"] == RATE and counts["miss"] == counts["false_alarm"] == 0
    exact, _ = score_activity(ref, {"a": ref["b"], "b": ref["a"]}, duration, RATE // 4)
    assert exact["scored"] == duration - RATE * 7 // 4 and exact["confusion"] == 0
    labels = score_words(wrong, {"x": "a", "y": "b"},
                         [("aa", [(0, RATE)], "a"), ("ab", [(2*RATE, 3*RATE)], "a"),
                          ("bb", [(5*RATE, 6*RATE)], "b"), ("z", [(7*RATE, duration)], "a")])
    assert all(labels[k] == 1 for k in ("correct", "tied", "tied_contains_true", "wrong_speaker", "uncovered"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--models", nargs="+", default=["sdk", "native"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--nist-check", type=Path, help="cross-check NOTSOFAR components with md-eval-22.pl")
    args = parser.parse_args()
    self_test()
    result = {"source_manifest": "manifest.json", "recordings": {}, "notsofar_micro": {}}
    totals = defaultdict(lambda: defaultdict(Counter))
    nist_recordings = []
    for record in json.loads((args.data / "manifest.json").read_text()):
        name = record["id"]
        folder = args.data / name
        with wave.open(str(folder / "audio.wav"), "rb") as wav:
            assert wav.getframerate() == RATE and wav.getnchannels() == 1
            duration = wav.getnframes()
        ref = read_turns(folder / "reference.rttm", duration)
        oracle, asr = read_words(folder)
        tracks = {"reference": ref}
        word_tracks = {}
        entry = {"duration_s": round(duration / RATE, 5), "reference_speakers": len(ref)}
        for model in args.models:
            hyp = read_turns(folder / (model + ".rttm"), duration)
            tracks[model] = hyp
            word_file = {"native": "asr-words.json", "fp16": "fp16-words.json"}.get(model)
            if word_file:
                word_tracks[model] = native_word_track(folder, hyp, word_file)
            activity, words = {}, {}
            for key, collar in COLLARS.items():
                activity[key], mapping = score_activity(ref, hyp, duration, collar)
                if collar == 0 and oracle:
                    words["reference_timed_words"] = score_words(hyp, mapping, oracle)
                    if (folder / "asr-words.json").exists():
                        words["matched_asr_words"] = score_words(hyp, mapping, asr)
            entry[model] = {"predicted_speakers": len(hyp), **summarize(activity, words)}
            if name.startswith("MTG_"):
                for key, counts in (activity | words).items():
                    totals[model][key].update(counts)
        if "native" in word_tracks and "fp16" in word_tracks and word_tracks["native"] != word_tracks["fp16"]:
            raise ValueError(f"{name}: changing diarizer precision changed ASR words or timings")
        result["recordings"][name] = entry
        if name.startswith("MTG_"):
            nist_recordings.append((name, duration, tracks))
    for model, summed in totals.items():
        result["notsofar_micro"][model] = summarize(
            {key: counts for key, counts in summed.items() if key in COLLARS},
            {key: counts for key, counts in summed.items() if key not in COLLARS})
    if args.nist_check:
        verify_nist(args.nist_check, nist_recordings, totals)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
