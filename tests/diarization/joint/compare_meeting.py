"""Compare a pair of meeting transcripts with the SDK's same-recording RTTM."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


RATE = 16000


def as_turns(record):
    return [(t['speaker'],t['start_sample'],t['end_sample']) for t in record['turns']]


def changed_activity(first, second):
    # The SDK and native session expose the same checkpoint’s numbered slots.
    # Compare those recording-local IDs directly, including periods of overlap.
    events = defaultdict(list)
    for side,turns in enumerate((first,second)):
        for speaker,start,end in turns:
            events[start].append((side,speaker,1))
            events[end].append((side,speaker,-1))
    active = [Counter(), Counter()]
    previous = total = 0
    for time in sorted(events):
        if set(active[0]) != set(active[1]):
            total += time-previous
        for side,speaker,delta in events[time]:
            active[side][speaker] += delta
            if active[side][speaker] == 0:
                del active[side][speaker]
        previous = time
    return total / RATE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('sdk_rttm','q8_json','fp16_json'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    sdk = []
    for line in args.sdk_rttm.read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == 'SPEAKER':
            a,b = float(fields[3]),float(fields[4]);speaker = int(fields[7].removeprefix('speaker_'))
            sdk.append((speaker,round(a*RATE),round((a+b)*RATE)))
    q8,fp16 = [json.loads(p.read_text()) for p in (args.q8_json,args.fp16_json)]
    turns = {'sdk':sdk,'q8':as_turns(q8),'fp16':as_turns(fp16)}
    def without_speakers(record):
        return [{k:v for k,v in w.items() if k != 'speakers'} for w in record['words']]
    if q8['text'] != fp16['text'] or without_speakers(q8) != without_speakers(fp16):
        raise ValueError('precision changed the ASR text or its timestamps')
    print(json.dumps({
        'words':len(q8['words']), 'identical_asr_words_and_sample_spans':True,
        'turns':{name:len(seq) for name,seq in turns.items()},
        'changed_word_speaker_sets_q8_fp16':sum(a['speakers']!=b['speakers'] for a,b in zip(q8['words'],fp16['words'])),
        'seconds_with_changed_active_speaker_set':{
            f'{a}_vs_{b}':changed_activity(turns[a],turns[b])
            for a,b in (('q8','sdk'),('fp16','sdk'),('q8','fp16'))},
        'speaker_seconds':{name:{speaker:round(sum((b-a)/RATE for s,a,b in seq if s==speaker),4)
                                  for speaker in sorted({s for s,_,_ in seq})} for name,seq in turns.items()},
    },indent=2))


if __name__ == '__main__':
    main()
