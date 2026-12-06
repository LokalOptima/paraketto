#!/usr/bin/env -S uv run python
"""Measure a fresh local CLI through complete JSON output, including load and resampling."""
import argparse
import csv
import ctypes
import os
from pathlib import Path
import subprocess
import time

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cli','cache_dir','output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('wavs', nargs='+', type=Path)
    parser.add_argument('--passes',type=int,default=3)
    args = parser.parse_args()
    for filename in ('paraketto-ultra-fp16.bin', 'Nemotron-3-Diarization.q8_0.gguf'):
        if not (args.cache_dir / filename).is_file():
            parser.error(f'The timed run needs an existing {args.cache_dir / filename}')
    nvml = ctypes.CDLL('libnvidia-ml.so.1')
    if nvml.nvmlInit_v2(): raise RuntimeError('NVML init failed')
    gpu = ctypes.c_void_p()
    if nvml.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(gpu)):
        raise RuntimeError('NVML device unavailable')
    class Mem(ctypes.Structure):
        _fields_ = [('total',ctypes.c_ulonglong),('free',ctypes.c_ulonglong),('used',ctypes.c_ulonglong)]
    def used():
        mem=Mem()
        if nvml.nvmlDeviceGetMemoryInfo(gpu,ctypes.byref(mem)): raise RuntimeError('NVML read failed')
        return mem.used
    with args.output.open('w',newline='') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow(['round','input','mode','file_to_exit_s','peak_rss_kib','sampled_peak_gpu_delta_mib'])
        for r in range(args.passes):
            for wav in args.wavs:
                modes = ['asr','joint'] if r%2==0 else ['joint','asr']
                for mode in modes:
                    command=[str(args.cli.resolve()), '--model', 'ultra', '--cache-dir', str(args.cache_dir)]
                    if mode=='joint': command.extend(['--diarize','--jsonl'])
                    command.append(str(wav))
                    base=peak=used()
                    start=time.perf_counter()
                    with subprocess.Popen(command,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL) as proc:
                        while True:
                            pid,status,usage=os.wait4(proc.pid,os.WNOHANG)
                            if pid:
                                proc.returncode=os.waitstatus_to_exitcode(status)
                                break
                            peak=max(peak,used())
                            time.sleep(.005)
                        wall=time.perf_counter()-start
                        if proc.returncode: raise RuntimeError(f'{wav.name}: {mode} exited {proc.returncode}')
                    writer.writerow([r,wav.name,mode,round(wall,6),usage.ru_maxrss,round((peak-base)/1048576,2)])
                    out.flush()
    nvml.nvmlShutdown()
if __name__=='__main__': main()
