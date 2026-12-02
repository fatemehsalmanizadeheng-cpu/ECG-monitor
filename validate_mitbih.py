#!/usr/bin/env python3
"""
Validate the QRS detector of ecg_live.py on the MIT-BIH Arrhythmia Database
(PhysioNet) with AAMI EC57-style scoring: a detection counts as correct if it is
within 150 ms of a reference beat annotation.

Needs internet once:   pip install wfdb
Usage:   py -3 validate_mitbih.py            # records 100,101,103,105,119,200,201,203,208,210,215,222,233
         py -3 validate_mitbih.py 100 119    # chosen records

Notes: MIT-BIH is 360 Hz, 2 channels (usually MLII = lead II). The signal is resampled
to 250 Hz (the ESP32 rate) and scaled to mimic the pin level so the engine sees what the
real hardware sends. 119 has many PVCs, 200/203/208 are noisy / ectopic, 222/233 are hard.
"""
import sys
import numpy as np
from scipy.signal import resample_poly

import wfdb
from ecg_live import FS, ADC_GAIN, EcgEngine

DEFAULT = ["100", "101", "103", "105", "119", "200", "201", "203", "208", "210", "215", "222", "233"]
TOL = 0.150
BEAT_SYMS = set("NLRBAaJSVrFejnE/fQ?")        # annotations that are beats


def run(rec):
    r = wfdb.rdrecord(rec, pn_dir="mitdb", channels=[0])
    ann = wfdb.rdann(rec, "atr", pn_dir="mitdb")
    sig = r.p_signal[:, 0]                       # mV
    sig = resample_poly(sig, FS, int(r.fs))
    ref = np.array([s / r.fs for s, sym in zip(ann.sample, ann.symbol) if sym in BEAT_SYMS])
    pin = 1500.0 + sig * ADC_GAIN                # what the AD8232+ESP32 would put on the pin
    eng = EcgEngine(FS)
    for i in range(0, len(pin), FS):
        eng.feed(pin[i:i + FS], np.zeros(len(pin[i:i + FS])))
    det = np.array([b["t"] for b in eng.beats])
    ref = ref[(ref > 5) & (ref < len(sig) / FS - 2)]
    det = det[(det > 5)]
    tp = sum(np.any(np.abs(det - t) < TOL) for t in ref)
    fp = sum(not np.any(np.abs(ref - d) < TOL) for d in det)
    fn = len(ref) - tp
    se = tp / max(len(ref), 1) * 100
    ppv = tp / max(tp + fp, 1) * 100
    print(f"{rec}: beats {len(ref):5d}  TP {tp:5d}  FP {fp:4d}  FN {fn:4d}  Se {se:6.2f}%  +P {ppv:6.2f}%")
    return tp, fp, fn


if __name__ == "__main__":
    recs = sys.argv[1:] or DEFAULT
    T = np.array([run(r) for r in recs]).sum(axis=0)
    print(f"TOTAL: Se {T[0] / (T[0] + T[2]) * 100:.2f}%  +P {T[0] / (T[0] + T[1]) * 100:.2f}%")
