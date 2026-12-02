#!/usr/bin/env python3
"""
ecg_live.py - ECG processing engine (no GUI).

Pipeline (all on the PC, signal and noise are NOT amplified together):
  ESP32 pin mV -> input-referred mV (divide by AD8232 gain 100)
  -> causal band-pass 0.5-40 Hz  (removes baseline wander / DC, EMG above 40 Hz)
  -> Pan-Tompkins QRS detector on a separate 5-15 Hz band (adaptive thresholds,
     refractory period, T-wave discrimination, search-back)
  -> R refinement, QRS width, T peak, QT / QTc, quality checks per beat
  -> beats that are noisy / motion-corrupted are EXCLUDED from HR and arrhythmia stats
  -> digital gain for display is derived from the median R amplitude of CLEAN beats

No mains (50/60 Hz) notch: the 0.5-40 Hz band-pass already attenuates it.

Usage:
    py -3 ecg_live.py --list            # list serial ports
    py -3 ecg_live.py --selftest        # headless test on simulated rhythms
"""
import argparse
import random
import sys
import time
from collections import deque

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

# ----------------------------------------------------------------- settings
FS = 250                 # Hz - must match the Arduino sketch
BAUD = 115200            # must match the Arduino sketch
WINDOW_SEC = 8           # seconds shown on the dashboard
ADC_GAIN = 100.0         # AD8232 fixed instrumentation-amp gain
RAIL_LO, RAIL_HI = 60.0, 3200.0   # pin mV outside this range = amplifier/ADC saturated

CFG = dict(
    # rate (adult resting) - 60-100 bpm is the usual normal range
    brady_bpm=60, severe_brady_bpm=40, tachy_bpm=100, severe_tachy_bpm=150,
    # R-R based events
    pause_s=2.0,              # R-R longer than this = pause
    premature_ratio=0.80,     # R-R < 80 % of recent median = premature beat
    # irregular rhythm (AF screening, RR irregularity only - single lead, no P wave)
    af_cv=0.12, af_msd_ratio=0.10, af_min_beats=16,
    # morphology (approximate on a breadboard AD8232 - see notes)
    qrs_wide_ms=130, qtc_long_ms=460, qtc_short_ms=340,
    # beat quality gates (noise relative to R amplitude)
    min_r_mv=0.10, beat_hf_ratio=0.12, beat_wander_ratio=1.0,
)


# ------------------------------------------------------------------ filters
def _sos(kind, f, order, fs):
    return butter(order, f, btype=kind, fs=fs, output="sos")


class StreamFilter:
    """Causal, stateful filters. process() accepts chunks of any size."""

    def __init__(self, fs=FS):
        self.sos = dict(
            disp=_sos("band", [0.5, 40], 2, fs),    # what you see on screen
            qrs=_sos("band", [5, 15], 2, fs),       # for QRS detection only
            base=_sos("low", 0.5, 2, fs),           # baseline wander estimate
            hf=_sos("high", 40, 4, fs),             # EMG / HF noise estimate
        )
        self.zi = None

    def process(self, x):
        x = np.asarray(x, float)
        if self.zi is None:
            self.zi = {k: sosfilt_zi(s) * x[0] for k, s in self.sos.items()}
        out = []
        for k in ("disp", "qrs", "base", "hf"):
            y, self.zi[k] = sosfilt(self.sos[k], x, zi=self.zi[k])
            out.append(y)
        return out


# ------------------------------------------------------------ QRS detector
class QRSDetector:
    """Streaming Pan-Tompkins (1985). step() returns the absolute sample index
    of a detected MWI peak (a bit after the R wave) or None."""

    def __init__(self, fs=FS):
        self.fs = fs
        self.x = deque([0.0] * 5, maxlen=5)
        self.win = deque(maxlen=int(0.15 * fs))
        self.dq = deque(maxlen=int(0.15 * fs))
        self.m = deque([0.0, 0.0, 0.0], maxlen=3)
        self.learn, self.learn_n = [], 2 * fs
        self.spki = self.npki = self.thr1 = 0.0
        self.last = None
        self.last_slope = 0.0
        self.rr = deque(maxlen=8)
        self.cands = []

    def _is_beat(self, idx, pv, slope):
        fs = self.fs
        if self.last is not None and idx - self.last < 0.2 * fs:
            return False
        if (self.last is not None and idx - self.last < 0.36 * fs
                and slope < 0.5 * self.last_slope):
            return False                      # looks like a T wave
        return True

    def _accept(self, idx, pv, slope, searchback=False):
        w = 0.25 if searchback else 0.125
        self.spki = w * pv + (1 - w) * self.spki
        if self.last is not None:
            self.rr.append(idx - self.last)
        self.last, self.last_slope = idx, slope
        self.cands = []
        self._thr()
        return idx

    def _thr(self):
        self.thr1 = self.npki + 0.25 * (self.spki - self.npki)

    def step(self, q, n):
        fs = self.fs
        self.x.appendleft(q)                  # x[0] = newest
        x = self.x
        d = (2 * x[0] + x[1] - x[3] - 2 * x[4]) * fs / 8.0
        self.dq.append(abs(d))
        self.win.append(d * d)
        mwi = sum(self.win) / len(self.win)
        self.m.append(mwi)

        if len(self.learn) < self.learn_n:
            self.learn.append(mwi)
            if len(self.learn) == self.learn_n:
                self.spki = 0.25 * max(self.learn)
                self.npki = 0.5 * float(np.mean(self.learn))
                self._thr()
            return None

        m0, m1, m2 = self.m
        out = None
        if m1 > m0 and m1 >= m2 and m1 > 0:           # local maximum at n-1
            idx, pv, slope = n - 1, m1, max(self.dq)
            if pv > self.thr1 and self._is_beat(idx, pv, slope):
                out = self._accept(idx, pv, slope)
            else:
                self.npki = 0.125 * pv + 0.875 * self.npki
                self.cands.append((idx, pv, slope))
                self._thr()

        # search-back: no beat for 1.66 x average R-R -> take best candidate
        if out is None and self.rr and self.last is not None and self.cands:
            if (n - self.last) > 1.66 * np.mean(self.rr):
                ok = [c for c in self.cands
                      if c[1] > 0.5 * self.thr1 and c[0] - self.last > 0.2 * fs]
                if ok:
                    c = max(ok, key=lambda t: t[1])
                    out = self._accept(*c, searchback=True)
        return out


# ------------------------------------------------------------------ engine
def _run_low(v, i, step, limit, thr):
    """Walk from i until |v| stays below thr for 4 samples; return that point."""
    low, j = 0, i
    for _ in range(limit):
        j += step
        if j < 0 or j >= len(v):
            break
        if abs(v[j]) < thr:
            low += 1
            if low >= 4:
                return j - step * 3
        else:
            low = 0
    return j


class EcgEngine:
    RING = 60  # seconds of history kept

    def __init__(self, fs=FS):
        self.fs, self.n = fs, 0
        N = self.N = fs * self.RING
        z = lambda dt=float: np.zeros(N, dt)
        self.raw, self.disp, self.base, self.hf = z(), z(), z(), z()
        self.rail, self.lo = z(bool), z(bool)
        self.flt, self.det = StreamFilter(fs), QRSDetector(fs)
        self.p1, self.p2 = deque(), deque()
        self.beats = []
        self.events = deque(maxlen=60)          # (t, level, text)
        self.rr_norm = deque(maxlen=8)      # reference R-R for premature-beat detection
        self.rr_hr = deque(maxlen=8)        # last valid R-R (incl. ectopic) for heart rate
        self.prem_run = 0
        self.hr_min = self.hr_max = None
        self.hr_sum, self.hr_cnt = 0.0, 0
        self.rr_min = self.rr_max = None
        self.last_beat_n = None
        self.gain_amp = deque(maxlen=12)        # R amplitudes of CLEAN beats

    # ---- ring helpers
    def seg(self, arr, a, b):
        return arr.take(np.arange(a, b) % self.N)

    def feed(self, pin_mv, leadoff):
        fs = self.fs
        pin = np.asarray(pin_mv, float)
        k = len(pin)
        if k == 0:
            return
        d, q, b, h = self.flt.process(pin / ADC_GAIN)
        idx = (self.n + np.arange(k)) % self.N
        self.raw[idx] = pin / ADC_GAIN
        self.disp[idx], self.base[idx], self.hf[idx] = d, b, h
        self.rail[idx] = (pin < RAIL_LO) | (pin > RAIL_HI)
        self.lo[idx] = np.asarray(leadoff, bool)
        for i in range(k):
            self.n += 1
            hit = self.det.step(q[i], self.n - 1)
            if hit is not None:
                self.p1.append(hit)
            while self.p1 and self.n - 1 >= self.p1[0] + int(0.04 * fs):
                self._stage1(self.p1.popleft())
            while self.p2 and self.n - 1 >= self.p2[0]["idx"] + int(0.65 * fs):
                self._stage2(self.p2.popleft())

    # ---- stage 1: refine R position (fast, drives HR / heart animation)
    def _stage1(self, i0):
        fs = self.fs
        a = max(i0 - int(0.25 * fs), 0)
        b = min(i0 + int(0.04 * fs), self.n - 1)
        w = self.seg(self.disp, a, b + 1)
        r = a + int(np.argmax(np.abs(w - np.median(w))))
        if self.beats and r - self.beats[-1]["idx"] < int(0.2 * fs):
            return
        bt = dict(idx=r, t=r / fs, rr=None, ok=None, tpk=None, qrs_ms=None,
                  rt_ms=None, qtc=None, amp=None, premature=False, pause=False,
                  tinv=False)
        self.beats.append(bt)
        self.p2.append(bt)
        self.last_beat_n = self.n

    # ---- stage 2: quality, morphology, events (needs 0.65 s after R)
    def _stage2(self, bt):
        fs, r = self.fs, bt["idx"]
        c = int(0.35 * fs)
        if r - c < 0:
            bt["ok"] = False
            return
        d = self.seg(self.disp, r - c, r + int(0.65 * fs))
        base = np.median(d[c - int(0.10 * fs): c - int(0.05 * fs)])
        x = d - base
        sgn = 1.0 if x[c] >= 0 else -1.0
        amp = abs(x[c])
        hf = self.seg(self.hf, r - int(0.3 * fs), r + int(0.3 * fs))
        hf_rms = float(np.sqrt(np.mean(hf ** 2)))
        wander = float(np.ptp(self.seg(self.base, r - int(0.3 * fs), r + int(0.3 * fs))))  # drift within 0.6 s
        bad = (self.seg(self.rail, r - int(.3 * fs), r + int(.3 * fs)).any() or
               self.seg(self.lo, r - int(.3 * fs), r + int(.3 * fs)).any())
        bt["amp"] = amp
        bt["ok"] = bool(amp >= CFG["min_r_mv"] and not bad
                        and hf_rms < CFG["beat_hf_ratio"] * amp
                        and wander < CFG["beat_wander_ratio"] * amp)
        if not bt["ok"]:
            return
        self.gain_amp.append(amp)

        prev = None
        for b in reversed(self.beats):
            if b["idx"] < r:
                prev = b
                break
        rr_ref = 0.8
        if prev is not None and prev.get("ok"):
            rr = (r - prev["idx"]) / fs
            bt["rr"] = rr
            rr_ref = rr

        # --- QRS onset / offset from the slope
        v = np.gradient(x) * fs
        lo_i, hi_i = c - int(0.08 * fs), c + int(0.08 * fs)
        vmax = np.max(np.abs(v[lo_i:hi_i]))
        thr = 0.12 * vmax
        i_up = c - int(0.06 * fs) + int(np.argmax(np.abs(v[c - int(0.06 * fs): c + 1])))
        i_dn = c + int(np.argmax(np.abs(v[c: c + int(0.08 * fs)])))
        on = _run_low(v, i_up, -1, int(0.12 * fs), thr)
        off = _run_low(v, i_dn, +1, int(0.14 * fs), thr)
        w_ms = (off - on) / fs * 1000
        if 40 <= w_ms <= 220:
            bt["qrs_ms"] = w_ms

        # --- T wave: peak, R-T interval, QT (tangent method), T inversion
        xs = np.convolve(x, np.ones(5) / 5, mode="same")
        t0 = off + int(0.06 * fs)
        t1 = c + int(min(0.62, 0.38 * np.sqrt(rr_ref) + 0.12) * fs)
        if t1 - t0 > 8:
            sg = xs[t0:t1]
            k = int(np.argmax(np.abs(sg)))
            tp, tamp = t0 + k, xs[t0 + k]
            if 0 < k < len(sg) - 1 and abs(tamp) >= 0.05 * amp:
                bt["tpk"] = r - c + tp
                bt["rt_ms"] = (tp - c) / fs * 1000
                tsign = 1.0 if tamp > 0 else -1.0
                bt["tinv"] = bool(tsign != sgn and abs(tamp) >= 0.15 * amp)
                y = xs * tsign
                v2 = np.gradient(y) * fs
                j0, j1 = tp, min(tp + int(0.14 * fs), len(y) - 1)
                js = j0 + int(np.argmin(v2[j0:j1 + 1]))
                if v2[js] < -0.05 and bt["rr"] is not None:
                    t_end = js + y[js] / (-v2[js]) * fs
                    if tp < t_end < tp + 0.2 * fs:
                        qt = (t_end - on) / fs
                        if 0.2 < qt < 0.6:
                            bt["qtc"] = qt / rr_ref ** (1 / 3) * 1000   # Fridericia

        # --- rhythm events
        rr = bt["rr"]
        if rr is None:
            self.prem_run = 0
            return
        # no arrhythmia events right after corrupted beats or while the signal is Poor
        before = [b for b in self.beats if b["idx"] < r][-3:]
        if any(b["ok"] is False for b in before) or self.quality()[0] == "Poor":
            self.prem_run = 0
            return
        med = float(np.median(self.rr_norm)) if len(self.rr_norm) >= 4 else None
        wide = bt["qrs_ms"] is not None and bt["qrs_ms"] > CFG["qrs_wide_ms"]
        if rr <= CFG["pause_s"]:
            self.rr_hr.append(rr)
            if len(self.rr_hr) >= 8:
                h = self.hr8()
                self.hr_sum += h
                self.hr_cnt += 1
                self.hr_min = h if self.hr_min is None else min(self.hr_min, h)
                self.hr_max = h if self.hr_max is None else max(self.hr_max, h)
        if rr > CFG["pause_s"]:
            bt["pause"] = True
            self.prem_run = 0
            self._event(bt, "bad", f"Pause {rr:.1f} s")
        elif med and rr < CFG["premature_ratio"] * med:
            self.prem_run += 1
            if self.prem_run >= 3:               # sustained change of rate, not ectopy
                self.rr_norm.clear(); self.rr_norm.append(rr); self.prem_run = 0
            else:
                bt["premature"] = True
                if not self._irregular():        # in AF every beat is 'early' - no spam
                    kind = ("QRS width unknown" if bt["qrs_ms"] is None else
                            "wide QRS - PVC-like" if wide else "narrow QRS - PAC-like")
                    self._event(bt, "warn", f"Premature beat ({kind}), R-R {rr*1000:.0f} ms")
        else:
            self.prem_run = 0
            self.rr_norm.append(rr)
        if 0.25 < rr < 3.0:
            self.rr_min = rr if self.rr_min is None else min(self.rr_min, rr)
            self.rr_max = rr if self.rr_max is None else max(self.rr_max, rr)

    def _event(self, bt, level, text):
        self.events.append((bt["t"], level, text))

    # ---- public metrics
    def hr8(self):
        if len(self.rr_hr) >= 4:
            return 60.0 / float(np.mean(self.rr_hr))
        return None

    def _recent_rr(self):
        t_now = self.n / self.fs
        return np.array([b["rr"] for b in self.beats[-60:]
                         if b["ok"] and b["rr"] and t_now - b["t"] <= 30])

    def _irregular(self):
        """Robust R-R irregularity: median successive difference is insensitive to
        isolated PVCs / pauses but large when EVERY interval changes (AF)."""
        rr = self._recent_rr()
        if len(rr) < CFG["af_min_beats"]:
            return False
        cv = float(np.std(rr) / np.mean(rr))
        msd = float(np.median(np.abs(np.diff(rr))) / np.median(rr))
        return cv > CFG["af_cv"] and msd > CFG["af_msd_ratio"]

    def display_amp(self):
        return float(np.median(self.gain_amp)) if self.gain_amp else None

    def quality(self):
        """('Good'|'Fair'|'Poor'|'--', reason)"""
        fs = self.fs
        if self.n < 4 * fs:
            return "--", ""
        a, b = self.n - 4 * fs, self.n
        if self.seg(self.lo, a, b).mean() > 0.3:
            return "Poor", "electrodes off"
        if self.seg(self.rail, a, b).any():
            return "Poor", "amplifier saturated"
        amp = self.display_amp()
        if amp is None:
            return "Poor", "no clean beats"
        hf = float(np.sqrt(np.mean(self.seg(self.hf, a, b) ** 2))) / amp
        blk = int(0.6 * fs)                      # fastest drift in any 0.6 s block
        bs = self.seg(self.base, a, b)
        wd = max(float(np.ptp(bs[i:i + blk])) for i in range(0, len(bs) - blk + 1, blk)) / amp
        reason = "muscle / HF noise" if hf / 0.2 > wd / 0.6 else "motion / baseline"
        if hf < 0.10 and wd < 0.25:
            return "Good", ""
        if hf < 0.20 and wd < 0.6:
            return "Fair", reason
        return "Poor", reason

    def analysis(self):
        """Current rhythm / morphology summary from the last 30 s of clean beats."""
        t_now = self.n / self.fs
        recent = [b for b in self.beats[-60:] if t_now - b["t"] <= 30 and b["ok"]]
        rr = np.array([b["rr"] for b in recent if b["rr"]])
        out = dict(hr=self.hr8(), flags=[], rr_last=None, sdnn=None, rmssd=None,
                   pnn50=None, qrs=None, rt=None, qtc=None)
        for b in reversed(self.beats[-5:]):
            if b["rr"]:
                out["rr_last"] = b["rr"]
                break
        if len(rr) >= 8:
            out["sdnn"] = float(np.std(rr)) * 1000
            dr = np.diff(rr)
            out["rmssd"] = float(np.sqrt(np.mean(dr ** 2))) * 1000
            out["pnn50"] = float(np.mean(np.abs(dr) > 0.05) * 100)
        med = lambda key: (float(np.median([b[key] for b in recent[-10:] if b[key]]))
                           if any(b[key] for b in recent[-10:]) else None)
        out["qrs"], out["rt"], out["qtc"] = med("qrs_ms"), med("rt_ms"), med("qtc")

        q = self.quality()[0]
        if q == "Poor":
            out["flags"].append(("warn", "Poor signal - rhythm analysis paused"))
            return out
        hr = out["hr"]
        if hr:
            if hr < CFG["severe_brady_bpm"]:
                out["flags"].append(("bad", f"Severe bradycardia ({hr:.0f} bpm)"))
            elif hr < CFG["brady_bpm"]:
                out["flags"].append(("warn", f"Bradycardia ({hr:.0f} bpm)"))
            elif hr > CFG["severe_tachy_bpm"]:
                out["flags"].append(("bad", f"Severe tachycardia ({hr:.0f} bpm)"))
            elif hr > CFG["tachy_bpm"]:
                out["flags"].append(("warn", f"Tachycardia ({hr:.0f} bpm)"))
        if self._irregular():
            out["flags"].append(("bad", "Irregularly irregular R-R - possible AF "
                                        "(or frequent ectopy)"))
        if out["qrs"] and out["qrs"] > CFG["qrs_wide_ms"]:
            out["flags"].append(("warn", f"Wide QRS ~{out['qrs']:.0f} ms (approx.)"))
        if out["qtc"]:
            if out["qtc"] > CFG["qtc_long_ms"]:
                out["flags"].append(("warn", f"QTc long ~{out['qtc']:.0f} ms (approx.)"))
            elif out["qtc"] < CFG["qtc_short_ms"]:
                out["flags"].append(("warn", f"QTc short ~{out['qtc']:.0f} ms (approx.)"))
        tl = [b["tinv"] for b in recent[-10:]]
        if len(tl) >= 6 and np.mean(tl) > 0.7:
            out["flags"].append(("info", "T wave inverted relative to R (lead dependent)"))
        if not out["flags"] and hr:
            out["flags"].append(("ok", "Rate normal, no sustained irregularity"))
        return out


# ------------------------------------------------------------------ sources
# Gaussian ECG model: (amplitude mV, centre s, width s)
_NORMAL = [(0.12, -0.20, 0.025), (-0.12, -0.04, 0.010), (1.0, 0.0, 0.012),
           (-0.20, 0.04, 0.012), (0.30, 0.26, 0.045)]
_NO_P = _NORMAL[1:]
_PVC = [(1.4, 0.0, 0.035), (-0.30, 0.07, 0.030), (-0.45, 0.30, 0.070)]


class DemoSource:
    """Simulated ECG for testing only. rhythm: normal|brady|tachy|afib|pvc|pause"""

    def __init__(self, fs=FS, bpm=72, rhythm="normal", seed=None):
        self.fs, self.bpm, self.rhythm = fs, bpm, rhythm
        self.rng = random.Random(seed)
        self.t0 = time.time()
        self.k = 0
        self.beats = []              # (t_r, kind)
        self.truth = []
        self.last_r, self.cnt = 0.3, 0
        self.leadoff = False
        if rhythm == "brady":
            self.bpm = 45
        elif rhythm == "tachy":
            self.bpm = 130

    def _plan(self, upto):
        while self.last_r < upto:
            base = 60.0 / self.bpm
            kind, rr = "n", base * (1 + self.rng.gauss(0, 0.02))
            self.cnt += 1
            if self.rhythm == "afib":
                kind, rr = "a", self.rng.uniform(0.40, 1.15)
            elif self.rhythm == "pvc" and self.cnt % 7 == 0:
                kind, rr = "v", base * 0.6
            elif self.rhythm == "pvc" and self.cnt % 7 == 1:
                rr = base * 1.4
            elif self.rhythm == "pause" and self.cnt % 15 == 0:
                rr = 2.6
            self.last_r += rr
            self.beats.append((self.last_r, kind))
            self.truth.append(self.last_r)

    def sample(self, t):
        self._plan(t + 1.5)
        self.beats = [b for b in self.beats if b[0] > t - 1.0]
        v = 0.0
        for tr, kind in self.beats:
            dt = t - tr
            if abs(dt) > 0.7:
                continue
            tpl = _PVC if kind == "v" else (_NO_P if kind == "a" else _NORMAL)
            for a, c, w in tpl:
                v += a * np.exp(-0.5 * ((dt - c) / w) ** 2)
        v += self.rng.gauss(0, 0.01) + 0.04 * np.sin(2 * np.pi * 0.2 * t)
        return 1500.0 + v * ADC_GAIN

    def read(self):
        target = int((time.time() - self.t0) * self.fs)
        return self.generate(target - self.k)

    def generate(self, n):
        out = [(self.sample((self.k + i) / self.fs), int(self.leadoff)) for i in range(max(n, 0))]
        self.k += max(n, 0)
        return out

    def close(self):
        pass


def find_port():
    from serial.tools import list_ports
    keys = ("cp210", "ch340", "ch910", "usb serial", "silicon labs", "uart", "esp32")
    for p in list_ports.comports():
        if any(k in (p.description or "").lower() + (p.manufacturer or "").lower() for k in keys):
            return p.device
    return None


class SerialSource:
    """Reads 'n,mv,lo' lines from the ESP32. Missing samples (n gaps) are filled
    by repeating the last value so timing stays correct."""

    def __init__(self, port, baud=BAUD):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0)
        self.buf = b""
        self.last_n, self.last_v, self.dropped, self.bad = None, 1500.0, 0, 0

    def read(self):
        data = self.ser.read(self.ser.in_waiting or 1)
        if not data:
            return []
        self.buf += data
        *lines, self.buf = self.buf.split(b"\n")
        out = []
        for ln in lines:
            try:
                n, mv, lo = ln.strip().decode().split(",")
                n, mv, lo = int(n), float(mv), int(lo)
            except Exception:
                self.bad += 1
                continue
            if self.last_n is not None and n != self.last_n + 1:
                gap = n - self.last_n - 1
                if 0 < gap < 100:
                    out += [(self.last_v, lo)] * gap
                    self.dropped += gap
            out.append((mv, lo))
            self.last_n, self.last_v = n, mv
        return out

    def close(self):
        self.ser.close()


# ---------------------------------------------------------------- self test
def selftest(seconds=90):
    print(f"Self-test on simulated rhythms ({seconds}s each, no hardware)")
    for rhythm in ("normal", "brady", "tachy", "afib", "pvc", "pause"):
        src = DemoSource(FS, 72, rhythm, seed=3)
        eng = EcgEngine()
        for _ in range(seconds):
            s = src.generate(FS)
            eng.feed([a for a, _ in s], [b for _, b in s])
        det = np.array([b["t"] for b in eng.beats])
        truth = np.array([t for t in src.truth if 4 < t < seconds - 1])
        tp = sum(np.any(np.abs(det - t) < 0.15) for t in truth)
        fp = sum(not np.any(np.abs(truth - d) < 0.15) for d in det if 4 < d < seconds - 1)
        se = tp / len(truth) * 100
        ppv = tp / max(tp + fp, 1) * 100
        a = eng.analysis()
        print(f"{rhythm:7s} Se {se:5.1f}%  +P {ppv:5.1f}%  HR {a['hr'] or 0:5.0f}  "
              f"QRS {a['qrs'] or 0:4.0f} ms  QTc {a['qtc'] or 0:4.0f} ms  "
              f"events {len(eng.events):2d}  flags: {[f[1] for f in a['flags']]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.list:
        from serial.tools import list_ports
        for p in list_ports.comports():
            print(p.device, "-", p.description)
    elif a.selftest:
        selftest()
    else:
        ap.print_help()
        sys.exit(0)
