#!/usr/bin/env python3
"""
ECG dashboard: filtered ECG with R / T markers and R-R labels, raw trace,
heart rate (now / min / avg / max), R-R stats, HRV, QRS / R-T / QTc,
signal quality, arrhythmia alerts, and the beating heart (heart_frames/).

Needs ecg_live.py in the same folder (filters, QRS detector, arrhythmia rules).
Artifact injection (keys 1-4) exists ONLY in --demo mode, never on real data.

Usage:
    py -3 ecg_dashboard.py                     # real ESP32 (auto port)
    py -3 ecg_dashboard.py --port COM5
    py -3 ecg_dashboard.py --demo --rhythm afib   # normal|brady|tachy|afib|pvc|pause
"""
import argparse
import csv
import os
import random
import sys
import time
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon

from ecg_live import (FS, WINDOW_SEC, ADC_GAIN, CFG, EcgEngine, DemoSource,
                      SerialSource, find_port)

BG, PANEL = "#000000", "#0d1117"
GRID, ECG, RAW = "#1f6f3f", "#39ff14", "#8b949e"
RED, TXT, DIM = "#ff2d55", "#e6edf3", "#8b949e"
OK, WARN, BAD, INFO, TCOL = "#3fb950", "#ffa500", "#ff5555", "#58a6ff", "#ffd166"
LEVEL = dict(ok=OK, warn=WARN, bad=BAD, info=INFO)

_t = np.linspace(0, 2 * np.pi, 120)
HEART_X = 16 * np.sin(_t) ** 3
HEART_Y = (13 * np.cos(_t) - 5 * np.cos(2 * _t) - 2 * np.cos(3 * _t)
           - np.cos(4 * _t)) + 2.5
HEART_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "heart_frames")
ONSET_FRAME = 17


def load_heart_frames():
    import matplotlib.image as mpimg
    if not os.path.isdir(HEART_DIR):
        return []
    files = sorted(f for f in os.listdir(HEART_DIR)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    return [mpimg.imread(os.path.join(HEART_DIR, f)) for f in files]


def heart_xy(scale):
    return np.column_stack((HEART_X * scale, HEART_Y * scale))


# ------------------------------------------------ demo-only artifact injector
ART_NAMES = {"1": "Baseline wander", "2": "Muscle EMG", "3": "Motion", "4": "Electrode pop"}


class ArtifactInjector:
    """DEMO ONLY. Adds synthetic artifacts (values in pin-mV; x/ADC_GAIN = input mV)."""

    def __init__(self, scale=1.0):
        self.scale, self.active = scale, set()
        self.prev, self.pop = 0.0, 0.0
        self.next_pop = self.next_motion = self.motion_start = None
        self.motion_len, self.motion_amp = 1.0, 0.0

    def toggle(self, key):
        if key in self.active:
            self.active.discard(key)
            if key == "3":
                self.next_motion = self.motion_start = None
            if key == "4":
                self.next_pop = None
        else:
            self.active.add(key)

    def clear(self):
        for k in list(self.active):
            self.toggle(k)

    def names(self):
        return ", ".join(ART_NAMES[k] for k in sorted(self.active))

    def sample(self, t):
        a, sc, g = 0.0, self.scale, ADC_GAIN
        if "1" in self.active:
            a += sc * g * (1.2 * np.sin(2 * np.pi * 0.25 * t) + 0.6 * np.sin(2 * np.pi * 0.07 * t + 1))
        if "2" in self.active:
            n = random.gauss(0, 1)
            a += sc * g * 0.12 * (n - self.prev) / 1.414
            self.prev = n
        if "3" in self.active:
            if self.next_motion is None:
                self.next_motion = t + random.uniform(1.0, 2.5)
            if self.motion_start is None and t >= self.next_motion:
                self.motion_start, self.motion_len = t, random.uniform(0.4, 0.9)
                self.motion_amp = random.choice([-1, 1]) * random.uniform(1.5, 4.0) * sc * g
            if self.motion_start is not None:
                u = (t - self.motion_start) / self.motion_len
                if u >= 1:
                    self.motion_start, self.next_motion = None, t + random.uniform(1.5, 3.5)
                else:
                    a += self.motion_amp * (np.sin(np.pi * u) ** 2
                                            + 0.25 * np.sin(2 * np.pi * 6 * u) * np.sin(np.pi * u))
        if "4" in self.active:
            if self.next_pop is None:
                self.next_pop = t + random.uniform(1.0, 3.0)
            if t >= self.next_pop:
                self.pop = random.choice([-1, 1]) * random.uniform(3, 5) * sc * g
                self.next_pop = t + random.uniform(2.5, 5.0)
        a += self.pop
        self.pop *= np.exp(-1.0 / (FS * 0.35))
        return a


# ---------------------------------------------------------------- dashboard
class Dashboard:
    def __init__(self, src, mode_label, fname, demo=False, art_scale=1.0):
        self.src, self.mode, self.fname, self.demo = src, mode_label, fname, demo
        self.eng = EcgEngine(FS)
        self.inj = ArtifactInjector(art_scale)
        self.bypass = False
        self.f = open(fname, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["time_s", "pin_mv", "input_mv", "leadoff", "filtered_mv", "artifacts"])
        self.count = 0
        self.last_data_wall = time.time()
        self.pulse_t, self.seen_beat_n = None, None
        self.ylim = 1.5
        self.frames = load_heart_frames()
        self._build()

    # ------------------------------------------------------------ layout
    def _build(self):
        self.fig = plt.figure(figsize=(14, 8), facecolor=BG)
        try:
            self.fig.canvas.manager.set_window_title("ECG Dashboard")
        except Exception:
            pass
        gs = GridSpec(3, 4, figure=self.fig, left=0.05, right=0.985, top=0.90, bottom=0.09,
                      wspace=0.22, hspace=0.35, height_ratios=[1.5, 1.2, 0.8],
                      width_ratios=[1, 1, 1, 1.45])

        self.ax = self.fig.add_subplot(gs[0:2, 0:3], facecolor=PANEL)
        self.ax.set_title("ECG - filtered 0.5-40 Hz (mV)", color=TXT, loc="left", fontsize=11)
        (self.l_flt,) = self.ax.plot([], [], lw=1.5, color=ECG)
        (self.l_pk,) = self.ax.plot([], [], "o", color=RED, ms=6, label="R")
        (self.l_bad,) = self.ax.plot([], [], "x", color=DIM, ms=7)
        (self.l_t,) = self.ax.plot([], [], "^", color=TCOL, ms=6, label="T")
        self.ax.set_xlim(0, WINDOW_SEC)
        self.ax.set_xticks(np.arange(0, WINDOW_SEC + 0.1, 1))
        self.ax.set_xticks(np.arange(0, WINDOW_SEC + 0.1, 0.2), minor=True)
        self.ax.grid(True, which="major", color=GRID, alpha=0.6, lw=0.8)
        self.ax.grid(True, which="minor", color=GRID, alpha=0.25, lw=0.4)
        self.msg = self.ax.text(0.5, 0.5, "", transform=self.ax.transAxes, ha="center",
                                va="center", fontsize=18, weight="bold", color=WARN)
        self.t_art = self.ax.text(0.01, 0.03, "", transform=self.ax.transAxes, ha="left",
                                  va="bottom", fontsize=10, weight="bold", color=WARN)
        self.rr_txt = [self.ax.text(0, 0, "", ha="center", va="bottom", fontsize=8,
                                    color=TXT) for _ in range(16)]

        self.ax_raw = self.fig.add_subplot(gs[2, 0:3], facecolor=PANEL, sharex=self.ax)
        self.ax_raw.set_title("Raw input (mV, before any filter) - this is what the electrodes pick up",
                              color=DIM, loc="left", fontsize=9)
        (self.l_raw,) = self.ax_raw.plot([], [], lw=0.8, color=RAW)
        self.ax_raw.grid(True, color=GRID, alpha=0.3, lw=0.5)
        self.ax_raw.set_xlabel("Time (s)", color=DIM, fontsize=9)
        for a in (self.ax, self.ax_raw):
            a.tick_params(colors=DIM, labelsize=8)
            for sp in a.spines.values():
                sp.set_color("#30363d")

        self.ax_h = self.fig.add_subplot(gs[0, 3], facecolor=BG)
        if self.frames:
            self.im = self.ax_h.imshow(self.frames[(ONSET_FRAME - 1) % len(self.frames)])
        else:
            self.ax_h.set_xlim(-26, 26)
            self.ax_h.set_ylim(-26, 26)
            self.ax_h.set_aspect("equal", adjustable="datalim")
            self.heart = Polygon(heart_xy(1.0), closed=True, fc=DIM, ec="none")
            self.ax_h.add_patch(self.heart)
        self.ax_h.axis("off")

        self.ax_i = self.fig.add_subplot(gs[1:, 3], facecolor=BG)
        self.ax_i.axis("off")
        T = self.ax_i.transAxes
        mk = lambda y, **kw: self.ax_i.text(0.5, y, "", ha="center", va="center",
                                            transform=T, **kw)
        self.t_bpm = mk(0.90, fontsize=48, weight="bold", color=DIM)
        self.ax_i.text(0.5, 0.775, "BPM", ha="center", va="center", fontsize=12,
                       color=DIM, transform=T)
        self.t_hr = mk(0.715, fontsize=11, color=TXT, family="monospace")
        self.t_rr = mk(0.645, fontsize=10, color=TXT, family="monospace")
        self.t_hrv = mk(0.585, fontsize=10, color=TXT, family="monospace")
        self.t_mor = mk(0.525, fontsize=10, color=TXT, family="monospace")
        self.t_qual = mk(0.455, fontsize=12, weight="bold", color=DIM)
        self.t_alerts = [mk(0.385 - i * 0.062, fontsize=9, weight="bold", color=DIM)
                         for i in range(5)]
        self.t_events = [mk(0.07 - i * 0.05, fontsize=8, color=DIM) for i in range(2)]
        self.t_info = self.fig.text(0.985, 0.035, "", color=DIM, fontsize=8, ha="right")

        self.fig.text(0.05, 0.965, "ECG MONITOR", color=TXT, fontsize=15, weight="bold", va="center")
        self.fig.text(0.985, 0.965, self.mode, color=DIM, fontsize=10, ha="right", va="center")
        hint = "B  show raw instead of filtered"
        if self.demo:
            hint = ("DEMO artifacts:  1 Baseline wander   2 Muscle EMG   3 Motion   "
                    "4 Electrode pop   0 Clear   |   " + hint)
        self.fig.text(0.05, 0.03, hint, color=DIM, fontsize=9, va="center")
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def on_key(self, event):
        k = (event.key or "").lower()
        if k == "b":
            self.bypass = not self.bypass
        elif self.demo and k in ART_NAMES:
            self.inj.toggle(k)
        elif self.demo and k == "0":
            self.inj.clear()

    # ------------------------------------------------------------ update
    def update(self, _frame=None):
        now, eng = time.time(), self.eng
        new = self.src.read()
        if new:
            self.last_data_wall = now
            pin = np.array([s[0] for s in new], float)
            lo = [s[1] for s in new]
            if self.demo and self.inj.active:
                pin = pin + np.array([self.inj.sample((self.count + i) / FS)
                                      for i in range(len(pin))])
            eng.feed(pin, lo)
            filt = eng.seg(eng.disp, eng.n - len(pin), eng.n)
            codes = "+".join(sorted(self.inj.active)) if self.demo else ""
            for i in range(len(pin)):
                self.w.writerow([f"{(self.count + i) / FS:.3f}", f"{pin[i]:.1f}",
                                 f"{pin[i] / ADC_GAIN:.4f}", lo[i], f"{filt[i]:.4f}", codes])
            self.count += len(pin)
            if self.count % FS < len(pin):
                self.f.flush()

        nwin = min(eng.n, FS * WINDOW_SEC)
        if nwin < 10:
            self.msg.set_text("Waiting for data...")
            return
        a0 = eng.n - nwin
        y = eng.seg(eng.disp, a0, eng.n)
        r = eng.seg(eng.raw, a0, eng.n)
        x = np.arange(nwin) / FS
        yd = (r - np.median(r)) if self.bypass else y
        self.l_flt.set_data(x, yd)
        self.l_raw.set_data(x, r - np.median(r))
        self.ax_raw.set_ylim(min(r.min() - np.median(r), -0.5) * 1.1,
                             max(r.max() - np.median(r), 0.5) * 1.1)
        self.ax.set_title("ECG - raw (filter bypassed)" if self.bypass
                          else "ECG - filtered 0.5-40 Hz (mV)",
                          color=BAD if self.bypass else TXT, loc="left", fontsize=11)

        # display gain comes from CLEAN beats only -> noise bursts don't shrink the ECG
        amp = eng.display_amp()
        want = max(1.6 * amp, 0.5) if amp else max(np.abs(y).max() * 1.2, 0.5)
        self.ylim = 0.9 * self.ylim + 0.1 * want
        self.ax.set_ylim(-self.ylim, self.ylim)
        self.t_art.set_text(("DEMO artifacts: " + self.inj.names()) if (self.demo and self.inj.active) else "")

        no_data = (now - self.last_data_wall) > 2.0
        leads_off = eng.seg(eng.lo, eng.n - FS, eng.n).mean() > 0.5
        self.msg.set_text("No data - check USB cable" if no_data else
                          "Electrodes OFF - check connections" if leads_off else "")
        self.msg.set_color(BAD if no_data else WARN)

        # ---- markers
        beats = [b for b in eng.beats[-40:] if b["idx"] >= a0 + 1]
        good = [b for b in beats if b["ok"] is not False]
        bad = [b for b in beats if b["ok"] is False]
        self.l_pk.set_data([(b["idx"] - a0) / FS for b in good],
                           [yd[min(b["idx"] - a0, nwin - 1)] for b in good])
        self.l_bad.set_data([(b["idx"] - a0) / FS for b in bad],
                            [yd[min(b["idx"] - a0, nwin - 1)] for b in bad])
        ts = [b for b in beats if b["tpk"] and b["tpk"] >= a0 and not self.bypass]
        self.l_t.set_data([(b["tpk"] - a0) / FS for b in ts],
                          [yd[min(b["tpk"] - a0, nwin - 1)] for b in ts])
        for t in self.rr_txt:
            t.set_text("")
        k = 0
        prev = None
        for b in beats:
            if prev is not None and b["rr"] and k < len(self.rr_txt) and b["ok"]:
                t = self.rr_txt[k]
                t.set_position((((prev["idx"] + b["idx"]) / 2 - a0) / FS, self.ylim * 0.80))
                t.set_text(f"{b['rr'] * 1000:.0f} ms")
                t.set_color(BAD if (b["premature"] or b["pause"]) else TXT)
                k += 1
            prev = b

        # ---- heart animation (new beat -> trigger)
        if eng.last_beat_n is not None and eng.last_beat_n != self.seen_beat_n:
            self.seen_beat_n = eng.last_beat_n
            self.pulse_t = now - (eng.n - eng.last_beat_n) / FS
        beating = (self.pulse_t is not None and (now - self.pulse_t) < 3
                   and not leads_off and not no_data)
        hr = eng.hr8()
        if self.frames:
            n = len(self.frames)
            if beating:
                rr = 60.0 / hr if hr else 0.8
                k = (ONSET_FRAME + int(min((now - self.pulse_t) / rr, 0.999) * n)) % n
            else:
                k = (ONSET_FRAME - 1) % n
            self.im.set_data(self.frames[k])
            self.im.set_alpha(1.0 if beating else 0.45)
        else:
            self.heart.set_facecolor(RED if beating else DIM)
            self.heart.set_xy(heart_xy(1 + 0.22 * np.exp(-(now - self.pulse_t) / 0.12)
                                       if beating else 1.0))

        # ---- numbers
        an = eng.analysis()
        show_hr = hr is not None and not leads_off and not no_data and beating
        self.t_bpm.set_text(f"{hr:.0f}" if show_hr else "--")
        self.t_bpm.set_color(RED if show_hr else DIM)
        if eng.hr_cnt:
            self.t_hr.set_text(f"min {eng.hr_min:3.0f}  avg {eng.hr_sum / eng.hr_cnt:3.0f}  "
                               f"max {eng.hr_max:3.0f}")
        else:
            self.t_hr.set_text("min --  avg --  max --")
        f = lambda v, fmt="{:.0f}": fmt.format(v) if v is not None else "--"
        self.t_rr.set_text(f"R-R last {f(an['rr_last'] and an['rr_last'] * 1000)}  "
                           f"min {f(eng.rr_min and eng.rr_min * 1000)}  "
                           f"max {f(eng.rr_max and eng.rr_max * 1000)} ms")
        self.t_hrv.set_text(f"SDNN {f(an['sdnn'])}  RMSSD {f(an['rmssd'])}  "
                            f"pNN50 {f(an['pnn50'])}%")
        self.t_mor.set_text(f"QRS~{f(an['qrs'])}  R-T~{f(an['rt'])}  QTc~{f(an['qtc'])} ms")
        q, why = eng.quality()
        qc = {"Good": OK, "Fair": WARN, "Poor": BAD}.get(q, DIM)
        self.t_qual.set_text(f"Signal: {q}" + (f" ({why})" if why and q != "Good" else ""))
        self.t_qual.set_color(qc)
        flags = an["flags"][:5] if show_hr or q == "Poor" else []
        for i, t in enumerate(self.t_alerts):
            if i < len(flags):
                t.set_text(flags[i][1])
                t.set_color(LEVEL[flags[i][0]])
            else:
                t.set_text("")
        t_now = eng.n / FS
        ev = list(eng.events)[-2:][::-1]
        for i, t in enumerate(self.t_events):
            if i < len(ev):
                te, lv, tx = ev[i]
                t.set_text(f"[{int(te // 60):02d}:{int(te % 60):02d}] {tx}")
                t.set_color(LEVEL[lv])
            else:
                t.set_text("")
        t = int(self.count / FS)
        extra = ""
        if hasattr(self.src, "dropped"):
            extra = f"  dropped {self.src.dropped}"
        self.t_info.set_text(f"Time {t // 60:02d}:{t % 60:02d}   "
                             f"Recording: {os.path.basename(self.fname)}{extra}")

    def close(self):
        try:
            self.src.close()
        finally:
            self.f.close()
            bf = self.fname.replace(".csv", "_beats.csv")
            with open(bf, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["time_s", "rr_ms", "clean", "qrs_ms", "rt_ms", "qtc_ms",
                            "premature", "pause", "t_inverted"])
                rd = lambda v: "" if v is None else f"{v:.1f}"
                for b in self.eng.beats:
                    w.writerow([f"{b['t']:.3f}", rd(b["rr"] and b["rr"] * 1000), b["ok"],
                                rd(b["qrs_ms"]), rd(b["rt_ms"]), rd(b["qtc"]),
                                b["premature"], b["pause"], b["tinv"]])
            print("Saved:", self.fname, "and", bf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--demo", action="store_true", help="simulated ECG (testing only)")
    ap.add_argument("--demo-bpm", type=float, default=72)
    ap.add_argument("--rhythm", default="normal",
                    choices=["normal", "brady", "tachy", "afib", "pvc", "pause"])
    ap.add_argument("--art-scale", type=float, default=1.0)
    args = ap.parse_args()

    if args.demo:
        src, label = DemoSource(FS, bpm=args.demo_bpm, rhythm=args.rhythm), \
            f"DEMO ({args.rhythm}) - simulated signal"
    else:
        port = args.port or find_port()
        if not port:
            print("Could not find the ESP32. Run:  py -3 ecg_live.py --list")
            print("then:  py -3 ecg_dashboard.py --port COMx")
            sys.exit(1)
        src, label = SerialSource(port), f"LIVE  {port}"

    os.makedirs("recordings", exist_ok=True)
    fname = os.path.join("recordings", datetime.now().strftime("ecg_%Y%m%d_%H%M%S.csv"))
    dash = Dashboard(src, label, fname, demo=args.demo, art_scale=args.art_scale)
    anim = FuncAnimation(dash.fig, dash.update, interval=40, cache_frame_data=False)
    try:
        plt.show()
    finally:
        dash.close()


if __name__ == "__main__":
    main()
