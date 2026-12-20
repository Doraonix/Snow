"""Procedurally synthesised soundtrack (no samples, nothing to license).

Layers
  * wind  - filtered noise with slow gusts, stereo, very quiet
  * pad   - slowly swelling open chord in D (D-A, then add F#, E, then high A/D)
            that brightens as the camera tilts up into the light
  * air   - a soft high shimmer entering for the final reveal
Everything goes through a long synthetic reverb.  Output: 48 kHz stereo WAV.
"""
import sys
import wave

import numpy as np
from scipy import signal

SR = 48000


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def env(t, a0, a1, r0=None, r1=None):
    e = smooth((t - a0) / max(a1 - a0, 1e-6))
    if r0 is not None:
        e *= 1 - smooth((t - r0) / max(r1 - r0, 1e-6))
    return e


def note(t, f, amp, rng, nharm=7, bright=1.5, detune_cents=4.0):
    out = np.zeros_like(t)
    for d in (-detune_cents, detune_cents):
        ff = f * 2 ** (d / 1200)
        vib = 1 + 0.0015 * np.sin(2 * np.pi * rng.uniform(0.1, 0.25) * t + rng.uniform(0, 6))
        ph = 2 * np.pi * np.cumsum(ff * vib) / SR
        for h in range(1, nharm + 1):
            out += np.sin(h * ph + rng.uniform(0, 6)) / h ** bright
    return amp * out / 2


def reverb_ir(seconds=4.5, seed=3):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = np.zeros((n, 2))
    for c in range(2):
        noise = rng.standard_normal(n)
        # darker tail: low-pass progressively
        b, a = signal.butter(1, 5000 / (SR / 2))
        noise = signal.lfilter(b, a, noise)
        ir[:, c] = noise * np.exp(-t * 6.9 / seconds)
    ir[: int(0.02 * SR)] *= np.linspace(0, 1, int(0.02 * SR))[:, None]
    return ir / np.sqrt((ir ** 2).sum(0))


def make(duration, path, reveal=15.5):
    rng = np.random.default_rng(7)
    n = int(duration * SR)
    t = np.arange(n) / SR
    # ---------------- wind ----------------
    wind = np.zeros((n, 2))
    for c in range(2):
        w = rng.standard_normal(n)
        b, a = signal.butter(2, [250 / (SR / 2), 1200 / (SR / 2)], 'band')
        w1 = signal.lfilter(b, a, w)
        b, a = signal.butter(2, [900 / (SR / 2), 3500 / (SR / 2)], 'band')
        w2 = signal.lfilter(b, a, rng.standard_normal(n))
        g1 = 0.6 + 0.4 * np.sin(2 * np.pi * 0.07 * t + c) * np.sin(2 * np.pi * 0.031 * t + 2 + c)
        g2 = 0.3 + 0.7 * smooth(0.5 + 0.5 * np.sin(2 * np.pi * 0.11 * t + 1.3 * c))
        wind[:, c] = 0.9 * w1 * g1 + 0.25 * w2 * g2 * g1
    wind /= np.abs(wind).max()
    wind *= (0.16 * env(t, 0, 2.5) * (1 - 0.45 * env(t, reveal - 4, reveal + 2)))[:, None]
    # ---------------- pad ----------------
    D2, A2, D3, Fs3, A3, E4, Fs4, A4, D5 = 73.42, 110.0, 146.83, 185.0, 220.0, 329.63, 369.99, 440.0, 587.33
    # one octave up: phone speakers barely reproduce < 150 Hz
    D2, A2, D3, Fs3, A3, E4, Fs4, A4, D5 = [2 * x for x in (D2, A2, D3, Fs3, A3, E4, Fs4, A4, D5)]
    pad = np.zeros(n)
    pad += note(t, D2, 0.30, rng, bright=1.8) * env(t, 0.5, 6.0)
    pad += note(t, A2, 0.22, rng, bright=1.8) * env(t, 1.5, 7.0)
    pad += note(t, D3, 0.16, rng) * env(t, 5.0, 10.0)
    pad += note(t, Fs3, 0.12, rng) * env(t, 8.0, 12.5)
    pad += note(t, A3, 0.12, rng) * env(t, 9.5, 13.5)
    pad += note(t, E4, 0.09, rng, bright=2.0) * env(t, 11.0, reveal)
    pad += note(t, Fs4, 0.07, rng, bright=2.2) * env(t, reveal - 2, reveal + 2.5)
    pad += note(t, A4, 0.06, rng, bright=2.4) * env(t, reveal - 1, reveal + 3)
    pad += note(t, D5, 0.05, rng, bright=2.6) * env(t, reveal, reveal + 3.5)
    swell = 0.55 + 0.45 * env(t, 4, reveal + 1)
    pad *= swell
    # gentle low-pass that opens up during the tilt (darker -> brighter)
    lo = signal.sosfilt(signal.butter(2, 1400 / (SR / 2), output='sos'), pad)
    hi = pad
    mixk = env(t, 3, reveal + 1)
    pad = lo * (1 - mixk) + hi * mixk
    # ---------------- air shimmer ----------------
    air = np.zeros(n)
    for f in (1174.66, 1479.98, 1760.0, 2349.32):
        air += np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.15, 0.4) * t))
    air *= 0.012 * env(t, reveal - 1.5, reveal + 3)
    dry = np.stack([pad * 0.9 + air, pad * 0.9 + air * 0.8], 1)
    dry[:, 1] = np.roll(dry[:, 1], int(0.011 * SR))       # slight stereo width
    ir = reverb_ir()
    wet = np.stack([signal.fftconvolve(dry[:, c], ir[:, c])[:n] for c in range(2)], 1)
    # a noise IR colours pure tones differently per channel: balance L/R energy
    wet /= np.sqrt((wet ** 2).mean(0, keepdims=True)) / np.sqrt((wet ** 2).mean())
    mix = 0.35 * dry + 0.9 * wet + wind
    # master fade in / out
    mix *= (env(t, 0, 1.2) * (1 - env(t, duration - 2.5, duration)))[:, None]
    mix /= np.abs(mix).max()
    mix *= 0.5 ** 0.5 * 0.85   # about -4 dBFS peak
    pcm = (mix * 32767).astype(np.int16)
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())


if __name__ == "__main__":
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 22.0
    out = sys.argv[2] if len(sys.argv) > 2 else "soundtrack.wav"
    reveal = float(sys.argv[3]) if len(sys.argv) > 3 else 15.5
    make(dur, out, reveal)
    print("wrote", out)
