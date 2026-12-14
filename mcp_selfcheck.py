#!/usr/bin/env python3
"""Self-check of mcp_reco.py on synthetic data (no input files): python3 mcp_selfcheck.py"""
import numpy as np

import mcp_reco as mr

rng = np.random.default_rng(3)
DT, T = 0.2, 6.25
s = np.arange(1024) * DT

# clock edges and CFD time of a known waveform
phase, t_true = 1.37, 91.234
clk = 2300 + 600 * np.tanh(4 * np.sin(2 * np.pi * (s - phase) / T)) + rng.normal(0, 2, s.size)
e = mr.clock_edges(clk, DT)
assert np.allclose(np.mod(e - phase + T / 2, T) - T / 2, 0, atol=0.02), e[:5]
pulse = 3400 - 800 * np.exp(-0.5 * ((s - t_true - 0.6) / 0.35) ** 2) + rng.normal(0, 2, s.size)
amp, t, _, _ = mr.mcp_pulse(pulse, DT, 0.5)
assert abs(amp - 800) < 20 and abs(t - (t_true + 0.6 - 0.35 * np.sqrt(2 * np.log(2)))) < 0.02, (amp, t)

# matching: TOFHIR misses 2% of the triggers, H4DAQ times have 30 us jitter and a 1e-5 scale difference
x_true = np.cumsum(rng.uniform(950, 1600, 3000))
keep = rng.random(3000) > 0.02
y = (1e6 * x_true[keep] * (1 + 1.4e-5)).astype(np.int64) + 10 ** 13
x = (x_true + rng.normal(0, 30, 3000)).astype(np.int64)
idx, _ = mr.match_times(x, y, 300.)
truth = np.where(keep, np.cumsum(keep) - 1, -1)
assert np.mean(idx[keep] == truth[keep]) > 0.995 and np.mean(idx[~keep] == -1) > 0.9, \
    (np.mean(idx[keep] == truth[keep]), np.mean(idx[~keep] == -1))

# scope (coarse=True): one file = 2500 triggers from the middle of the spill, 9 ppm scale, ns-precise times,
# unknown start; ch192 also has triggers outside the file and misses 1% of those inside
yt = np.cumsum(rng.uniform(50, 600, 12000))                       # all triggers of the spill [us]
f0 = 4000
inside = rng.random(2500) > 0.01
y = (1e6 * np.concatenate([yt[:f0], yt[f0:f0 + 2500][inside], yt[f0 + 2500:]])).astype(np.int64) + 10 ** 12
x = (yt[f0:f0 + 2500] - yt[f0]) * (1 - 9e-6) + 57551.5e6 + rng.normal(0, 1e-3, 2500)
idx, r = mr.match_times(x, y, 5., coarse=True)
truth = np.where(inside, f0 + np.cumsum(inside) - 1, -1)
assert np.mean(idx[inside] == truth[inside]) > 0.999 and np.mean(idx[~inside] == -1) > 0.9, \
    (np.mean(idx[inside] == truth[inside]), np.mean(idx[~inside] == -1))

# time frame: t192 = t_mcp + latency + 700 ps jitter; delta = t_mcp mod T. t_mcp must be recovered exactly
t_mcp = rng.uniform(0, 1e9, 5000)
t192 = np.round(t_mcp + 148e3 + rng.normal(0, 700, t_mcp.size)).astype(np.int64)
delta = np.mod(t_mcp - 313., T * 1e3)          # clock edges at 313 ps + k*T in the TOFHIR frame
c, _ = mr.phase_constant(t192, delta)
rec = t192 + mr.mcp_time(t192, delta, c)
off = rec - t_mcp
assert np.ptp(off) < 1e-3, np.ptp(off)        # one constant offset for every event, no cycle slips
print('mcp_reco self-check OK')
