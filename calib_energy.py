#!/usr/bin/env python3
"""Step 1b: energy vs QDC integration time, per channel and run (DUT L/R of every bar, REF L/R of every bar).

TOFHIR integrates the charge from the t1 clock edge to the qcoarse edge: ti = ((qcoarse - t1coarse) mod 1024) + qT1
clock cycles (qcoarse is a 10-bit counter). The pedestal subtracted is flat, so E grows linearly with ti
(abenagli.web.cern.ch/MTD/MTDTB_CERN_Sep25/phase.html, part 1). The slope has an additive and a multiplicative part
(there k = 9.9 % + 4.7 ADC/Q), so the model is dE/dti = c0 + c1 * E. Fit per (channel, run): in 9 bins of ti the
quantiles 30 %, 35 %, ..., 90 % of E are fitted with lines; their slopes vs their level at TREF give c0, c1. Quantiles
instead of a mean: robust to the tails. The fit needs the UNCUT spectra: a cut at fixed E (the energy windows of the
selection) removes a ti-dependent fraction and biases every quantile (k about 20 % low in a simulation), so the selection
keeps the events outside the windows and tri_io.load_sample applies the windows after this correction.
Correction (every event moved to ti = TREF): E -> (E - c0 * D) / (1 + c1 * D), D = ti - TREF (clipped to the fitted range).
k = (c0 + c1 * median) / median is quoted per cycle. A (channel, run) with fewer than --min-events events uses the fit of
all its runs.

DUT events are deduplicated by entry over the REF samples, REF events over the DUT bars.
Output: <npz>/<label>/calib_energy/energy_thTT.json (read by tri_io.load_sample, which applies it to every step),
plots in <WWW>/<label>/thTT/calib_energy/.

    python3 calib_energy.py --label R4306_Vov3.00 --vov 3 --threshold 20
"""
import json
from pathlib import Path

import numpy as np

import tri_io
from corrections import inlier

TREF = 4.0   # cycles, centre of the standard QDC window (3.5 - 4.5)
SIDES = {'L': ('eL', 'qT1L', 't1cL', 'qcL'), 'R': ('eR', 'qT1R', 't1cR', 'qcR')}


def ti(qT1, t1c, qc):
    """QDC integration time [clock cycles]."""
    return ((qc.astype(np.int64) - t1c.astype(np.int64)) % 1024) + qT1


def path(npz, label, th):
    return Path(npz) / label / 'calib_energy' / f'energy_th{int(th):02d}.json'


QUANTILES = np.arange(30, 91, 5)
NBINS = 9


def quantile_slopes(t, e, lo, hi):
    """Slope [ADC/cycle] and level at TREF [ADC] of each quantile of E vs ti."""
    edges = np.linspace(lo, hi, NBINS + 1)
    c, b = 0.5 * (edges[1:] + edges[:-1]), np.digitize(t, edges) - 1
    ok = [i for i in range(NBINS) if (b == i).sum() >= 50]
    v = np.array([np.percentile(e[b == i], QUANTILES) for i in ok])   # (bin, quantile)
    s, i0 = np.polyfit(c[ok], v, 1)
    return s, i0 + s * TREF


def fit_model(t, e, lo, hi):
    """(c0 [ADC/cycle], c1 [1/cycle], slopes, levels)."""
    s, v = quantile_slopes(t, e, lo, hi)
    c1, c0 = np.polyfit(v, s, 1)
    return float(c0), float(c1), s, v


def correct(cal, e, t, run):
    """Energy moved to ti = TREF with the (c0, c1) of each event's run (fit of all runs if the run has none)."""
    p = np.array([cal['runs'].get(str(int(r)), cal['all']) for r in run]) if len(run) else np.zeros((0, 2))
    d = np.clip(t, *cal['range']) - TREF
    return (e - p[:, 0] * d) / (1 + p[:, 1] * d)


def apply(s, cal):
    """Correct eL, eR (DUT) and reL, reR (REF) of a sample in place. cal = loaded json."""
    for side, (e, q, c, k) in SIDES.items():
        for pre, ch in (('', int(s['dut_ch'][0 if side == 'L' else 1])), ('r', int(s['ref_ch'][0 if side == 'L' else 1]))):
            key = str(ch)
            if key not in cal['channels']:
                raise RuntimeError(f'no energy calibration for channel {ch}: rerun calib_energy.py')
            s[pre + e] = correct(cal['channels'][key], s[pre + e], ti(s[pre + q], s[pre + c], s[pre + k]), s['run'])
    s['energy_corrected'] = True


def collect(a):
    """{channel: dict(name, e, ti, run)} from all the samples of the label at this threshold."""
    raw = {}
    for bar in a.bars:
        for ref in a.refs:
            f = tri_io.npz_path(a.npz, a.label, ref, bar, a.vov, a.threshold)
            if not f.is_file():
                continue
            s = tri_io.load_sample(a.npz, a.label, ref, bar, a.vov, a.threshold, raw=True)
            if 'qT1L' not in s:
                raise SystemExit(f'[ERROR] {f} has no qT1/t1coarse/qcoarse: rerun preliminary_selection.py')
            for side, (e, q, c, k) in SIDES.items():
                i = 0 if side == 'L' else 1
                for pre, ch, name in (('', s['dut_ch'][i], f'DUT bar {bar} {side}'), ('r', s['ref_ch'][i], f'REF{ref} {side}')):
                    raw.setdefault(int(ch), dict(name=name, parts=[]))['parts'].append(
                        (s['entry'], s[pre + e], ti(s[pre + q], s[pre + c], s[pre + k]), s['run']))
    out = {}
    for ch, d in raw.items():
        entry, e, t, run = map(np.concatenate, zip(*d['parts']))
        _, first = np.unique(entry, return_index=True)          # one event per channel
        out[ch] = dict(name=d['name'], e=e[first], ti=t[first], run=run[first])
    return out


def fit_channel(d, min_events):
    t, e = d['ti'], d['e']
    lo = float(np.floor(np.median(t) - 0.5) + 0.5)          # main clock cycle of the window (3.5 - 4.5 here);
    hi = lo + 1.                                            # the ~2 % in other cycles get the edge correction
    w = (t >= lo) & (t <= hi)
    c0, c1, s, v = fit_model(t[w], e[w], lo, hi)
    med = float(np.median(e[w]))
    runs, info = {}, {}
    for r in np.unique(d['run']):
        m = w & (d['run'] == r)
        if m.sum() >= min_events:
            r0, r1, _, _ = fit_model(t[m], e[m], lo, hi)
            rm = float(np.median(e[m]))
            runs[str(int(r))], info[str(int(r))] = [r0, r1], dict(n=int(m.sum()), median=rm, k=(r0 + r1 * rm) / rm)
    return dict(name=d['name'], range=[lo, hi], all=[c0, c1], n=int(w.sum()), median=med, k=(c0 + c1 * med) / med,
                slopes=s.tolist(), levels=v.tolist(), rms_line=float(np.std(s - (c0 + c1 * v))), runs=runs, runs_info=info)


def plot_channels(chans, data, fits, dest, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from triangulation import _data_panel, _profile, fit_style
    fig, axs = plt.subplots(len(chans), 3, figsize=(18, 4.3 * len(chans)), squeeze=False)
    for row, ch in zip(axs, chans):
        d, f = data[ch], fits[ch]
        t, e = d['ti'], d['e']
        lo, hi = f['range']
        w = (t >= lo) & (t <= hi)
        yr = tuple(np.percentile(e[w], [1, 99]))
        g = np.linspace(lo, hi, 50)
        ec = correct(f, e, t, d['run'])
        for ax, y, when in ((row[0], e, 'before'), (row[1], ec, f'after the per-run correction (to ti = {TREF:g})')):
            _data_panel(ax, t[w], y[w], (lo, hi), yr)
            s, v = quantile_slopes(t[w], y[w], lo, hi)
            for q in (0, 4, 8, 12):                          # quantiles 30, 50, 70, 90 %: fitted lines
                ax.plot(g, v[q] + s[q] * (g - TREF), label='30, 50, 70, 90 % quantiles' if ax is row[0] and q == 0 else None,
                        **fit_style(1.5))
            ax.set(title=f'{d["name"]} (ch {ch}): {when}', xlabel='ti = (qcoarse − t1coarse) mod 1024 + qT1 [cycles]',
                   ylabel='energy [ADC]' + (', corrected' if ax is row[1] else ''))
        row[0].legend(fontsize=8, loc='upper left')
        row[2].plot(f['levels'], f['slopes'], 'o', color='#257de0', ms=6, label='quantiles 30–90 %, all runs')
        x = np.array([min(f['levels']), max(f['levels'])])
        row[2].plot(x, f['all'][0] + f['all'][1] * x, color='#d62728', lw=2,
                    label=f'{f["all"][0]:.1f} ADC + {100 * f["all"][1]:.1f} % E;  k(median) = {100 * f["k"]:.1f} %/cycle')
        for r, p in f['runs'].items():
            row[2].plot(x, p[0] + p[1] * x, color='#999999', lw=0.7)
        row[2].set(title='slope vs energy level (grey: per run)', xlabel='quantile level at ti = 4 [ADC]', ylabel='dE/dti [ADC/cycle]')
        row[2].legend(fontsize=8)
    fig.suptitle(f'{title}: energy vs QDC integration time. Viridis: events (log z), red: lines fitted to quantiles of E')
    fig.tight_layout(); fig.savefig(dest, dpi=90); plt.close(fig)


def main():
    import mcp_triangulation as mt
    p = mt.parser(__doc__)
    p.add_argument('--min-events', type=int, default=2000, help='per (channel, run); below: fit of all runs')
    a = p.parse_args()
    data = collect(a)
    if not data:
        raise SystemExit(f'[ERROR] {a.label}: no samples at th {a.threshold}')
    fits = {ch: fit_channel(d, a.min_events) for ch, d in data.items()}
    out = path(a.npz, a.label, a.threshold)
    out.parent.mkdir(parents=True, exist_ok=True)
    tri_io.write_json(out, dict(meta=dict(label=a.label, vov=a.vov, threshold=a.threshold, tref=TREF, min_events=a.min_events),
                                channels={str(ch): f for ch, f in fits.items()}))
    pdir = Path(a.out) / a.label / f'th{a.threshold:02d}' / 'calib_energy'
    pdir.mkdir(parents=True, exist_ok=True)
    groups = {}
    for ch, f in fits.items():
        groups.setdefault(f['name'].rsplit(' ', 1)[0], []).append(ch)
    for g, chans in groups.items():
        chans = sorted(chans, key=lambda c: fits[c]['name'])
        plot_channels(chans, data, fits, pdir / (g.replace(' ', '_').lower() + '.png'), f'{a.label} th {a.threshold}, {g}')
    for ch in sorted(fits, key=lambda c: fits[c]['name']):
        f = fits[ch]
        ks = [100 * v['k'] for v in f['runs_info'].values()]
        print(f'  {f["name"]:14s} ch {ch:3d}: N {f["n"]:7d}  dE/dti = {f["all"][0]:5.1f} ADC + {100 * f["all"][1]:4.1f} % E '
              f'(line rms {f["rms_line"]:.1f}), k(median) = {100 * f["k"]:5.1f} %/cycle'
              + (f', per run {min(ks):.1f} … {max(ks):.1f}' if ks else ', no run with enough events'), flush=True)
    print(f'{a.label}: {len(fits)} channels -> {out}, plots in {pdir}')


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['--selfcheck']:
        rng = np.random.default_rng(3)
        t = rng.uniform(3.5, 4.5, 200000)
        e4 = 400 * rng.gamma(20, 0.05, t.size)                         # skewed spectrum at ti = TREF
        e = e4 + (10 + 0.06 * e4) * (t - TREF)                         # dE/dti = 10 ADC + 6 % E
        c0, c1, _, _ = fit_model(t, e, 3.5, 4.5)                       # uncut spectra (windows applied after)
        assert abs(c0 - 10) < 3 and abs(c1 - 0.06) < 0.01, (c0, c1)
        ec = correct(dict(range=[3.5, 4.5], all=[c0, c1], runs={}), e, t, np.zeros(t.size))
        assert np.percentile(np.abs(ec - e4), 99) < 3, np.percentile(np.abs(ec - e4), 99)
        print(f'calib_energy self-check OK: c0 = {c0:.1f} ADC/cycle (true 10), c1 = {100 * c1:.2f} % (true 6), '
              f'99 % of |E_corr - E_true| < {np.percentile(np.abs(ec - e4), 99):.2f} ADC')
    else:
        main()
