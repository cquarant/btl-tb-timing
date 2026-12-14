#!/usr/bin/env python3
"""Step triangulation of the labels WITHOUT the MCP: time resolution of tAve = (tL+tR)/2 of the DUT bar and of the REF
bar, one (DUT bar, REF bar) pair at a time, from DUT and REF only.

Corrections (k-fold, fold = entry % k; every event is corrected with fits that did not see it):
  DUT L, R vs the corrected REF tAve, REF L, R vs the corrected DUT tAve, alternated (--n-iter): walk polN(E) common to
  all the runs + qT1 lookup per run (corrections.RunPhaseCorrection, as calib_vs_mcp.py).
  Method A of each bar: (xL - xR) of the corrected channels vs pol3(eL/eR) + lookup in the mean phase (mt.qmean).
Estimators of sigma(tAve), on the same events (D, R: corrected tAve of DUT and REF; xL, xR: DUT channels; rL, rR: REF):
  DUT triangle:  sigma_D^2 = [V(D - rL) + V(D - rR) - V(rL - rR)] / 2    (assumes cov(rL, rR) = 0: a positive REF L-R
                 covariance is added to sigma_D^2)
  REF triangle:  sigma_R^2 = [V(R - xL) + V(R - xR) - V(xL - xR)] / 2    (the same with the DUT L-R covariance)
  Method A:      sigma(xL - xR)/2 and sigma(rL - rR)/2, with the tDiff correction (direct) and without (matched)
  closure:       sigma(D - R) vs sqrt(sigma_D^2 + sigma_R^2) of each method
Metrics: RMS, sigma_eff, Gaussian core; errors from an event bootstrap with the corrections fixed.
Output: <out>/<label>/thTT/triangulation_nomcp/{summary.csv, barBB_refRR.{json,md,png}, barBB_refRR_residuals.png}

    python3 dutref_triangulation.py --label G58_Vov3.00 --vov 3 --threshold 10
"""
import csv
import time
from pathlib import Path

import mcp_triangulation as mt   # first: it limits the BLAS threads before numpy starts them
import numpy as np

import tri_io
from corrections import ChannelCorrection, RunPhaseCorrection, inlier
from triangulation import METRICS, TDIFF_DEGREE, variance, sroot, sigma_eff

SIDES = dict(D=('L', 'R', 'eL', 'eR', 'qT1L', 'qT1R'), R=('rL', 'rR', 'reL', 'reR', 'rqT1L', 'rqT1R'))
QUANT = ('D-rL', 'D-rR', 'rL-rR', 'R-xL', 'R-xR', 'xL-xR', 'tDiffD', 'tDiffR', 'D-R')
SCALARS = ('sigma_D_tri', 'sigma_R_tri', 'A_D', 'A_R', 'A_D_matched', 'A_R_matched', 'sigma_DR',
           'closure_tri', 'closure_A', 'var_D_tri', 'var_R_tri')


def load(a, bar, ref):
    """Events of the pair: times relative to the DUT raw tL, energies corrected by calib_energy.py, every channel above
    mt.MIN_PEAK_FRACTION of its peak (as the MCP chain), events with another particle (|D - R| > 5 sigma_eff) dropped."""
    s = tri_io.load_sample(a.npz, a.label, ref, bar, a.vov, a.threshold)
    if 'qT1L' not in s:
        raise SystemExit(f'[ERROR] {a.label} REF{ref} bar {bar}: no qT1 in the npz, rerun preliminary_selection.py')
    t0 = s['tL']
    ev = dict(entry=s['entry'], run=s['run'], L=np.zeros(len(t0)), R=(s['tR'] - t0).astype(float),
              rL=(s['rtL'] - t0).astype(float), rR=(s['rtR'] - t0).astype(float))
    for k in ('eL', 'eR', 'reL', 'reR', 'qT1L', 'qT1R', 'rqT1L', 'rqT1R'):
        ev[k] = s[k].astype(float)
    ev = mt.take(ev, mt.channels_above_peak_fraction(ev))
    return mt.take(ev, inlier(0.5 * (ev['rL'] + ev['rR']) - 0.5 * (ev['L'] + ev['R']), 5.)), str(s.get('chain_sig'))


def center(y):
    return y - np.median(y)


def tave(ev, c, side):
    L, R, eL, eR, qL, qR = (ev[k] for k in SIDES[side])
    return 0.5 * (L - c[side + 'L'](eL, qL, ev['run']) + R - c[side + 'R'](eR, qR, ev['run']))


def fit(ev, a):
    """Alternating DUT / REF channel fit + the Method A correction of each bar. Keys DL, DR, RL, RR, QD, QR."""
    ch = lambda: RunPhaseCorrection(a.walk_degree, a.phase_bins, a.min_bin)
    zero = lambda e, q, r: np.zeros(len(e))
    c = dict(DL=zero, DR=zero, RL=zero, RR=zero)
    for _ in range(a.n_iter):
        for side, other in (('D', 'R'), ('R', 'D')):
            T = tave(ev, c, other)
            L, R, eL, eR, qL, qR = (ev[k] for k in SIDES[side])
            c[side + 'L'] = ch().fit(eL, qL, ev['run'], center(L - T))
            c[side + 'R'] = ch().fit(eR, qR, ev['run'], center(R - T))
    for side in 'DR':
        L, R, eL, eR, qL, qR = (ev[k] for k in SIDES[side])
        xd = (L - c[side + 'L'](eL, qL, ev['run'])) - (R - c[side + 'R'](eR, qR, ev['run']))
        c['Q' + side] = ChannelCorrection(TDIFF_DEGREE, a.phase_bins).fit(eL / eR, mt.qmean(qL, qR), xd)
    return c


def corrected(ev, c):
    """Per-event corrected channel times (xL, xR DUT; rL, rR REF) and Method A tDiff of each bar."""
    out = {}
    for side, (a_, b_) in (('D', ('xL', 'xR')), ('R', ('rL', 'rR'))):
        L, R, eL, eR, qL, qR = (ev[k] for k in SIDES[side])
        out[a_] = L - c[side + 'L'](eL, qL, ev['run'])
        out[b_] = R - c[side + 'R'](eR, qR, ev['run'])
        out['tDiff' + side] = out[a_] - out[b_] - c['Q' + side](eL / eR, mt.qmean(qL, qR))
    return out


def quantities(x):
    D, R = 0.5 * (x['xL'] + x['xR']), 0.5 * (x['rL'] + x['rR'])
    q = {'D-rL': D - x['rL'], 'D-rR': D - x['rR'], 'rL-rR': x['rL'] - x['rR'], 'R-xL': R - x['xL'], 'R-xR': R - x['xR'],
         'xL-xR': x['xL'] - x['xR'], 'tDiffD': x['tDiffD'], 'tDiffR': x['tDiffR'], 'D-R': D - R}
    return {k: center(v) for k, v in q.items()}


def derive(q, metric, window):
    V = {k: variance(v, metric, window) for k, v in q.items()}
    vD = 0.5 * (V['D-rL'] + V['D-rR'] - V['rL-rR'])
    vR = 0.5 * (V['R-xL'] + V['R-xR'] - V['xL-xR'])
    r = dict(var_D_tri=vD, var_R_tri=vR, sigma_D_tri=sroot(vD), sigma_R_tri=sroot(vR),
             A_D=sroot(V['tDiffD'] / 4), A_R=sroot(V['tDiffR'] / 4),
             A_D_matched=sroot(V['xL-xR'] / 4), A_R_matched=sroot(V['rL-rR'] / 4), sigma_DR=sroot(V['D-R']))
    r['closure_tri'] = sroot(vD + vR) if np.isfinite(vD + vR) else np.nan     # to compare with sigma_DR
    r['closure_A'] = sroot((V['tDiffD'] + V['tDiffR']) / 4)
    return r


def kfold(ev, a):
    """Corrections per fold (fit without the fold) and the k-fold corrected quantities of every event."""
    fold = ev['entry'] % a.folds
    cs = {'all': fit(ev, a), **{f'fold{f}': fit(mt.take(ev, fold != f), a) for f in range(a.folds)}}
    x = {k: np.empty(len(fold)) for k in ('xL', 'xR', 'rL', 'rR', 'tDiffD', 'tDiffR')}
    for f in range(a.folds):
        m = fold == f
        for k, v in corrected(mt.take(ev, m), cs[f'fold{f}']).items():
            x[k][m] = v
    return cs, x


def bootstrap(q, a, rng):
    n = len(q['D-R'])
    boots = []
    for _ in range(a.bootstrap):
        i = rng.integers(0, n, n)
        qq = {k: v[i] for k, v in q.items()}
        boots.append({m: derive(qq, m, a.core_window) for m in METRICS})
    return boots


def summary_rows(a, bar, ref, n, nominal, boots):
    rows = []
    for m in METRICS:
        r = dict(label=a.label, vov=a.vov, th=a.threshold, bar=bar, ref=ref, metric=m, n=n)
        for k in SCALARS:
            v = np.array([b[m][k] for b in boots], float)
            fin = v[np.isfinite(v)]
            r[k] = nominal[m][k]
            r[k + '_err'] = np.std(fin, ddof=1) if len(fin) > 2 else np.nan
        rows.append(r)
    return rows


def write_md(path, a, bar, ref, n, rows, runs):
    """Summary table of the pair (the three metrics)."""
    lab = [('σ(tAve DUT), triangle D, rL, rR', 'sigma_D_tri'), ('σ(tAve DUT), Method A', 'A_D'),
           ('σ(tAve DUT), Method A without tDiff corr.', 'A_D_matched'), ('σ(tAve REF), triangle R, xL, xR', 'sigma_R_tri'),
           ('σ(tAve REF), Method A', 'A_R'), ('σ(tAve REF), Method A without tDiff corr.', 'A_R_matched'),
           ('σ(D − R)', 'sigma_DR'), ('√(σ²_D + σ²_R), triangles', 'closure_tri'), ('√(σ²_D + σ²_R), Method A', 'closure_A')]
    by = {r['metric']: r for r in rows}
    out = [f'# {a.label} th {a.threshold}: DUT bar {bar}, REF bar {ref}, {n} events, runs {" ".join(map(str, runs))} (no MCP)', '',
           '| quantity [ps] | ' + ' | '.join(METRICS) + ' |', '|---|' + '---|' * len(METRICS)]
    for t, k in lab:
        out.append(f'| {t} | ' + ' | '.join(f'{by[m][k]:.1f} ± {by[m][k + "_err"]:.1f}' for m in METRICS) + ' |')
    path.write_text('\n'.join(out) + '\n')


def plot(ev, c, q, a, bar, ref, path):
    """Rows DUT L, DUT R, REF L, REF R: walk (all runs) and qT1 lookup per run; last row: Method A of DUT and REF."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from triangulation import _data_panel, _profile, fit_style
    fig, axs = plt.subplots(5, 2, figsize=(14, 25))
    runs = np.unique(ev['run'])
    colors = plt.cm.tab10(np.arange(len(runs)) % 10)
    names = dict(D=f'DUT bar {bar}', R=f'REF bar {ref}')
    i = 0
    for side, other in (('D', 'R'), ('R', 'D')):
        T = tave(ev, c, other)
        for ch, (t, e, qq) in (('L', SIDES[side][0::2]), ('R', SIDES[side][1::2])):
            cc, row = c[side + ch], axs[i]
            y = center(ev[t] - T)
            ph = cc._lookup(ev[qq], ev['run'])
            yw = y - ph   # the walk was fitted on these values
            xr = tuple(np.percentile(ev[e], [0.2, 99.8]))
            _profile(row[0], ev[e], yw, _data_panel(row[0], ev[e], yw, xr))
            g = np.linspace(*xr, 200)
            row[0].plot(g, cc.poly(np.clip(g, *cc.erange)), **fit_style())
            row[0].set(title=f'{names[side]} {ch}: walk {cc.walk_name} (all runs)', xlabel='energy [ADC, corrected]',
                       ylabel=f't{ch} − tAve({names[other]}), phase-corrected [ps]')
            r = y - cc.poly(np.clip(ev[e], *cc.erange))
            _data_panel(row[1], ev[qq], r, (cc.edges[0], cc.edges[-1]))
            for u, col in zip(runs, colors):   # no pooled profile: the correction is the per-run stairs
                row[1].stairs(cc.runs.get(int(u), cc.all), cc.edges, color=col, lw=1.8, label=f'run {u}')
            row[1].legend(fontsize=7, ncol=2)
            row[1].set(title=f'{names[side]} {ch}: lookup in qT1 per run', xlabel='qT1 [cycles]', ylabel='residual after walk [ps]')
            i += 1
    for k, side in enumerate('DR'):
        L, R, eL, eR, qL, qR = (ev[x] for x in SIDES[side])
        cQ, ax = c['Q' + side], axs[4, k]
        xd = (L - c[side + 'L'](eL, qL, ev['run'])) - (R - c[side + 'R'](eR, qR, ev['run']))
        rat = eL / eR
        xr = tuple(np.percentile(rat, [0.5, 99.5]))
        y = xd - cQ.values[cQ._bin(mt.qmean(qL, qR))] if cQ.nbins > 0 else xd
        _profile(ax, rat, y, _data_panel(ax, rat, y, xr))
        g = np.linspace(*xr, 200)
        ax.plot(g, cQ.poly(np.clip(g, *cQ.erange)), **fit_style())
        ax.set(title=f'{names[side]}: Method A, tL − tR vs eL/eR (pol{TDIFF_DEGREE})', xlabel='eL / eR',
               ylabel='xL − xR, phase of the mean removed [ps]')
    fig.suptitle(f'{a.label} th {a.threshold}: DUT bar {bar} × REF bar {ref}, no MCP ({len(ev["entry"])} events). '
                 'Fits on all the events; viridis: events (log z), white dots: trimmed mean, red: fit', y=0.995)
    fig.tight_layout(); fig.savefig(path, dpi=70); plt.close(fig)


def plot_residuals(q, nominal, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 3, figsize=(16, 12))
    lab = {'D-rL': 'tAve(DUT) − tL(REF)', 'D-rR': 'tAve(DUT) − tR(REF)', 'rL-rR': 'tL(REF) − tR(REF)',
           'R-xL': 'tAve(REF) − tL(DUT)', 'R-xR': 'tAve(REF) − tR(DUT)', 'xL-xR': 'tL(DUT) − tR(DUT)',
           'tDiffD': 'tL − tR DUT, tDiff corrected', 'tDiffR': 'tL − tR REF, tDiff corrected', 'D-R': 'tAve(DUT) − tAve(REF)'}
    for ax, k in zip(axs.flat, QUANT):
        v = q[k]
        w = 5 * sigma_eff(v)
        ax.hist(v, bins=100, range=(-w, w), histtype='step', color='#257de0', lw=1.5)
        ax.set(title=lab[k], xlabel='ps', yscale='log')
        ax.text(0.02, 0.95, f'σ_eff {sigma_eff(v):.1f} ps\nRMS {np.std(v):.1f} ps', transform=ax.transAxes, va='top', fontsize=9)
    e = nominal['eff']
    fig.suptitle(f'{title}. σ_eff: tAve DUT triangle {e["sigma_D_tri"]:.1f}, Method A {e["A_D"]:.1f}; '
                 f'tAve REF triangle {e["sigma_R_tri"]:.1f}, Method A {e["A_R"]:.1f} ps (k-fold)')
    fig.tight_layout(); fig.savefig(path, dpi=70); plt.close(fig)


def main():
    p = mt.parser(__doc__)
    p.add_argument('--walk-degree', type=int, default=1, choices=[1, 2, 3])
    p.add_argument('--phase-bins', type=int, default=12, help='qT1 lookup bins (also the mean-phase bins of Method A)')
    p.add_argument('--min-bin', type=int, default=30, help='per (run, bin); below: the value of all the runs')
    p.add_argument('--n-iter', type=int, default=3)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--bootstrap', type=int, default=200)
    p.add_argument('--core-window', type=float, default=2.0)
    p.add_argument('--min-events', type=int, default=500)
    p.add_argument('--seed', type=int, default=20261210)
    a = p.parse_args()
    out = Path(a.out) / a.label / f'th{a.threshold:02d}' / 'triangulation_nomcp'
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = []
    for bar in a.bars:
        for ref in mt.ref_list(a, bar):
            t0 = time.time()
            ev, sig = load(a, bar, ref)
            n = len(ev['entry'])
            if n < a.min_events:
                print(f'  bar {bar} REF{ref}: {n} events, skipped', flush=True)
                continue
            cs, x = kfold(ev, a)
            q = quantities(x)
            nominal = {m: derive(q, m, a.core_window) for m in METRICS}
            r = summary_rows(a, bar, ref, n, nominal, bootstrap(q, a, rng))
            rows += r
            stem = out / f'bar{bar:02d}_ref{ref:02d}'
            flat = {f'{k}.{ch}': c for k, d in cs.items() for ch, c in d.items()}
            mt.save_calib(stem.with_suffix('.json'), flat, label=a.label, vov=a.vov, threshold=a.threshold, bar=bar, ref=ref,
                          folds=a.folds, n=n, runs=np.unique(ev['run']), chain_sig=sig, walk_degree=a.walk_degree,
                          phase_bins=a.phase_bins, min_bin=a.min_bin, results={m: nominal[m] for m in METRICS})
            write_md(stem.with_suffix('.md'), a, bar, ref, n, r, np.unique(ev['run']).tolist())
            plot(ev, cs['all'], q, a, bar, ref, stem.with_suffix('.png'))
            plot_residuals(q, nominal, out / f'{stem.name}_residuals.png', f'{a.label} DUT bar {bar} × REF bar {ref}, {n} events')
            e = nominal['eff']
            print(f'  bar {bar} REF{ref}: {n} events; σ_eff tAve DUT: triangle {e["sigma_D_tri"]:.1f}, Method A {e["A_D"]:.1f}; '
                  f'tAve REF: triangle {e["sigma_R_tri"]:.1f}, Method A {e["A_R"]:.1f}; σ(D−R) {e["sigma_DR"]:.1f} '
                  f'({time.time() - t0:.0f} s)', flush=True)
    if not rows:
        raise SystemExit(f'[ERROR] {a.label}: no pair with {a.min_events} events')
    with open(out / 'summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{a.label}: {len(rows) // len(METRICS)} pairs -> {out}')


def selfcheck():
    """Known walk + per-run phase on the 4 channels, independent noise: the k-fold triangle and Method A must give
    back the tAve resolution of each bar (DUT 30, REF 40 ps) within a few ps."""
    import types
    rng = np.random.default_rng(3)
    n = 40000
    run = rng.choice([1, 2], n)
    T = rng.uniform(0, 1e5, n)
    ev = dict(entry=np.arange(n), run=run)
    sig = dict(L=42., R=42., rL=57., rR=57.)   # tAve: 42/sqrt2 = 29.7, 57/sqrt2 = 40.3
    for t, e, qk, off in (('L', 'eL', 'qT1L', 0), ('R', 'eR', 'qT1R', 300), ('rL', 'reL', 'rqT1L', 900), ('rR', 'reR', 'rqT1R', 1300)):
        ev[e] = rng.uniform(250, 600, n)
        t_ = T + off - 0.2 * ev[e] + rng.normal(0, sig[t], n)
        ev[qk] = t_ / 6250 % 1 + 0.5
        ev[t] = t_ + np.where(run == 1, 20 * np.sin(2 * np.pi * ev[qk]), 15 * np.cos(2 * np.pi * ev[qk]) + 25) - T
    a = types.SimpleNamespace(walk_degree=1, phase_bins=12, min_bin=30, n_iter=3, folds=5)
    _, x = kfold(ev, a)
    r = derive(quantities(x), 'rms', 2.)
    want = dict(sigma_D_tri=29.7, A_D=29.7, sigma_R_tri=40.3, A_R=40.3)
    for k, v in want.items():
        assert abs(r[k] - v) < 2.5, (k, r[k], v)
    print('dutref_triangulation self-check OK: ' + ', '.join(f'{k} {r[k]:.1f} (true {v})' for k, v in want.items()))


if __name__ == '__main__':
    import sys
    selfcheck() if sys.argv[1:] == ['--selfcheck'] else main()
