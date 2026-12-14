#!/usr/bin/env python3
"""Steps calib_dut_mcp / calib_ref_mcp: time calibration of the DUT bars (--side dut) or of the REF bars (--side ref)
against the MCP, on the MCP events of the label.

The MCP is read by another system (digitizer), so it has no TOFHIR clock-phase effect: it is the reference for the
phase and the walk of the bar channels (abenagli.web.cern.ch/MTD/MTDTB_CERN_Sep25/phase.html, part 2).
Events: good, in-time MCP pulse, one calibration per (DUT bar, REF bar) pair: each pair has its own time offset
(signal path lengths in the electronics) and the REF selects a region of the DUT bar; pooling the pairs with one
offset turned the offsets into a fake MCP walk (R4306: 22 instead of 13 ps). --side dut fits the DUT channels, --side ref
the REF channels of the same events. Energies corrected by calib_energy.py (tri_io.load_sample); every channel
above 0.8 x its peak (mt.channels_above_peak_fraction, in load_events: all the v2 steps).
Alternating fit (--n-iter), the constant removed at every step (it is degenerate):
  channel L (R):  t - M_corr  ->  walk pol1(E) common to all the runs + lookup in qT1 per run (12 bins; a bin with
                  fewer than --min-bin events in a run takes the value of all the runs). The 8 TACs together.
  MCP:            M - (L_corr + R_corr)/2  ->  walk quadrature sum (amplitude) + lookup in delta (as calib_mcp.py)
Then the Method A residual of the pair (both sides; the triangulation uses the DUT one): xL - xR (channels
corrected as above) vs pol3(eL/eR) + lookup in the mean phase of L and R (mt.qmean; not in qT1L - qT1R, which is the
fine time of tL - tR itself and wraps at the clock cycle).
k-fold: fold = entry % k; fit 'foldF' made without the events of fold F, 'all' with every event. The triangulation
corrects each event with the fits of its fold, so no event is corrected by a fit that saw it.
Output: <out>/<label>/thTT/calib_dut_mcp/barBB_refRR.json, calib_ref_mcp/refRR_barBB.json (+ .png)

    python3 calib_vs_mcp.py --side dut --label R4306_Vov3.00 --vov 3 --threshold 20
"""
import mcp_triangulation as mt   # first: it limits the BLAS threads before numpy starts them
import numpy as np
from corrections import ChannelCorrection, RunPhaseCorrection, inlier

KEYS = dict(dut=('L', 'R', 'eL', 'eR', 'qT1L', 'qT1R', 'tacL', 'tacR'),
            ref=('rL', 'rR', 'reL', 'reR', 'rqT1L', 'rqT1R', 'rtacL', 'rtacR'))


def collect(a, mcp):
    """{(DUT bar, REF bar): (MCP events, chain_sig, events cut for a channel below the peak fraction)}."""
    out = {}
    for bar in a.bars:
        for ref in mt.ref_list(a, bar):
            ev, _, info = mt.load_events(a.npz, a.label, ref, bar, a.vov, a.threshold, mcp, 1e3 * a.t192_window)
            if 'qT1L' not in ev:
                raise SystemExit(f'[ERROR] {a.label} REF{ref} bar {bar}: no qT1 in the npz, rerun preliminary_selection.py')
            out[bar, ref] = (ev, info['chain_sig'], info['n_low_channel'])
    return out


def center(y):
    return y - np.median(y)


def fit(ev, a):
    """Alternating channel / MCP fit on the events ev. Returns {L, R, M}."""
    L, R, eL, eR, qL, qR = (ev[k] for k in KEYS[a.side][:6])
    run, amp, delta = ev['run'], ev['amp'], ev['delta']
    M = ev['M'] - np.median(ev['M'] - 0.5 * (L + R))
    Mc = np.zeros(len(L))
    bar = lambda: RunPhaseCorrection(a.walk_degree, a.phase_bins, a.min_bin)
    for _ in range(a.n_iter):
        cL = bar().fit(eL, qL, run, center(L - (M - Mc)))
        cR = bar().fit(eR, qR, run, center(R - (M - Mc)))
        X = 0.5 * (L - cL(eL, qL, run) + R - cR(eR, qR, run))
        cM = mt.mcp_channel(a.mcp_walk, a.mcp_phase_bins).fit(amp, delta, center(M - X))
        Mc = cM(amp, delta)
    return dict(L=cL, R=cR, M=cM)


def fit_q(ev, c, a):
    """Method A residual of one pair: xL - xR (channels corrected by c) vs pol3(eL/eR) + mean phase."""
    L, R, eL, eR, qL, qR = (ev[k] for k in KEYS[a.side][:6])
    xd = (L - c['L'](eL, qL, ev['run'])) - (R - c['R'](eR, qR, ev['run']))
    return ChannelCorrection(mt.triangulation.TDIFF_DEGREE, a.phase_bins).fit(eL / eR, mt.qmean(qL, qR), xd)


def tdiff_kfold(ev, flat, a):
    """tL - tR of the pair, k-fold: with L, R corrected, and also with the Method A residual correction."""
    L, R, eL, eR, qL, qR = (ev[k] for k in KEYS[a.side][:6])
    b, q = np.empty(len(L)), np.empty(len(L))
    fold = ev['entry'] % a.folds
    for f in range(a.folds):
        m, k = fold == f, f'fold{f}'
        r = ev['run'][m]
        b[m] = (L[m] - flat[f'{k}.L'](eL[m], qL[m], r)) - (R[m] - flat[f'{k}.R'](eR[m], qR[m], r))
        q[m] = b[m] - flat[f'{k}.Q'](eL[m] / eR[m], mt.qmean(qL[m], qR[m]))
    return center(b), center(q)


def drop_outliers(ev, a):
    """Events with another particle in the MCP or in a channel (ns - us off)."""
    return inlier(ev['M'] - 0.5 * (ev[KEYS[a.side][0]] + ev[KEYS[a.side][1]]), 5.)


def kfold_residuals(ev, cs, a):
    """Per-event residuals, each event corrected with the fit of its fold: t - M of L and R, M - X, xL - xR."""
    L, R, eL, eR, qL, qR = (ev[k] for k in KEYS[a.side][:6])
    M = ev['M'] - np.median(ev['M'] - 0.5 * (L + R))
    out = {k: np.empty(len(L)) for k in ('L-M', 'R-M', 'M-X', 'tDiff')}
    fold = ev['entry'] % a.folds
    for f in range(a.folds):
        m, c = fold == f, cs[f'fold{f}']
        r = ev['run'][m]
        xL, xR = L[m] - c['L'](eL[m], qL[m], r), R[m] - c['R'](eR[m], qR[m], r)
        Mc = M[m] - c['M'](ev['amp'][m], ev['delta'][m])
        out['L-M'][m], out['R-M'][m], out['M-X'][m] = xL - Mc, xR - Mc, Mc - 0.5 * (xL + xR)
        out['tDiff'][m] = xL - xR
    return {k: center(v) for k, v in out.items()}


def plot(ev, c, res, a, name, path, q=None):
    """Rows: channel L, channel R (walk, phase per run, residual per TAC), MCP (walk, phase, M - X), and, with
    q = (REF bar, its Method A residual fit, tDiff k-fold before, after), Method A of that sample."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from triangulation import _data_panel, _profile, fit_style
    sig = mt.sigma_eff
    fig, axs = plt.subplots(4 if q else 3, 3, figsize=(19, 20 if q else 15))
    runs = np.unique(ev['run'])
    colors = plt.cm.tab10(np.arange(len(runs)) % 10)
    for row, side, tac in ((axs[0], 'L', KEYS[a.side][6]), (axs[1], 'R', KEYS[a.side][7])):
        cc = c[side]
        e, yw, ph, r, run = cc.data
        xr = tuple(np.percentile(e, [0.2, 99.8]))
        _profile(row[0], e, yw, _data_panel(row[0], e, yw, xr))
        x = np.linspace(*xr, 200)
        row[0].plot(x, cc.poly(np.clip(x, *cc.erange)), **fit_style())
        row[0].set(title=f'{name} {side}: walk {cc.walk_name} (all runs)', xlabel='energy [ADC, corrected]',
                   ylabel=f't{side} - M, phase-corrected [ps]')
        _data_panel(row[1], ph, r, (cc.edges[0], cc.edges[-1]))   # no pooled profile: the correction is the per-run stairs
        off = np.mean(r[inlier(r)])
        for u, col in zip(runs, colors):
            row[1].stairs(cc.runs.get(int(u), cc.all) + off, cc.edges, color=col, lw=1.8, label=f'run {u}')
        row[1].legend(fontsize=7, ncol=2)
        row[1].set(title=f'{name} {side}: lookup in qT1 per run', xlabel='qT1 [cycles]', ylabel='residual after walk [ps]')
        t, y = ev[tac], res[f'{side}-M']
        tacs = np.unique(t)
        mu = [np.mean(y[(t == k)][inlier(y[t == k])]) for k in tacs]
        er = [sig(y[t == k]) / np.sqrt((t == k).sum()) for k in tacs]
        row[2].errorbar(tacs, mu, er, fmt='o', color='#257de0')
        row[2].axhline(0, color='k', lw=0.6)
        row[2].set(title=f'{name} {side}: residual per TAC after the correction (k-fold)', xlabel='TAC',
                   ylabel='trimmed mean of t - M_corr [ps]')
    cM = c['M']
    amp, delta, yM = cM.data[0], cM.data[2], cM.data[1]
    xa = tuple(np.percentile(amp, [0.5, 99.5]))
    w = 4 * sig(yM)
    m = np.abs(yM) < w
    _profile(axs[2, 0], amp, yM, _data_panel(axs[2, 0], amp[m], yM[m], xa, (-w, w)))
    g = np.linspace(*xa, 200)
    axs[2, 0].plot(g, cM.poly(np.clip(g, *cM.erange)), label=mt.walk_params(cM), **fit_style())
    axs[2, 0].legend(fontsize=8)
    axs[2, 0].set(title='MCP: walk', xlabel='MCP amplitude [ADC]', ylabel='M - (L+R)/2 corrected [ps]')
    if cM.nbins > 0:
        rM = cM.data[3]
        m = np.abs(rM) < w
        _data_panel(axs[2, 1], delta[m], rM[m], (cM.edges[0], cM.edges[-1]), (-w, w))
        _profile(axs[2, 1], delta, rM, cM.edges)
        axs[2, 1].stairs(cM.values + np.mean(rM[inlier(rM)]), cM.edges, **fit_style())
        axs[2, 1].set(title='MCP: lookup in delta', xlabel='clock phase delta [ns]', ylabel='residual after walk [ps]')
    w2 = 4 * sig(res['M-X'])
    axs[2, 2].hist(res['M-X'], bins=100, range=(-w2, w2), histtype='step', color='#257de0', lw=1.5,
                   label=f'σ_eff = {sig(res["M-X"]):.1f} ps')
    axs[2, 2].legend(fontsize=8)
    axs[2, 2].set(title='M - (L+R)/2, k-fold corrected', xlabel='ps')
    fig.suptitle(f'{a.label} th {a.threshold}, {name} vs MCP ({len(ev["entry"])} MCP events). Fits on all the events; '
                 'viridis: events (log z), white dots: trimmed mean, red: fit', y=0.995)
    if q:
        plot_q(axs[3], *q)
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def plot_q(axs, cQ, before, after):
    """Method A residual of one sample: walk vs eL/eR, lookup vs mean phase, tL - tR before / after (k-fold)."""
    from triangulation import _data_panel, _profile, fit_style
    sig = mt.sigma_eff
    w2 = 4 * sig(before)
    for v, col, lab in ((before, '#257de0', 'L, R corrected'), (after, '#d62728', '+ residual correction')):
        axs[2].hist(v, bins=100, range=(-w2, w2), histtype='step', color=col, lw=1.5,
                    label=f'{lab}: σ_eff/2 = {sig(v) / 2:.1f} ps')
    axs[2].legend(fontsize=8)
    axs[2].set(title='tL - tR, k-fold', xlabel='ps')
    x, yQ, ph, rQ = cQ.data
    xr = tuple(np.percentile(x, [0.5, 99.5]))
    _profile(axs[0], x, yQ, _data_panel(axs[0], x, yQ, xr))
    g = np.linspace(*xr, 200)
    axs[0].plot(g, cQ.poly(np.clip(g, *cQ.erange)), **fit_style())
    axs[0].set(title='Method A residual: walk pol3', xlabel='eL / eR', ylabel='xL - xR [ps]')
    _data_panel(axs[1], ph, rQ, (cQ.edges[0], cQ.edges[-1]))
    _profile(axs[1], ph, rQ, cQ.edges)
    axs[1].stairs(cQ.values + np.mean(rQ[inlier(rQ)]), cQ.edges, **fit_style())
    axs[1].set(title='Method A residual: lookup', xlabel='mean phase (qT1L + qT1R)/2 [cycles]', ylabel='residual after walk [ps]')


def main():
    p = mt.parser(__doc__)
    p.add_argument('--side', required=True, choices=['dut', 'ref'])
    p.add_argument('--walk-degree', type=int, default=1, choices=[1, 2, 3])
    p.add_argument('--phase-bins', type=int, default=12, help='lookup bins in qT1 (and in the mean phase for Method A)')
    p.add_argument('--min-bin', type=int, default=30, help='per (run, bin); below: the value of all the runs')
    p.add_argument('--mcp-walk', default='quad', choices=['quad', 'pol0', 'pol1', 'pol2', 'pol3'])
    p.add_argument('--mcp-phase-bins', type=int, default=5)
    p.add_argument('--n-iter', type=int, default=3, help='channel <-> MCP iterations')
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--min-events', type=int, default=500, help='MCP events per (DUT bar, REF bar) pair')
    a = p.parse_args()
    mcp = mt.load_mcp(a.npz, a.label, a.mcp_name)
    for (bar, ref), (ev, sig, nlow) in sorted(collect(a, mcp).items()):
        name = f'DUT bar {bar} (REF{ref})' if a.side == 'dut' else f'REF{ref} (DUT bar {bar})'
        keep = drop_outliers(ev, a)
        ev = mt.take(ev, keep)
        if len(ev['entry']) < a.min_events:
            print(f'  {name}: {len(ev["entry"])} MCP events, skipped')
            continue
        fold = ev['entry'] % a.folds
        cs = {'all': fit(ev, a), **{f'fold{f}': fit(mt.take(ev, fold != f), a) for f in range(a.folds)}}
        res = kfold_residuals(ev, cs, a)
        flat = {f'{k}.{ch}': c for k, d in cs.items() for ch, c in d.items()}
        for k, c in cs.items():
            flat[f'{k}.Q'] = fit_q(ev if k == 'all' else mt.take(ev, fold != int(k[4:])), c, a)
        tq = tdiff_kfold(ev, flat, a)
        se = {k: mt.sigma_eff(v) for k, v in res.items()}
        A = [mt.sigma_eff(tq[0]) / 2, mt.sigma_eff(tq[1]) / 2]
        out = mt.vsmcp_path(a.out, a.label, a.threshold, a.side, bar, ref)
        out.parent.mkdir(parents=True, exist_ok=True)
        mt.save_calib(out, flat, label=a.label, vov=a.vov, threshold=a.threshold, side=a.side, bar=bar, ref=ref,
                      folds=a.folds, n_train=len(ev['entry']), n_outliers=int((~keep).sum()), n_low_channel=nlow,
                      runs=np.unique(ev['run']), chain_sig=sig, walk_degree=a.walk_degree, phase_bins=a.phase_bins,
                      min_bin=a.min_bin, mcp_walk=a.mcp_walk, sigma_eff_kfold=se, method_a_kfold=A)
        plot(ev, cs['all'], res, a, name, out.with_suffix('.png'), (flat['all.Q'], *tq))
        print(f'  {name}: {len(ev["entry"])} MCP events ({int((~keep).sum())} outliers dropped, {nlow} with a channel < {mt.MIN_PEAK_FRACTION} x peak), {len(np.unique(ev["run"]))} runs; '
              f'σ_eff k-fold: L-M {se["L-M"]:.1f}, R-M {se["R-M"]:.1f}, M-(L+R)/2 {se["M-X"]:.1f} ps; '
              f'σ_eff(tL - tR)/2 {A[0]:.1f} -> {A[1]:.1f} ps with the residual; MCP walk {mt.walk_params(cs["all"]["M"])}', flush=True)


def selfcheck():
    """Known walk + per-run phase on L and R, quadrature walk on the MCP, white noise: the fit must leave only the noise."""
    import types
    rng = np.random.default_rng(7)
    n = 60000
    run = rng.choice([1, 2], n)
    eL, eR, amp = rng.uniform(200, 600, n), rng.uniform(200, 600, n), rng.uniform(150, 3000, n)
    delta = rng.uniform(0, 6.25, n)
    ph = lambda q: np.where(run == 1, 25 * np.sin(2 * np.pi * q), 15 * np.cos(2 * np.pi * q) + 30)
    T = rng.uniform(0, 1e5, n)                                        # true crossing time
    sL, sR, sM = 40., 40., 30.
    L0, R0 = T - 0.08 * eL + rng.normal(0, sL, n), T + 300 - 0.05 * eR + rng.normal(0, sR, n)
    qL, qR = L0 / 6250 % 1 + 0.5, R0 / 6250 % 1 + 0.5                # qT1 = fine time of the measured time, as in data
    ev = dict(entry=np.arange(n), run=run, eL=eL, eR=eR, qT1L=qL, qT1R=qR, amp=amp, delta=delta,
              L=L0 + ph(qL) - T, R=R0 + ph(qR) - T,                   # times relative to T, as load_events (to tL)
              M=145e3 + np.sqrt((60 / (amp / 100)) ** 2 + 10 ** 2) + rng.normal(0, sM, n))
    a = types.SimpleNamespace(side='dut', walk_degree=1, phase_bins=12, min_bin=30, mcp_walk='quad', mcp_phase_bins=5,
                              n_iter=3, folds=5)
    # tL - tR noise must not leak into the Method A lookup: its rms must stay that of the noise (checked below)
    fold = ev['entry'] % a.folds
    cs = {'all': fit(ev, a), **{f'fold{f}': fit(mt.take(ev, fold != f), a) for f in range(a.folds)}}
    se = {k: np.std(v) for k, v in kfold_residuals(ev, cs, a).items()}
    flat = {f'{k}.{ch}': c for k, d in cs.items() for ch, c in d.items()}
    flat.update({f'{k}.Q': fit_q(ev if k == 'all' else mt.take(ev, fold != int(k[4:])), c, a) for k, c in cs.items()})
    se['tDiff_Q'] = np.std(tdiff_kfold(ev, flat, a)[1])
    want = {'L-M': np.hypot(sL, sM), 'R-M': np.hypot(sR, sM), 'M-X': np.hypot(sM, np.hypot(sL, sR) / 2),
            'tDiff': np.hypot(sL, sR), 'tDiff_Q': np.hypot(sL, sR)}
    for k, v in want.items():
        assert abs(se[k] / v - 1) < 0.03, (k, se[k], v)
    print('calib_vs_mcp self-check OK: residual rms ' + ', '.join(f'{k} {se[k]:.1f} (noise {v:.1f})' for k, v in want.items()))


if __name__ == '__main__':
    import sys
    selfcheck() if sys.argv[1:] == ['--selfcheck'] else main()
