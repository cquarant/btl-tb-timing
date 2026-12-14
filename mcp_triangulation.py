#!/usr/bin/env python3
"""Step 4: triangulation DUT - REF - MCP: time resolution of the DUT bar, of the REF bar and of the MCP from the same events.

The calibrations are inputs, made by separate steps (run_pipeline.py chains them):
  selection    preliminary_selection.py  -> <npz>/<label>/refNN/barBB_VovV_thTT.npz   (DUT + one REF bar)
  MCP          mcp_reco.py               -> <npz>/<label>/mcp/mcp_hits.npz            (MCP time, TOFHIR frame)
  calibration  calib_vs_mcp.py           -> DUT and REF corrections vs the MCP, k-fold on the MCP events (--scheme mcp)
               calib_dutref.py           -> or DUT vs REF, from the events without MCP (--scheme dutref,
                                            results in triangulation_dutref/)
               calib_mcp.py              -> MCP correction of every label
This script:
  join         load_events()             : DUT/REF sample + MCP, on the reco chain 'entry'
  MCP          --mcp-calib LABEL         : MCP correction of LABEL (k-fold if LABEL is the analysed label)
  resolution   derive()                  : metrics of triangulation.py (RMS, sigma_eff, Gaussian core)
  triangulation                          : D = DUT tAve, R = REF tAve, M = MCP, assumed mutually uncorrelated:
        sigma_D^2 = [V(D-R) + V(D-M) - V(R-M)]/2,  sigma_R^2 = [V(D-R) + V(R-M) - V(D-M)]/2,
        sigma_M^2 = [V(D-M) + V(R-M) - V(D-R)]/2
      + channel decomposition with the MCP as reference (sigma_L, sigma_Rch, rho(tL,tR) of DUT and REF)
      + Method A, sigma(tL-tR)/2, on the same events.
Unlike the two-REF triangulation the MCP is on a different readout (digitizer), so ASIC common mode of the
DUT/REF channels does not cancel in D-M and R-M; it only enters D-R.

Uncertainties: event bootstrap with all the calibrations fixed.
Cross-check: same tables with the MCP calibration of the analysed label (k-fold) instead of --mcp-calib.

    python3 mcp_triangulation.py --label G73_Vov2.00 --vov 2 --threshold 20 --mcp-calib G72_Vov3.00
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
from scipy.stats import norm

import tri_io
import mcp_reco
from corrections import ChannelCorrection, inlier, from_dict
import triangulation
from triangulation import (METRICS, sigma_eff, core_gauss, variance, binned_fit, sroot, outliers,
                           _profile, _data_panel, fit_style)

OUT = tri_io.WWW   # <OUT>/<label>/thTT/{calib_dutref,calib_mcp,triangulation}
MIN_AMP = 100.   # good-pulse amplitude threshold of mcp_reco.py (--min-amp) [ADC]

# ----------------------------------------------------------------------------- join

def mcp_path(npz, run, name='mcp_hits.npz'):
    return Path(npz) / str(run) / 'mcp' / name


def load_mcp(npz, run, name='mcp_hits.npz'):
    with np.load(mcp_path(npz, run, name)) as d:
        return {k: d[k] for k in d.files}


def load_events(npz, run, ref, bar, vov, th, mcp, t192_window=3000.):
    """DUT/REF sample of one REF bar joined with the MCP table on 'entry'. Times as float ps relative to the
    DUT raw tL (int64 differences first). Returns (MCP events: pulse selection, in-time trigger; training events:
    the rest of the sample, in the triangulation.as_floats format; info). mcp=None: all events are training events."""
    s = tri_io.load_sample(npz, run, ref, bar, vov, th)
    sig = str(s['chain_sig']) if 'chain_sig' in s else None
    if mcp is None:
        return None, triangulation.as_floats(s, np.arange(len(s['entry']))), \
            dict(n_sample=len(s['entry']), n_with_mcp=0, n_train=len(s['entry']), chain_sig=sig)
    if 'chain_sig' in mcp and sig is not None and str(mcp['chain_sig']) != sig:
        raise RuntimeError(f'{npz}/{run}: selection and MCP table come from different reco chains, rerun both')
    pos = np.searchsorted(mcp['entry'], s['entry'])
    pos = np.clip(pos, 0, len(mcp['entry']) - 1)
    m = (mcp['entry'][pos] == s['entry']) & mcp['good'][pos]
    i, p = np.nonzero(m)[0], pos[m]
    t0 = s['tL'][i]
    ev = dict(entry=s['entry'][i], L=np.zeros(len(i)), R=(s['tR'][i] - t0).astype(float),
              rL=(s['rtL'][i] - t0).astype(float), rR=(s['rtR'][i] - t0).astype(float),
              M=(mcp['t192'][p] - t0).astype(float) + mcp['t_mcp_minus_t192'][p],
              t192=(mcp['t192'][p] - t0).astype(float),
              amp=mcp['amp'][p].astype(float), delta=mcp['delta'][p].astype(float),
              eL=s['eL'][i].astype(float), eR=s['eR'][i].astype(float),
              phL=s['phL'][i].astype(float), phR=s['phR'][i].astype(float),
              reL=s['reL'][i].astype(float), reR=s['reR'][i].astype(float),
              rphL=s['rphL'][i].astype(float), rphR=s['rphR'][i].astype(float))
    for k in ('run', 'qT1L', 'qT1R', 'rqT1L', 'rqT1R', 'tacL', 'tacR', 'rtacL', 'rtacR'):   # v2 npz only
        if k in s:
            ev[k] = s[k][i] if k in ('run',) or k.startswith(('tac', 'rtac')) else s[k][i].astype(float)
    intime = trigger_in_time(ev, npz, run, t192_window)
    ev = take(ev, intime)
    balanced = channels_above_peak_fraction(ev)
    ev = take(ev, balanced)
    rest = np.ones(len(s['entry']), bool)
    rest[i[intime]] = False
    tr = triangulation.as_floats(s, np.nonzero(rest)[0])
    info = dict(n_sample=len(s['entry']), n_with_mcp=len(ev['L']), n_out_of_time=int((~intime).sum()), n_low_channel=int((~balanced).sum()),
                n_train=int(rest.sum()), chain_sig=sig, dut_ch=s['dut_ch'].tolist(), ref_ch=s['ref_ch'].tolist())
    return ev, tr, info


MIN_PEAK_FRACTION = 0.8   # shortcut: fixed, chosen on R4306 (below it t - M is 80-200 ps off); a CLI option if groups need another


def energy_peak(e):
    """Peak of an energy distribution: maximum of the histogram (60 bins in the 1-75 % range, 5-bin running mean). The
    Landau peak is below the median; the range stops at 75 % so that a pile-up at saturation (G74, attGain 1) is not taken."""
    lo, hi = np.percentile(e, [1, 75])
    h, ed = np.histogram(e, 60, (lo, hi))
    i = np.argmax(np.convolve(h, np.ones(5) / 5, 'same'))
    return 0.5 * (ed[i] + ed[i + 1])


def channels_above_peak_fraction(ev, frac=MIN_PEAK_FRACTION):
    """Events with every DUT and REF channel above frac x the peak of that channel (in these events). Removes the events
    that pass the combined-energy cut with one channel far below the bulk (tail with a biased, wide t - M)."""
    keep = np.ones(len(ev['eL']), bool)
    if len(keep) < 100:
        return keep
    for k in ('eL', 'eR', 'reL', 'reR'):
        keep &= ev[k] > frac * energy_peak(ev[k])
    return keep


def trigger_in_time(ev, npz, run, window_ps):
    """The ch192 trigger of the particle that hit the DUT sits at a fixed delay from the DUT hit (~146 ns).
    Triggers from another particle, grouped into the same event by the wide window, are off-peak: rejected.
    If most events are off-peak, the selection npz and mcp_hits.npz come from different reco versions."""
    if len(ev['t192']) == 0:
        return np.zeros(0, bool)
    d = ev['t192'] - np.median(ev['t192'])
    ok = np.abs(d) < window_ps
    if len(d) >= 20 and ok.mean() < 0.5:
        raise RuntimeError(f'MCP join failed for {npz}/{run}: t192 - tL is not peaked (median '
                           f'{np.median(ev["t192"]) / 1e3:.1f} ns). Were preliminary_selection.py and mcp_reco.py '
                           'run on the same reco files?')
    return ok

# ----------------------------------------------------------------------------- calibration

def take(ev, idx):
    return {k: v[idx] for k, v in ev.items()}


def train_dut_ref(tr, ref, a):
    """DUT and REF channel corrections + Method A tDiff correction, with triangulation.train on the training
    events (DUT vs REF, iterated). Returned with the keys used by evaluate()."""
    c = triangulation.train({ref: tr}, a.walk_degree, a.phase_bins, a.n_iter)
    return dict(L=c['L'], R=c['R'], rL=c['ref'][ref][0], rR=c['ref'][ref][1], Q=c['Q'])


def mcp_channel(walk, nbins):
    """MCP channel type (quadrature-sum walk) or, for comparisons, a polN as for the bars."""
    return ChannelCorrection(None, nbins, 'mcp') if walk == 'quad' else ChannelCorrection(int(walk[3:]), nbins)


def dutref_path(a, bar, ref):
    return Path(a.out) / a.label / f'th{a.threshold:02d}' / 'calib_dutref' / f'bar{bar:02d}_ref{ref:02d}.json'


def mcpcal_path(out, label, th):
    return Path(out) / label / f'th{th:02d}' / 'calib_mcp' / 'mcp.json'


def vsmcp_path(out, label, th, side, bar, ref):
    """calib_vs_mcp.py output of the (DUT bar, REF bar) pair: side 'dut' (DUT channels) or 'ref' (REF channels)."""
    name = f'bar{bar:02d}_ref{ref:02d}' if side == 'dut' else f'ref{ref:02d}_bar{bar:02d}'
    return Path(out) / label / f'th{th:02d}' / f'calib_{side}_mcp' / f'{name}.json'


def save_calib(path, channels, **meta):
    tri_io.write_json(path, dict(meta=meta, channels={k: c.to_dict() for k, c in channels.items()}))


def load_calib(path):
    d = json.loads(Path(path).read_text())
    return {k: from_dict(c) for k, c in d['channels'].items()}, d['meta']


def check_chain(meta, info, path):
    """The calibration must come from the same selection: otherwise its training events may be in the triangle."""
    if meta['chain_sig'] != info['chain_sig']:
        raise RuntimeError(f'{path} was made from a different selection: rerun calib_dutref.py')


def mcp_correction(ev, cal, meta, label):
    """MCP correction per event: the fold fit that has not seen the event for the same label, else the full fit."""
    if meta['label'] != label:
        return cal['all'](ev['amp'], ev['delta'])
    fold, out = ev['entry'] % meta['folds'], np.empty(len(ev['entry']))
    for f in range(meta['folds']):
        out[fold == f] = cal[f'fold{f}'](ev['amp'][fold == f], ev['delta'][fold == f])
    return out


def evaluate_mcp_residual(ev, k):
    """M - (D+R)/2 before the MCP correction."""
    D, R = dut_ref(ev, k)
    return ev['M'] - 0.5 * (D + R)


def dut_ref(ev, k):
    """Corrected DUT and REF tAve."""
    return 0.5 * (ev['L'] - k['L'] + ev['R'] - k['R']), 0.5 * (ev['rL'] - k['rL'] + ev['rR'] - k['rR'])


def corrections_dutref(ev, c):
    """Per-event corrections (ps) of the calib_dutref.py calibration c: L, R, rL, rR and Q, the correction of the raw
    tL - tR (Method A)."""
    return dict(L=c['L'](ev['eL'], ev['phL']), R=c['R'](ev['eR'], ev['phR']),
                rL=c['rL'](ev['reL'], ev['rphL']), rR=c['rR'](ev['reR'], ev['rphR']),
                Q=c['Q'](ev['eL'] / ev['eR'], 0.5 * (ev['phL'] + ev['phR'])))


def qmean(qL, qR):
    """Mean clock phase of L and R [cycles], on the circle (L and R can be in different clock cycles). Not
    qT1L - qT1R: that is the fine time of tL - tR itself, a lookup in it would shrink tDiff artificially."""
    return qR + 0.5 * ((qL - qR + 0.5) % 1. - 0.5)


def corrections_vs_mcp(ev, dc, rc, folds, key=None):
    """Per-event corrections from calib_vs_mcp.py (dc: DUT side, rc: REF side of the pair). Each event takes the fold fit that has not
    seen it (fold = entry % folds); key ('all', 'foldN') forces one fit for all the events. Q = cL - cR + the Method A
    residual of the pair (vs eL/eR and qmean(qT1L, qT1R))."""
    k = {n: np.empty(len(ev['entry'])) for n in ('L', 'R', 'rL', 'rR', 'Q')}
    fold = ev['entry'] % folds
    for f in (range(folds) if key is None else [None]):
        m = np.ones(len(fold), bool) if f is None else fold == f
        kk = key or f'fold{f}'
        e = take(ev, m)
        k['L'][m] = dc[f'{kk}.L'](e['eL'], e['qT1L'], e['run'])
        k['R'][m] = dc[f'{kk}.R'](e['eR'], e['qT1R'], e['run'])
        k['rL'][m] = rc[f'{kk}.L'](e['reL'], e['rqT1L'], e['run'])
        k['rR'][m] = rc[f'{kk}.R'](e['reR'], e['rqT1R'], e['run'])
        k['Q'][m] = k['L'][m] - k['R'][m] + dc[f'{kk}.Q'](e['eL'] / e['eR'], qmean(e['qT1L'], e['qT1R']))
    return k


def sample_corrections(a, bar, ref, mcp):
    """(MCP events, their per-event corrections, calibration meta, info) of one sample with the --scheme calibrations,
    or a string saying why the sample is skipped."""
    if a.scheme == 'dutref':
        files = [dutref_path(a, bar, ref)]
    else:
        files = [vsmcp_path(a.out, a.label, a.threshold, side, bar, ref) for side in ('dut', 'ref')]
    if not all(f.is_file() for f in files):
        return f'no {a.scheme} calibration ({", ".join(f.name for f in files if not f.is_file())})'
    cal = [load_calib(f) for f in files]
    ev, _, info = load_events(a.npz, a.label, ref, bar, a.vov, a.threshold, mcp, 1e3 * a.t192_window)
    for (c, meta), f in zip(cal, files):
        check_chain(meta, info, f)
    if a.scheme == 'dutref':
        return ev, corrections_dutref(ev, cal[0][0]), cal[0][1], info
    return ev, corrections_vs_mcp(ev, cal[0][0], cal[1][0], cal[0][1]['folds']), cal[0][1], info


def evaluate(ev, k, mcorr):
    """k: per-event corrections (corrections_dutref or corrections_vs_mcp)."""
    xL, xR = ev['L'] - k['L'], ev['R'] - k['R']
    rl, rr = ev['rL'] - k['rL'], ev['rR'] - k['rR']
    M = ev['M'] - mcorr
    D, R = 0.5 * (xL + xR), 0.5 * (rl + rr)
    q = (ev['L'] - ev['R']) - k['Q']
    return {'D-R': D - R, 'D-M': D - M, 'R-M': R - M, 'L-M': xL - M, 'Rch-M': xR - M,
            'rL-M': rl - M, 'rR-M': rr - M, 'tDiff_matched': xL - xR, 'tDiff_direct': q, 'REF_tDiff': rl - rr}


# ----------------------------------------------------------------------------- resolution

SCALARS = ('sigma_D', 'sigma_R', 'sigma_M', 'sigma_L', 'sigma_Rch', 'rho_LR', 'A_direct', 'A_matched',
           'delta_direct', 'delta_matched', 'sigma_rL', 'sigma_rR', 'rho_REF', 'A_REF', 'var_D', 'var_R', 'var_M')


def derive(q, metric, window):
    V = {k: variance(v, metric, window) for k, v in q.items()}
    sD2 = 0.5 * (V['D-R'] + V['D-M'] - V['R-M'])
    sR2 = 0.5 * (V['D-R'] + V['R-M'] - V['D-M'])
    sM2 = 0.5 * (V['D-M'] + V['R-M'] - V['D-R'])
    r = dict(var_D=sD2, var_R=sR2, var_M=sM2, sigma_D=sroot(sD2), sigma_R=sroot(sR2), sigma_M=sroot(sM2))
    for tag, a_, b_, td in (('', 'L-M', 'Rch-M', 'tDiff_matched'), ('REF', 'rL-M', 'rR-M', 'REF_tDiff')):
        s1, s2 = V[a_] - sM2, V[b_] - sM2
        cov = 0.5 * (s1 + s2 - V[td])
        rho = cov / np.sqrt(s1 * s2) if s1 > 0 and s2 > 0 else np.nan
        if tag:
            r.update(sigma_rL=sroot(s1), sigma_rR=sroot(s2), rho_REF=rho, A_REF=sroot(V[td] / 4))
        else:
            r.update(sigma_L=sroot(s1), sigma_Rch=sroot(s2), cov_LR=cov, rho_LR=rho)
    r['A_direct'], r['A_matched'] = sroot(V['tDiff_direct'] / 4), sroot(V['tDiff_matched'] / 4)
    r['delta_direct'] = r['sigma_D'] - r['A_direct']
    r['delta_matched'] = r['sigma_D'] - r['A_matched']
    r['negative_variance_flags'] = [k for k in ('var_D', 'var_R', 'var_M') if not (np.isfinite(r[k]) and r[k] >= 0)]
    r['variances_ps2'] = V
    return r


def all_metrics(q, window):
    return {m: derive(q, m, window) for m in METRICS}


def summarize(nominal, boots):
    out = {}
    for m in METRICS:
        out[m] = {}
        for k in SCALARS:
            v = np.array([b[m][k] for b in boots], float)
            fin = v[np.isfinite(v)]
            e = dict(value=nominal[m][k], err=np.std(fin, ddof=1) if len(fin) > 2 else np.nan,
                     p16=np.percentile(fin, 16) if len(fin) else np.nan,
                     p84=np.percentile(fin, 84) if len(fin) else np.nan,
                     nonfinite_fraction=1 - len(fin) / max(len(v), 1))
            if k.startswith('delta'):
                e['z'] = e['value'] / e['err'] if e['err'] > 0 else np.nan
            out[m][k] = e
    return out


def bootstrap(q, a, rng):
    n = len(q['D-R'])
    return [all_metrics(take(q, rng.integers(0, n, n)), a.core_window) for _ in range(a.bootstrap)]

# ----------------------------------------------------------------------------- plots

def plot_residuals(q, window, path, logy=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys = ['D-R', 'D-M', 'R-M', 'L-M', 'Rch-M', 'rL-M', 'rR-M', 'tDiff_matched', 'tDiff_direct']
    fig, axs = plt.subplots(3, 3, figsize=(15, 12))
    for ax, k in zip(axs.flat, keys):
        v = q[k]
        s, mu, lo, hi, nin = core_gauss(v, window)
        se, med = sigma_eff(v), np.median(v)
        span = max(6 * se, 300)
        rng = (med - span, med + span)
        _, e, _ = ax.hist(v, bins=60, range=rng, histtype='stepfilled', color='#9ecae1', ec='#3182bd')
        t = np.linspace(*rng, 400)
        ax.plot(t, nin / (norm.cdf(window) - norm.cdf(-window)) * (e[1] - e[0]) * norm.pdf(t, mu, s), color='#d62728', lw=1.5)
        ax.axvspan(lo, hi, color='#d62728', alpha=0.07)
        bf, bfe = binned_fit(v, lo, hi)
        ax.set_title(k)
        ax.text(0.02, 0.97, f'N={len(v)} (outside: {int(np.sum((v < rng[0]) | (v > rng[1])))})\n'
                f'RMS={np.std(v, ddof=1):.1f}\nσ_eff={se:.1f}\nσ_core={s:.1f}\nbinned fit={bf:.1f}±{bfe:.1f} ps',
                transform=ax.transAxes, va='top', fontsize=8.5, family='monospace')
        ax.set_xlabel('ps')
        if logy:
            ax.set_yscale('log')
    fig.suptitle('D = DUT tAve, R = REF tAve, M = MCP (corrected). Red: Gaussian core')
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_bootstrap(nominal, boots, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys = ['sigma_D', 'sigma_R', 'sigma_M', 'A_direct', 'A_matched', 'delta_direct',
            'sigma_L', 'sigma_Rch', 'rho_LR', 'sigma_rL', 'sigma_rR', 'rho_REF']
    colors = dict(rms='#7f7f7f', eff='#1f77b4', core='#d62728')
    fig, axs = plt.subplots(3, 4, figsize=(18, 11))
    for ax, k in zip(axs.flat, keys):
        for m in METRICS:
            v = np.array([b[m][k] for b in boots], float)
            v = v[np.isfinite(v)]
            if len(v) > 2:
                ax.hist(v, bins=40, histtype='step', color=colors[m], lw=1.4, label=f'{m}: {nominal[m][k]:.3g}±{np.std(v, ddof=1):.2g}')
                ax.axvline(nominal[m][k], color=colors[m], ls='--', lw=0.8)
        ax.set_title(k); ax.legend(fontsize=7.5)
    fig.suptitle(f'Bootstrap ({len(boots)} replicates); dashed = nominal')
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_dutref(c, path, ref):
    """Fit inputs of the corrections (last pass): walk (top) and phase lookup (bottom)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    items = [('DUT L', c['L'], 'energy [ADC]', 't1fine'), ('DUT R', c['R'], 'energy [ADC]', 't1fine'),
             (f'REF{ref} L', c['rL'], 'energy [ADC]', 't1fine'), (f'REF{ref} R', c['rR'], 'energy [ADC]', 't1fine'),
             ('tDiff (Method A)', c['Q'], 'eL/eR', 'mean t1fine')]
    fig, axs = plt.subplots(2, len(items), figsize=(4 * len(items), 8.5))
    for j, (title, cc, xlab, phlab) in enumerate(items):
        e, yw, ph, r = cc.data
        xr = (np.percentile(e, 0.2), np.percentile(e, 99.8))
        _profile(axs[0, j], e, yw, _data_panel(axs[0, j], e, yw, xr))
        x = np.linspace(*xr, 200)
        axs[0, j].plot(x, cc.poly(np.clip(x, *cc.erange)), **fit_style())
        axs[0, j].set(title=f'{title}: walk {cc.walk_name}', xlabel=xlab, ylabel='residual [ps]')
        if cc.nbins > 0:
            _data_panel(axs[1, j], ph, r, (cc.edges[0], cc.edges[-1]))
            _profile(axs[1, j], ph, r, cc.edges)
            axs[1, j].stairs(cc.values + np.mean(r[inlier(r)]), cc.edges, **fit_style())
            axs[1, j].set(title=f'{title}: phase', xlabel=phlab, ylabel='residual after walk [ps]')
    fig.suptitle('Corrections: fit inputs (viridis, log z), trimmed-mean profile (white dots), correction (red)')
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def walk_params(c):
    if c.kind != 'mcp':
        return c.walk_name
    return 'a={:.0f}, b={:.0f}, c={:.0f} ps'.format(*c.poly.p[1:])


def plot_mcp_calib(cs, amp, delta, raw, cor, path, title):
    """M - (D+R)/2 vs amplitude and clock phase, before and after the (k-fold) correction, with the fits."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    w = 4 * sigma_eff(raw)
    fig, ax = plt.subplots(2, 3, figsize=(19, 10))
    xa, ed = np.percentile(amp, [0.5, 99.5]), np.linspace(*np.percentile(delta, [0.5, 99.5]), 21)
    ea = np.unique(np.percentile(amp, np.linspace(0, 100, 21)))          # equal-population bins
    for i, (when, y) in enumerate((('before the MCP correction', raw), ('after (k-fold)', cor))):
        for j, (xl, x, e, xr) in enumerate((('amplitude [ADC]', amp, ea, xa), ('clock phase delta [ns]', delta, ed, (ed[0], ed[-1])))):
            m = np.abs(y) < w
            _data_panel(ax[i, j], x[m], y[m], xr, (-w, w))
            _profile(ax[i, j], x, y, e)
            ax[i, j].axhline(0, color='k', lw=0.6)
            ax[i, j].set(xlabel=xl, ylabel='M - (D+R)/2 - median [ps]', title=when)
        ax[i, 2].hist(y, bins=120, range=(-w, w), histtype='stepfilled', color='#9ecae1', ec='#3182bd')
        ax[i, 2].set(title=f'{when}: σ_eff = {sigma_eff(y):.1f} ps, N = {len(y)}', xlabel='M - (D+R)/2 - median [ps]')
    for k, c in cs.items():
        g = np.geomspace(*xa, 100)
        st = fit_style() if k == 'all' else dict(color='#d62728', lw=0.8, alpha=0.6)
        ax[0, 0].plot(g, c.poly(np.clip(g, *c.erange)), label=walk_params(c) if k == 'all' else None, **st)
        if c.nbins > 0:
            ax[0, 1].stairs(c.values, c.edges, baseline=None, **st)
    ax[0, 0].legend(fontsize=8)
    fig.suptitle(f'MCP calibration, {title}. Viridis: events (log z), white dots: trimmed mean, red: fits (thick: all events, thin: folds)')
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)

# ----------------------------------------------------------------------------- driver

def fmt(e, d=1):
    v, s = e['value'], e['err']
    if not np.isfinite(v):
        return 'NaN'
    return f'{v:.{d}f} ± {s:.{d}f}' if np.isfinite(s) else f'{v:.{d}f}'


ROWS = [('σ_D, DUT tAve (triangle)', 'sigma_D', 1), ('σ_R, REF tAve (triangle)', 'sigma_R', 1),
        ('σ_M, MCP (triangle)', 'sigma_M', 1), ('σ(tDiff)/2 DUT, direct corr. (Method A)', 'A_direct', 1),
        ('σ(tDiff)/2 DUT, matched corr.', 'A_matched', 1), ('σ_D − A_direct', 'delta_direct', 1),
        ('σ_D − A_matched', 'delta_matched', 1), ('σ_L (DUT)', 'sigma_L', 1), ('σ_R (DUT channel)', 'sigma_Rch', 1),
        ('ρ(tL,tR) DUT', 'rho_LR', 3), ('σ_L (REF)', 'sigma_rL', 1), ('σ_R (REF channel)', 'sigma_rR', 1),
        ('ρ(tL,tR) REF', 'rho_REF', 3), ('σ(tDiff)/2 REF', 'A_REF', 1)]


def write_markdown(r, path):
    n = r['n_events']
    lines = [f"# {r['label']}, Vov {r['vov']:g}, th {r['threshold']}, DUT bar {r['bar']}, REF{r['ref']} + MCP", '',
             f"Events: {n} with an unsaturated, in-time MCP pulse (DUT-REF sample {r['n_sample']}). DUT/REF corrections: "
             + (f"{r['n_train']} events without MCP of the same label" if r['settings']['scheme'] == 'dutref' else
                f"vs the MCP on the MCP events of the label ({r['n_train']} for the DUT bar), k-fold")
             + f". MCP correction: {r['mcp_calib']}"
             f"{' (k-fold)' if r['mcp_calib'] == r['label'] else ''}. Bootstrap {r['settings']['bootstrap']}, calibrations fixed. Values in ps.", '']
    for title, block in ((f"Nominal: MCP calibration of {r['mcp_calib']}", 'nominal'), (f"Cross-check: MCP calibration of {r['label']} (k-fold)", 'own_mcp')):
        if block not in r:
            continue
        lines += [f'## {title}', '', '| quantity | RMS | σ_eff | Gaussian core |', '|---|---|---|---|']
        for name, key, d in ROWS:
            lines.append(f'| {name} | ' + ' | '.join(fmt(r[block][m][key], d) for m in METRICS) + ' |')
        lines.append('')
    lines += ['## Outliers (relative to median)', '', '| quantity | N | RMS | σ_eff | >500 ps | >1000 ps | >5σ_eff |',
              '|---|---|---|---|---|---|---|']
    for k, o in r['outliers'].items():
        lines.append(f"| {k} | {o['n']} | {o['rms']:.1f} | {o['sigma_eff']:.1f} | {o['n_gt_500ps']} | {o['n_gt_1000ps']} | {o['n_gt_5sigeff']} |")
    Path(path).write_text('\n'.join(lines) + '\n')


def analyze(a, bar, ref, ev, k, dr_meta, info, mcal, own, outdir):
    """mcal, own: (corrections, meta) of the MCP calibration to apply and of the one of this label (None if missing)."""
    t0 = time.time()
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    q = evaluate(ev, k, mcp_correction(ev, *mcal, a.label))
    if a.outlier_cut > 0:
        keep = np.ones(len(ev['L']), bool)
        for n in ('D-R', 'D-M', 'R-M'):
            keep &= np.abs(q[n] - np.median(q[n])) < a.outlier_cut * sigma_eff(q[n])
        ev, q, k = take(ev, keep), take(q, keep), take(k, keep)
    nominal = all_metrics(q, a.core_window)
    boots = bootstrap(q, a, rng)
    r = dict(label=a.label, vov=a.vov, threshold=a.threshold, bar=bar, ref=ref, n_events=len(ev['L']), n_sample=info['n_sample'],
             n_train=dr_meta['n_train'], mcp_calib=mcal[1]['label'], dut_ch=info['dut_ch'], ref_ch=info['ref_ch'], settings=vars(a),
             nominal=summarize(nominal, boots), outliers=outliers(q),
             variances_ps2={m: nominal[m]['variances_ps2'] for m in METRICS},
             negative_variance_flags={m: nominal[m]['negative_variance_flags'] for m in METRICS})
    if own is not None:
        # same random resampling as the nominal, so the errors (and the differences) are comparable
        qo = evaluate(ev, k, mcp_correction(ev, *own, a.label))
        r['own_mcp'] = summarize(all_metrics(qo, a.core_window), bootstrap(qo, a, np.random.default_rng(a.seed)))
    plot_residuals(q, a.core_window, outdir / 'residuals.png')
    plot_residuals(q, a.core_window, outdir / 'residuals_logy.png', logy=True)
    if boots:
        plot_bootstrap(nominal, boots, outdir / 'bootstrap.png')
    r['runtime_s'] = time.time() - t0
    tri_io.write_json(outdir / 'results.json', r)
    write_markdown(r, outdir / 'summary.md')
    e = r['nominal']['eff']
    print(f"  bar {bar} REF{ref}: N={r['n_events']}  σ_eff: σ_D={fmt(e['sigma_D'])}  σ_R={fmt(e['sigma_R'])}  "
          f"σ_M={fmt(e['sigma_M'])}  A_direct={fmt(e['A_direct'])}  ({r['runtime_s']:.0f} s)", flush=True)
    return r


def parser(doc):
    """Options shared by calib_dutref.py, calib_mcp.py and this script."""
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--label', required=True, help='run or label of preliminary_selection.py / mcp_reco.py')
    p.add_argument('--threshold', type=int, default=10)
    p.add_argument('--vov', type=float, default=3.0)
    p.add_argument('--bars', type=int, nargs='+', default=[10, 11, 12, 13, 14], help='DUT bars (the MCP covers ~10-14)')
    p.add_argument('--refs', type=int, nargs='+', default=None, help='REF bars (default: all the available ones)')
    p.add_argument('--t192-window', type=float, default=3., help='trigger timing cut: |t192 - tL - peak| < N ns')
    p.add_argument('--npz', default=mcp_reco.NPZ, help='folder with the selection npz and <label>/mcp/mcp_hits.npz')
    p.add_argument('--mcp-name', default='mcp_hits.npz', help='MCP table in <npz>/<label>/mcp/ (mcp_reco.py --name)')
    p.add_argument('--out', default=OUT)
    p.add_argument('--scheme', default='mcp', choices=['mcp', 'dutref'],
                   help="DUT/REF time calibrations: 'mcp' = calib_vs_mcp.py (vs the MCP, k-fold on the MCP events), "
                        "'dutref' = calib_dutref.py (DUT vs REF, events without MCP)")
    return p


def ref_list(a, bar):
    have = tri_io.available_refs(a.npz, a.label, bar, a.vov, a.threshold)
    return [r for r in have if a.refs is None or r in a.refs]


def main():
    p = parser(__doc__)
    p.add_argument('--mcp-calib', default=None, metavar='LABEL', help='label of the MCP calibration to apply (default: --label)')
    p.add_argument('--mcp-calib-threshold', type=int, default=None, help='its threshold (default: --threshold)')
    p.add_argument('--mcp-min-amp', type=float, default=MIN_AMP, metavar='ADC', help='extra MCP amplitude cut')
    p.add_argument('--bootstrap', type=int, default=200)
    p.add_argument('--core-window', type=float, default=2.0)
    p.add_argument('--outlier-cut', type=float, default=0., help='drop events beyond N sigma_eff in D-R, D-M or R-M')
    p.add_argument('--min-events', type=int, default=100)
    p.add_argument('--seed', type=int, default=20261128)
    a = p.parse_args()
    if a.mcp_min_amp < MIN_AMP:
        p.error(f'--mcp-min-amp cannot be below {MIN_AMP:g} ADC (no MCP time is reconstructed there)')
    mcal = load_calib(mcpcal_path(a.out, a.mcp_calib or a.label, a.mcp_calib_threshold or a.threshold))
    fown = mcpcal_path(a.out, a.label, a.threshold)
    own = load_calib(fown) if fown.is_file() else None
    mcp = load_mcp(a.npz, a.label, a.mcp_name)
    tag = (f'_amp{a.mcp_min_amp:g}' if a.mcp_min_amp > MIN_AMP else '') + ('_dutref' if a.scheme == 'dutref' else '')
    base = Path(a.out) / a.label / f'th{a.threshold:02d}' / f'triangulation{tag}'
    rows = []
    print(f'=== {a.label}, th {a.threshold}: MCP calibration of {mcal[1]["label"]}')
    for bar in a.bars:
        for ref in ref_list(a, bar):
            s = sample_corrections(a, bar, ref, mcp)
            if isinstance(s, str):
                print(f'  bar {bar} REF{ref}: {s}, skipped')
                continue
            ev, k, meta, info = s
            keep = ev['amp'] > a.mcp_min_amp
            ev, k = take(ev, keep), take(k, keep)
            if len(ev['L']) < a.min_events:
                print(f'  bar {bar} REF{ref}: {len(ev["L"])} MCP events, skipped')
                continue
            r = analyze(a, bar, ref, ev, k, meta, info, mcal, own, base / f'bar{bar:02d}_ref{ref:02d}')
            for block in ('nominal', 'own_mcp'):
                for m in METRICS if block in r else ():
                    e = r[block][m]
                    rows.append(dict(label=a.label, vov=a.vov, th=a.threshold, mcp_calib=mcal[1]['label'] if block == 'nominal' else a.label,
                                     block=block, bar=bar, ref=ref, metric=m, n=r['n_events'],
                                     **{k: e[k]['value'] for k in SCALARS}, **{f'{k}_err': e[k]['err'] for k in SCALARS}))
    if not rows:
        raise SystemExit('[ERROR] no sample analysed')
    with open(base / 'summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'Summary table: {base / "summary.csv"}')


if __name__ == '__main__':
    main()
