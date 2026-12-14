"""Shared pieces of the triangulation scripts: resolution metrics (RMS, effective sigma, Gaussian core), DUT<->REF
channel corrections fitted against each other (train, used by calib_dutref.py) and the plot helpers.

The two-REF-bar triangle (DUT tAve vs the tAve of two REF bars) that was here is removed: with the REF bars crossing the
DUT bars, two REF bars never see the same point of the DUT bar. Without the MCP: dutref_triangulation.py; with the MCP:
mcp_triangulation.py.
"""
import os

# Multi-threaded BLAS makes the many small fits slower (thread contention on lxplus).
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import norm

from corrections import ChannelCorrection, inlier

METRICS = ('rms', 'eff', 'core')
TDIFF_DEGREE = 3   # walk vs eL/eR of the Method A tDiff

# ----------------------------------------------------------------------------- metrics

def sigma_eff(x):
    """Half-width of the shortest interval that contains 68.27% of the values."""
    x = np.sort(x)
    n = len(x)
    k = int(np.ceil(0.6827 * n))
    if n < 10 or k >= n:
        return np.nan
    return 0.5 * np.min(x[k - 1:] - x[:n - k + 1])


def _trunc_factor(w):
    # Variance of a unit Gaussian truncated to +-w.
    return 1. - 2. * w * norm.pdf(w) / (2. * norm.cdf(w) - 1.)


def core_gauss(x, window=2.0, iters=50):
    """Self-consistent Gaussian core in mu +- window*sigma.

    The method iterates: mu = mean in the window, sigma^2 = variance in the window divided
    by the truncation factor, then the window is recentred. For Gaussian data it is
    equivalent to a Gaussian fit in +-window*sigma, but has no binning or fit-convergence
    issues. Returns (sigma, mu, lo, hi, n_in).
    """
    c = _trunc_factor(window)
    mu, s = np.median(x), sigma_eff(x)
    if not np.isfinite(s) or s <= 0:
        return np.nan, np.nan, np.nan, np.nan, 0
    for _ in range(iters):
        sel = np.abs(x - mu) < window * s
        if sel.sum() < 10:
            return np.nan, np.nan, np.nan, np.nan, int(sel.sum())
        mu_new, s_new = x[sel].mean(), np.sqrt(x[sel].var(ddof=1) / c)
        done = abs(s_new - s) < 1e-4 * s and abs(mu_new - mu) < 1e-4 * s
        mu, s = mu_new, s_new
        if done:
            break
    return s, mu, mu - window * s, mu + window * s, int((np.abs(x - mu) < window * s).sum())


def variance(x, metric, window):
    if metric == 'rms':
        return np.var(x, ddof=1)
    if metric == 'eff':
        return sigma_eff(x) ** 2
    return core_gauss(x, window)[0] ** 2


def binned_fit(x, lo, hi, nbins=40):
    """Binned chi2 Gaussian fit in [lo, hi] (cross-check of the core estimator)."""
    h, e = np.histogram(x, bins=nbins, range=(lo, hi))
    c = 0.5 * (e[1:] + e[:-1])
    if h.sum() < 20:
        return np.nan, np.nan
    f = lambda t, a, m, s: a * np.exp(-0.5 * ((t - m) / s) ** 2)
    try:
        p, cov = curve_fit(f, c, h, p0=[h.max(), np.average(c, weights=h), (hi - lo) / 4],
                           sigma=np.sqrt(np.maximum(h, 1)), absolute_sigma=True, maxfev=5000)
        return abs(p[2]), np.sqrt(cov[2, 2])
    except Exception:
        return np.nan, np.nan


def as_floats(s, idx):
    """Times relative to the DUT raw tL of the same event (int64 subtraction keeps ps precision)."""
    t0 = s['tL'][idx]
    return dict(L=np.zeros(len(idx)), R=(s['tR'][idx] - t0).astype(float),
                rL=(s['rtL'][idx] - t0).astype(float), rR=(s['rtR'][idx] - t0).astype(float),
                eL=s['eL'][idx].astype(float), eR=s['eR'][idx].astype(float),
                phL=s['phL'][idx].astype(float), phR=s['phR'][idx].astype(float),
                reL=s['reL'][idx].astype(float), reR=s['reR'][idx].astype(float),
                rphL=s['rphL'][idx].astype(float), rphR=s['rphR'][idx].astype(float))


def train(sets, degree, nbins, niter):
    """Fit all corrections. sets = {k: event dict from REF sample k}, each event with one REF."""
    C = lambda: ChannelCorrection(degree, nbins)
    zero = lambda e, ph: np.zeros(len(e))
    cL, cR = zero, zero
    ref = {k: [zero, zero] for k in sets}
    for _ in range(niter):
        # REF channels against the current corrected DUT average.
        for k, s in sets.items():
            T = 0.5 * (s['L'] - cL(s['eL'], s['phL']) + s['R'] - cR(s['eR'], s['phR']))
            ref[k] = [C().fit(s['reL'], s['rphL'], s['rL'] - T),
                      C().fit(s['reR'], s['rphR'], s['rR'] - T)]
        # DUT channels against the corrected REF average (per-sample offset removed).
        yL, yR, e_l, e_r, p_l, p_r = [], [], [], [], [], []
        for k, s in sets.items():
            Rk = 0.5 * (s['rL'] - ref[k][0](s['reL'], s['rphL']) + s['rR'] - ref[k][1](s['reR'], s['rphR']))
            a, b = s['L'] - Rk, s['R'] - Rk
            yL.append(a - np.median(a)); yR.append(b - np.median(b))
            e_l.append(s['eL']); e_r.append(s['eR']); p_l.append(s['phL']); p_r.append(s['phR'])
        cat = np.concatenate
        cL = C().fit(cat(e_l), cat(p_l), cat(yL))
        cR = C().fit(cat(e_r), cat(p_r), cat(yR))
    # Direct tDiff correction (the Method A scheme): pol3(eL/eR) + phase(mean phase), whatever the walk degree.
    allv = {key: np.concatenate([s[key] for s in sets.values()]) for key in ('L', 'R', 'eL', 'eR', 'phL', 'phR')}
    cQ = ChannelCorrection(TDIFF_DEGREE, nbins).fit(allv['eL'] / allv['eR'], 0.5 * (allv['phL'] + allv['phR']), allv['L'] - allv['R'])
    return dict(L=cL, R=cR, ref=ref, Q=cQ)


def sroot(v):
    """Signed square root: negative -> NaN. It is never clamped and never a sentinel value."""
    return np.sqrt(v) if np.isfinite(v) and v >= 0 else np.nan


def outliers(q):
    rows = {}
    for k, v in q.items():
        med, se = np.median(v), sigma_eff(v)
        rows[k] = dict(n=len(v), median=med, rms=np.std(v, ddof=1), sigma_eff=se,
                       n_gt_500ps=int(np.sum(np.abs(v - med) > 500)),
                       n_gt_5sigeff=int(np.sum(np.abs(v - med) > 5 * se)),
                       n_gt_1000ps=int(np.sum(np.abs(v - med) > 1000)))
    return rows


def _profile(ax, x, y, edges):
    """Trimmed mean (3 MAD, as in the fits) of y per x bin, with its error."""
    b = np.digitize(x, edges) - 1
    cen, m, err = [], [], []
    for i in range(len(edges) - 1):
        v = y[b == i]
        v = v[inlier(v)] if len(v) >= 20 else []
        if len(v) >= 20:
            cen.append(0.5 * (edges[i] + edges[i + 1])); m.append(v.mean()); err.append(v.std() / np.sqrt(len(v)))
    ax.errorbar(cen, m, err, fmt='o', ms=4, color='k', mfc='w', mec='k', mew=1, label='trimmed mean')


def fit_style(lw=2):
    """Red fit line with a white outline, readable on the dark end of viridis."""
    from matplotlib import patheffects as pe
    return dict(color='#d62728', lw=lw, path_effects=[pe.Stroke(linewidth=lw + 2, foreground='w'), pe.Normal()])


def _data_panel(ax, x, y, xr, yr=None):
    """2D histogram of the fit inputs (viridis, log z, with colorbar). Returns 16 profile bin edges along x."""
    from matplotlib.colors import LogNorm
    if yr is None:
        lo, hi = np.percentile(y, [1, 99])
        pad = 0.15 * (hi - lo)
        yr = (lo - pad, hi + pad)
    h = ax.hist2d(x, y, bins=(60, 60), range=(xr, yr), cmap='viridis', norm=LogNorm(), cmin=1)
    ax.figure.colorbar(h[3], ax=ax, pad=0.01, label='events')
    return np.linspace(*xr, 16)

