"""Per-channel time corrections: time walk polN(energy) plus a binned phase lookup, with robust fits.

Usage:
    c = ChannelCorrection(degree=1, nbins=10).fit(energy, phase, residual)
    corrected = time - c(energy, phase)
The fit is unbinned, with 3*MAD trimming; energies are clipped to the 0.5-99.5% range seen in the fit.

kind='mcp': the walk is QuadratureWalk(amplitude) instead of polN, and the events beyond 3*MAD of the median
residual (other particles, ns-us) are dropped before the fit: polN makes its first fit on all the events.
"""
import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import least_squares


def inlier(r, k=3.0):
    """|r - median| < k * MAD (Gaussian-scaled)."""
    med = np.median(r)
    mad = 1.4826 * np.median(np.abs(r - med))
    return np.abs(r - med) < k * max(mad, 1e-6)


def robust_poly(x, y, deg, iters=3):
    """Polynomial fit of y(x), refitted after dropping the 3*MAD outliers."""
    m = np.ones(len(x), bool)
    for _ in range(iters):
        p = Polynomial.fit(x[m], y[m], deg)
        m = inlier(y - p(x))
    return Polynomial.fit(x[m], y[m], deg)


class QuadratureWalk:
    """t0 + sqrt((a/A)^2 + (b/sqrt(A))^2 + c^2) with A = amplitude/100 ADC, a, b, c >= 0 in ps. t0 is the fixed
    delay of the channel. c and t0 are strongly correlated: only their combination is well determined."""

    def __init__(self, x, y, iters=3):
        m = inlier(y)
        self.p = np.array([np.median(y[m]) - 10, 10., 10., 10.])
        for _ in range(iters):
            self.p = least_squares(lambda p: self._f(p, x[m]) - y[m], self.p,
                                   bounds=([-np.inf, 0, 0, 0], np.inf), x_scale=10.).x
            m = inlier(y - self(x))

    @staticmethod
    def _f(p, x):
        A = x / 100.
        return p[0] + np.sqrt((p[1] / A) ** 2 + p[2] ** 2 / A + p[3] ** 2)

    def __call__(self, x):
        return self._f(self.p, x)


class ChannelCorrection:
    """walk(energy) as polN (QuadratureWalk if kind='mcp'), plus a binned phase lookup. Fitted with robust trimming."""

    def __init__(self, degree, nbins, kind='bar'):
        self.degree, self.nbins, self.kind = degree, nbins, kind
        self.walk_name = 'quadrature sum' if kind == 'mcp' else f'pol{degree}'
        self.poly = None
        self.erange = (-np.inf, np.inf)
        self.edges, self.values, self.empty_bins = None, None, 0

    def fit(self, e, ph, y, passes=2):
        self.erange = tuple(np.percentile(e, [0.5, 99.5]))
        pc = np.zeros_like(y)
        for _ in range(passes):
            self.poly = QuadratureWalk(e, y - pc) if self.kind == 'mcp' else robust_poly(e, y - pc, self.degree)
            r = y - self.poly(np.clip(e, *self.erange))
            self.data = (e, y - pc, ph, r)  # fit inputs of the last pass, for plotting
            pc = self._fit_phase(ph, r)
        return self

    def _fit_phase(self, ph, r):
        if self.nbins <= 0:
            return np.zeros_like(r)
        self.edges = np.linspace(*np.percentile(ph, [0.5, 99.5]), self.nbins + 1)
        b = self._bin(ph)
        keep = inlier(r)
        vals = np.zeros(self.nbins)
        self.empty_bins = 0
        for i in range(self.nbins):
            m = (b == i) & keep
            if m.sum() >= 20:
                vals[i] = r[m].mean()
            else:
                vals[i] = np.nan
                self.empty_bins += 1
        ok = np.isfinite(vals)
        # Bins with too few events get the mean value, i.e. no extra correction (no legacy empty-bin shift).
        vals[~ok] = np.average(vals[ok]) if ok.any() else 0.
        self.values = vals - vals.mean()
        return self.values[b]

    def to_dict(self):
        """Parameters of the fitted correction, for JSON (the fit inputs are not kept)."""
        walk = list(self.poly.p) if self.kind == 'mcp' else dict(coef=list(self.poly.coef), domain=list(self.poly.domain))
        return dict(kind=self.kind, degree=self.degree, nbins=self.nbins, walk=walk, erange=list(self.erange),
                    edges=None if self.edges is None else list(self.edges),
                    values=None if self.values is None else list(self.values))

    @classmethod
    def from_dict(cls, d):
        c = cls(d['degree'], d['nbins'], d['kind'])
        if c.kind == 'mcp':
            c.poly = QuadratureWalk.__new__(QuadratureWalk)
            c.poly.p = np.array(d['walk'])
        else:
            c.poly = Polynomial(d['walk']['coef'], domain=d['walk']['domain'])
        c.erange = tuple(d['erange'])
        if d['edges'] is not None:
            c.edges, c.values = np.array(d['edges']), np.array(d['values'])
        return c

    def _bin(self, ph):
        return np.clip(np.digitize(ph, self.edges) - 1, 0, self.nbins - 1)

    def __call__(self, e, ph):
        out = self.poly(np.clip(e, *self.erange))
        if self.nbins > 0:
            out = out + self.values[self._bin(ph)]
        return out


class RunPhaseCorrection:
    """walk polN(energy) common to all runs + phase lookup per run (the phase shape changes between runs). A bin with
    fewer than min_bin events in a run takes the value of the table of all runs. The tables keep the run offsets; only
    their event-weighted mean is removed (it is degenerate with the walk constant)."""

    def __init__(self, degree, nbins, min_bin=30):
        self.degree, self.nbins, self.min_bin = degree, nbins, min_bin
        self.walk_name = f'pol{degree}'

    def fit(self, e, ph, run, y, passes=3):
        self.erange = tuple(np.percentile(e, [0.5, 99.5]))
        self.edges = np.linspace(*np.percentile(ph, [0.5, 99.5]), self.nbins + 1)
        pc = np.zeros_like(y)
        for _ in range(passes):
            self.poly = robust_poly(e, y - pc, self.degree)
            r = y - self.poly(np.clip(e, *self.erange))
            self.data = (e, y - pc, ph, r, run)   # fit inputs of the last pass, for plotting
            keep, b = inlier(r), self._bin(ph)
            self.all = self._table(b[keep], r[keep], None)
            self.runs = {int(u): self._table(b[keep & (run == u)], r[keep & (run == u)], self.all) for u in np.unique(run)}
            pc = self._lookup(ph, run)
            off = pc.mean()
            self.all = self.all - off
            self.runs = {u: v - off for u, v in self.runs.items()}
            pc -= off
        return self

    def _table(self, b, r, fallback):
        n = np.bincount(b, minlength=self.nbins)
        s = np.bincount(b, r, minlength=self.nbins)
        v = np.where(n >= self.min_bin, s / np.maximum(n, 1), np.nan)
        if fallback is None:
            ok = np.isfinite(v)
            return np.where(ok, v, np.average(v[ok]) if ok.any() else 0.)
        return np.where(np.isfinite(v), v, fallback)

    def _bin(self, ph):
        return np.clip(np.digitize(ph, self.edges) - 1, 0, self.nbins - 1)

    def _lookup(self, ph, run):
        b, out = self._bin(ph), np.empty(len(ph))
        for u in np.unique(run):
            m = run == u
            out[m] = self.runs.get(int(u), self.all)[b[m]]
        return out

    def __call__(self, e, ph, run):
        return self.poly(np.clip(e, *self.erange)) + self._lookup(ph, run)

    def to_dict(self):
        return dict(kind='bar_run', degree=self.degree, nbins=self.nbins, min_bin=self.min_bin,
                    walk=dict(coef=list(self.poly.coef), domain=list(self.poly.domain)), erange=list(self.erange),
                    edges=list(self.edges), all=list(self.all), runs={str(u): list(v) for u, v in self.runs.items()})

    @classmethod
    def from_dict(cls, d):
        c = cls(d['degree'], d['nbins'], d['min_bin'])
        c.poly = Polynomial(d['walk']['coef'], domain=d['walk']['domain'])
        c.erange, c.edges, c.all = tuple(d['erange']), np.array(d['edges']), np.array(d['all'])
        c.runs = {int(u): np.array(v) for u, v in d['runs'].items()}
        return c


def from_dict(d):
    """ChannelCorrection or RunPhaseCorrection, from its to_dict()."""
    return (RunPhaseCorrection if d['kind'] == 'bar_run' else ChannelCorrection).from_dict(d)


if __name__ == '__main__':
    # Self-check: recover a known walk + phase shape from noisy data with outliers.
    rng = np.random.default_rng(1)
    e, ph = rng.uniform(100, 500, 20000), rng.uniform(0, 1000, 20000)
    truth = 2.0 * e + 30 * np.sin(ph / 1000 * 2 * np.pi)
    y = truth + rng.normal(0, 20, e.size)
    y[:200] += 5000
    c = ChannelCorrection(1, 10).fit(e, ph, y)
    res = (y - c(e, ph))[200:]
    import json
    back = ChannelCorrection.from_dict(json.loads(json.dumps(c.to_dict())))
    assert np.array_equal(back(e, ph), c(e, ph))
    assert abs(np.median(res)) < 5 and np.std(res) < 25, (np.median(res), np.std(res))
    # MCP channel: known quadrature walk with a 145 ns delay and ns-us outliers
    A = rng.uniform(100, 3000, 5000)
    walk = -145e3 + np.sqrt((80 / (A / 100)) ** 2 + 40 ** 2 / (A / 100) + 10 ** 2)
    y = walk + rng.normal(0, 40, A.size)
    y[:100] += rng.uniform(-7e4, 7e4, 100)
    c = ChannelCorrection(None, 0, 'mcp').fit(A, np.zeros_like(A), y)
    assert np.array_equal(ChannelCorrection.from_dict(json.loads(json.dumps(c.to_dict())))(A, None), c(A, None))
    assert np.max(np.abs(c(A, None) - walk)) < 15, np.max(np.abs(c(A, None) - walk))
    print('ChannelCorrection self-check OK, residual rms', round(float(np.std(res)), 1))
    # Per-run phase: two runs with different phase shapes and a 40 ps offset; run 3 has too few events (fallback)
    n = 60000
    e, ph, run = rng.uniform(100, 500, n), rng.uniform(0.5, 1.5, n), rng.choice([1, 2], n)
    run[:50] = 3
    shape = np.where(run == 1, 30 * np.sin(2 * np.pi * ph), 20 * np.cos(2 * np.pi * ph) + 40)
    y = 0.5 * e + shape + rng.normal(0, 20, n)
    c = RunPhaseCorrection(1, 12).fit(e, ph, run, y)
    back = from_dict(json.loads(json.dumps(c.to_dict())))
    assert np.array_equal(back(e, ph, run), c(e, ph, run))
    res = y - c(e, ph, run)
    for u in (1, 2):
        assert abs(np.mean(res[run == u])) < 1 and np.std(res[run == u]) < 21.5, (u, np.mean(res[run == u]), np.std(res[run == u]))
    print('RunPhaseCorrection self-check OK, residual rms', round(float(np.std(res[run != 3])), 1))
