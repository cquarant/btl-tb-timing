#!/usr/bin/env python3
"""Step 3: MCP time calibration of one label: walk(amplitude) + lookup vs clock phase delta.

Fitted on M - (D+R)/2 of the MCP events, D and R corrected with the calibrations of the same label: --scheme mcp
(default) the calib_vs_mcp.py ones, --scheme dutref the calib_dutref.py ones.
There is one MCP: all the DUT bars and REF bars are pooled, after removing the median of each sample (its fixed delay).
Saved: 'all' (fit of every event, for the OTHER labels) and k fold fits, the fold f fit made without the events with
entry % k == f (for the SAME label: no event is corrected with a calibration it contributed to; an event is in one
fold only, whatever the samples it is in). With --scheme mcp the fold f fit uses D and R of the fold f calib_vs_mcp
fits, which have not seen fold f either; k must be the one of calib_vs_mcp.py.
--scheme mcp also compares the MCP calibrations of calib_vs_mcp.py (vs each DUT bar, vs each REF bar) with this one.
Output: <out>/<label>/thTT/calib_mcp/mcp.json + .png (+ mcp_compare.png)

    python3 calib_mcp.py --label G72_Vov3.00 --vov 3 --threshold 20
"""
import numpy as np

import mcp_triangulation as mt


def main():
    p = mt.parser(__doc__)
    p.add_argument('--mcp-walk', default='quad', choices=['quad', 'pol0', 'pol1', 'pol2', 'pol3'],
                   help="'quad' = t0 + sqrt((a/A)^2 + (b/sqrt(A))^2 + c^2); 'polN' as for the bars")
    p.add_argument('--mcp-phase-bins', type=int, default=5, help='lookup vs clock phase (0 = none)')
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--min-events', type=int, default=100)
    a = p.parse_args()
    mcp = mt.load_mcp(a.npz, a.label, a.mcp_name)
    keys = ['all'] + [f'fold{f}' for f in range(a.folds)]
    S = []
    for bar in a.bars:
        for ref in mt.ref_list(a, bar):
            s = mt.sample_corrections(a, bar, ref, mcp)
            if isinstance(s, str) or len(s[0]['L']) < a.min_events:
                continue
            ev, _, meta, info = s
            if a.scheme == 'mcp' and meta['folds'] != a.folds:
                raise SystemExit(f'[ERROR] calib_vs_mcp.py used {meta["folds"]} folds, --folds is {a.folds}')
            if a.scheme == 'mcp':
                dc, rc = (mt.load_calib(mt.vsmcp_path(a.out, a.label, a.threshold, sd, bar, ref))[0] for sd in ('dut', 'ref'))
            ys = {}
            for k in keys:   # M - (D+R)/2 with the D, R calibration of each fit (the same for all with dutref)
                y = mt.evaluate_mcp_residual(ev, mt.corrections_vs_mcp(ev, dc, rc, a.folds, k) if a.scheme == 'mcp' else s[1])
                ys[k] = y - np.median(y)
            S.append((ev['amp'], ev['delta'], ys, ev['entry']))
    if not S:
        raise SystemExit(f'[ERROR] {a.label}: no sample with {a.min_events} MCP events and a {a.scheme} calibration')
    amp, delta, entry = (np.concatenate([x[i] for x in S]) for i in (0, 1, 3))
    Y = {k: np.concatenate([x[2][k] for x in S]) for k in keys}
    y = Y['all']
    fit = lambda m, k: mt.mcp_channel(a.mcp_walk, a.mcp_phase_bins).fit(amp[m], delta[m], Y[k][m])
    fold = entry % a.folds
    cs = {'all': fit(np.ones(len(y), bool), 'all'), **{f'fold{f}': fit(fold != f, f'fold{f}') for f in range(a.folds)}}
    raw, cor = np.empty(len(y)), np.empty(len(y))   # k-fold: D, R and M of fold f from the fits without fold f
    for f in range(a.folds):
        m = fold == f
        raw[m] = Y[f'fold{f}'][m]
        cor[m] = raw[m] - cs[f'fold{f}'](amp[m], delta[m])
    out = mt.mcpcal_path(a.out, a.label, a.threshold)
    out.parent.mkdir(parents=True, exist_ok=True)
    mt.save_calib(out, cs, label=a.label, vov=a.vov, threshold=a.threshold, folds=a.folds, scheme=a.scheme, n_samples=len(S),
                  n_entries=len(y), n_events=len(np.unique(entry)), sigma_eff_before=mt.sigma_eff(raw), sigma_eff_after=mt.sigma_eff(cor))
    mt.plot_mcp_calib(cs, amp, delta, raw, cor, out.with_suffix('.png'),
                      f'{a.label}: {len(S)} samples, {len(np.unique(entry))} MCP events, DUT/REF scheme {a.scheme}')
    if a.scheme == 'mcp':
        plot_compare(a, cs['all'], amp, delta, out.with_name('mcp_compare.png'))
    print(f'{a.label}: {len(S)} samples, {len(np.unique(entry))} MCP events ({len(y)} entries); M-(D+R)/2 sigma_eff '
          f'{mt.sigma_eff(raw):.1f} -> {mt.sigma_eff(cor):.1f} ps (k-fold); walk {mt.walk_params(cs["all"])} -> {out}')


def plot_compare(a, final, amp, delta, path):
    """MCP walk and phase lookup: from M - D and from M - R of every (DUT bar, REF bar) pair (calib_vs_mcp.py, all events)
    and the final one on M - (D+R)/2. Curves shifted to 0 at the median amplitude: only the shape matters."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from triangulation import fit_style
    g = np.geomspace(*np.percentile(amp, [0.5, 99.5]), 100)
    a0 = np.median(amp)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    for side, color in (('dut', '#257de0'), ('ref', '#e07b00')):
        for i, f in enumerate(sorted(mt.vsmcp_path(a.out, a.label, a.threshold, side, 0, 0).parent.glob('*.json'))):
            c = mt.load_calib(f)[0]['all.M']
            lab = f'vs {"DUT" if side == "dut" else "REF"} (one line per pair)' if i == 0 else None
            ax[0].plot(g, c.poly(np.clip(g, *c.erange)) - c.poly(np.clip(a0, *c.erange)), color=color, lw=1, alpha=0.8, label=lab)
            if c.nbins > 0:
                ax[1].stairs(c.values, c.edges, baseline=None, color=color, lw=1, alpha=0.8, label=lab)
    ax[0].plot(g, final.poly(np.clip(g, *final.erange)) - final.poly(np.clip(a0, *final.erange)), label='final, M - (D+R)/2', **fit_style())
    if final.nbins > 0:
        ax[1].stairs(final.values, final.edges, baseline=None, label='final', **fit_style())
    ax[0].set(xscale='log', xlabel='MCP amplitude [ADC]', ylabel='walk - walk(median amplitude) [ps]', title='MCP walk')
    ax[1].set(xlabel='clock phase delta [ns]', ylabel='lookup [ps]', title='MCP phase lookup')
    for x in ax:
        x.axhline(0, color='k', lw=0.5)
        x.legend(fontsize=8)
    fig.suptitle(f'{a.label} th {a.threshold}: MCP calibrations vs the DUT (blue) and vs the REF (orange) of each pair, final (red)')
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


if __name__ == '__main__':
    main()
