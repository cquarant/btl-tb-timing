#!/usr/bin/env python3
"""Step 2: DUT and REF time calibrations of one label, per DUT bar and REF bar.

DUT L/R, REF L/R (walk polN(E) + t1fine lookup, DUT vs REF, iterated) and the Method A tDiff correction, with
triangulation.train, on the events of the sample WITHOUT a good in-time MCP pulse (all the events if the label has
no MCP table). These events are disjoint from the ones used by the MCP calibration and by the triangulation.
Output: <out>/<label>/thTT/calib_dutref/barBB_refRR.json + .png

    python3 calib_dutref.py --label G72_Vov3.00 --vov 3 --threshold 20
"""
import tri_io
import mcp_triangulation as mt


def main():
    p = mt.parser(__doc__)
    p.add_argument('--walk-degree', type=int, default=1, choices=[1, 2, 3])
    p.add_argument('--phase-bins', type=int, default=10)
    p.add_argument('--n-iter', type=int, default=3, help='DUT<->REF correction iterations')
    p.add_argument('--min-train', type=int, default=1000, help='minimum training events')
    a = p.parse_args()
    mcp = mt.load_mcp(a.npz, a.label, a.mcp_name) if mt.mcp_path(a.npz, a.label, a.mcp_name).is_file() else None
    print(f'{a.label}: MCP table {"found, MCP events excluded" if mcp is not None else "absent, all events used"}')
    for bar in a.bars:
        for ref in mt.ref_list(a, bar):
            _, tr, info = mt.load_events(a.npz, a.label, ref, bar, a.vov, a.threshold, mcp, 1e3 * a.t192_window)
            if info['n_train'] < a.min_train:
                print(f'  bar {bar} REF{ref}: {info["n_train"]} training events, skipped')
                continue
            c = mt.train_dut_ref(tr, ref, a)
            f = mt.dutref_path(a, bar, ref)
            f.parent.mkdir(parents=True, exist_ok=True)
            mt.save_calib(f, {k: v for k, v in c.items()}, label=a.label, vov=a.vov, threshold=a.threshold, bar=bar,
                          ref=ref, n_train=info['n_train'], chain_sig=info['chain_sig'], walk_degree=a.walk_degree, phase_bins=a.phase_bins)
            mt.plot_dutref(c, f.with_suffix('.png'), ref)
            print(f'  bar {bar} REF{ref}: trained on {info["n_train"]} events ({info["n_with_mcp"]} MCP events left out) -> {f}', flush=True)


if __name__ == '__main__':
    main()
