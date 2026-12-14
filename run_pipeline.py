#!/usr/bin/env python3
"""Runs the steps of the analysis of one cfg. Every step is a separate script with files as input and output, so any
subset can be run (or rerun) with --steps:
    presel         preliminary_selection.py   reco -> npz
    mcpreco        mcp_reco.py                digitizer or scope -> mcp_hits.npz   (only 'mcp yes')
    calib_energy   calib_energy.py            energy vs QDC integration time  (applied when the npz are read)
    calib_dut_mcp  calib_vs_mcp.py --side dut DUT time calibration vs the MCP   (only 'mcp yes')
    calib_ref_mcp  calib_vs_mcp.py --side ref REF time calibration vs the MCP   (only 'mcp yes')
    calib_dutref   calib_dutref.py            DUT and REF calibrations vs each other, events without MCP (not by default:
                                              only for mcp_triangulation.py --scheme dutref)
    calib_mcp      calib_mcp.py               MCP time calibration            (only 'mcp yes')
    triangulation  mcp_triangulation.py with the MCP; dutref_triangulation.py without (DUT and REF only, own corrections)
cfg keys: label, vov, threshold, mcp (yes/no), mcpSource (h4daq/scope, default h4daq), mcpCalib (label whose MCP calibration is used in the triangulation;
default: its own). That label must have been through calib_mcp. Its threshold is taken from cfg/<mcpCalib>.cfg.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import mcp_reco
import mcp_triangulation as mt
import preliminary_selection as ps

HERE = Path(__file__).resolve().parent
STEPS = ('presel', 'mcpreco', 'calib_energy', 'calib_dut_mcp', 'calib_ref_mcp', 'calib_dutref', 'calib_mcp', 'triangulation')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cfg', required=True)
    p.add_argument('--steps', nargs='+', choices=STEPS, default=None,
                   help='default: all, except calib_dutref')
    p.add_argument('--refs', nargs='+', default=[str(r) for r in ps.REF_BARS],
                   help='REF bars; presel can be split in one job per REF bar (memory)')
    p.add_argument('--bars', nargs='+', default=['10', '11', '12', '13', '14'])
    p.add_argument('--npz', default=mcp_reco.NPZ)
    p.add_argument('--out', default=mt.OUT)
    a = p.parse_args()
    c = ps.read_cfg(a.cfg)
    one = lambda k, d=None: c.get(k, [d])[0]
    label, th, vov = ps.run_label(ps.parse_runs(c['runs']), c), one('threshold', '10'), one('vov', '3.0')
    has_mcp, mcal = one('mcp', 'no') == 'yes', one('mcpCalib', label)
    cal_cfg = Path(a.cfg).parent / f'{mcal}.cfg'
    if mcal != label and not cal_cfg.is_file():
        p.error(f'mcpCalib {mcal}: no {cal_cfg}')
    mcal_th = th if mcal == label else ps.read_cfg(cal_cfg)['threshold'][0]
    sample = ['--label', label, '--threshold', th, '--vov', vov, '--npz', a.npz, '--out', a.out, '--bars', *a.bars, '--refs', *a.refs]
    cmds = dict(presel=['preliminary_selection.py', '--cfg', a.cfg, '--output', a.npz, '--refs', *a.refs],
                mcpreco=['mcp_reco.py', '--cfg', a.cfg, '--output', a.npz, '--source', one('mcpSource', 'h4daq')],
                calib_energy=['calib_energy.py', *sample],
                calib_dut_mcp=['calib_vs_mcp.py', '--side', 'dut', *sample],
                calib_ref_mcp=['calib_vs_mcp.py', '--side', 'ref', *sample],
                calib_dutref=['calib_dutref.py', *sample],
                calib_mcp=['calib_mcp.py', *sample],
                triangulation=['mcp_triangulation.py', *sample, '--mcp-calib', mcal, '--mcp-calib-threshold', mcal_th] if has_mcp else
                ['dutref_triangulation.py', *sample])
    steps = a.steps or [s for s in STEPS if s != 'calib_dutref']
    for s in STEPS:
        if s not in steps:
            continue
        if not has_mcp and s in ('mcpreco', 'calib_dut_mcp', 'calib_ref_mcp', 'calib_mcp'):
            print(f'[{label}] {s}: no MCP, skipped', flush=True)
            continue
        print(f'[{label}] {s}: {" ".join(cmds[s])}', flush=True)
        if subprocess.run([sys.executable, str(HERE / cmds[s][0]), *cmds[s][1:]]).returncode:
            sys.exit(f'[{label}] {s} failed')


if __name__ == '__main__':
    main()
