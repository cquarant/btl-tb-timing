"""Input layer of the triangulation scripts.

Main input, one file per (run, REF bar, DUT bar, Vov, threshold), written by preliminary_selection.py:
    <npz>/<label>/refNN/barBB_VovV_thTT.npz   (label = run, or runs joined by _ for a merge)
It holds raw DUT and REF times, energies, phases and ToT of the selected events.
"""
import getpass
import json
import os
from pathlib import Path

import numpy as np

# Input/output folders. Defaults: your own EOS space on lxplus; override with the environment variables (README, Quickstart).
_U = getpass.getuser()
_EOS = f'/eos/user/{_U[0]}/{_U}'
NPZ = os.environ.get('TRI_NPZ', f'{_EOS}/btl-tb-timing/npz')   # preliminary_selection.py and mcp_reco.py output
# plots and calibrations, one folder per label: <WWW>/<label>/{preselection/refNN, mcp_reco, thTT/{calib_*,triangulation}}
WWW = os.environ.get('TRI_WWW', f'{_EOS}/www/btl-tb-timing')
ENERGY_CALIB = os.environ.get('TRI_ENERGY_CALIB', f'{_EOS}/btl-tb-timing/energy_calibrations')   # energy_calibration.py output
CONDOR_WORK = os.environ.get('TRI_CONDOR_WORK', f'/afs/cern.ch/work/{_U[0]}/{_U}/btl-tb-timing_condor')   # DAG files and logs


def label(bar, vov, th):
    return f'bar{bar:02d}_Vov{vov:.2f}_th{th:02d}'


def npz_path(npz, run, ref, bar, vov, th):
    return Path(npz) / str(run) / f'ref{ref:02d}' / (label(bar, vov, th) + '.npz')


def available_refs(npz, run, bar, vov, th):
    """REF bars that have an input file for this DUT group."""
    return [r for r in range(16) if npz_path(npz, run, r, bar, vov, th).is_file()]


def load_keys(npz, run, ref, bar, vov, th):
    """Event identifiers (reco chain entry) of one sample."""
    with np.load(npz_path(npz, run, ref, bar, vov, th)) as d:
        return d['entry']


_JSON = {}


def _json_cached(f):
    if f not in _JSON:
        _JSON[f] = json.loads(Path(f).read_text())
    return _JSON[f]


# MIP veto (as A. Benagli): the analysed DUT bar and REF bar must each be the most energetic of their array, every other
# bar below MIP_VETO x their eL+eR (uncorrected intercalibrated energies). None = off (selection before 2026-12-10).
MIP_VETO = 0.3

META = ('runs', 'dut_ch', 'ref_ch', 'ref_energy_window', 'dut_energy_window', 'chain_sig')   # not per event


def apply_windows(s):
    """REF energy window (lo <= <E_REF> <= hi, float32 as in the selection) and DUT energyBin01 window, on the
    current energies. A no-op on the npz written before 2026-12-03, which were already cut."""
    n = len(s['entry'])
    av = (0.5 * (s['reL'].astype(np.float32) + s['reR'].astype(np.float32))).astype(np.float32)
    (rlo, rhi), (dlo, dhi) = s['ref_energy_window'], s['dut_energy_window']
    e = 0.5 * (s['eL'].astype(np.float32) + s['eR'].astype(np.float32)).astype(np.float64)
    keep = (av >= rlo) & (av <= rhi) & (e >= dlo) & (e < dhi)
    for k, v in s.items():
        if k not in META and isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n:
            s[k] = v[keep]
    return s


def mip_veto(s, f=None):
    """Keeps the events where every other bar of the DUT and of the REF array is below f x (eL+eR) of the analysed bar.
    A no-op if f is None or on the npz written before 2026-12-10 (no eOther, reOther)."""
    f = MIP_VETO if f is None else f
    if not f or 'eOther' not in s:
        return s
    n = len(s['entry'])
    keep = (s['eOther'] < f * (s['eL'] + s['eR'])) & (s['reOther'] < f * (s['reL'] + s['reR']))
    for k, v in s.items():
        if k not in META and isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n:
            s[k] = v[keep]
    return s


def load_sample(npz, run, ref, bar, vov, th, raw=False):
    """Per-event arrays of one REF sample. Unless raw: if calib_energy.py has run for this label and threshold, eL, eR, reL, reR are corrected for the
    QDC integration time ('energy_corrected' is set), then the REF and DUT energy windows are applied.
    raw=True: uncorrected energies, no energy windows (input of calib_energy.py). The MIP veto is applied in both cases."""
    with np.load(npz_path(npz, run, ref, bar, vov, th)) as d:
        s = {k: d[k] for k in d.files}
    s['energy_corrected'] = False
    mip_veto(s)   # on the uncorrected energies, also for the calib_energy.py input
    if not raw:
        if 'qT1L' in s:
            import calib_energy
            f = calib_energy.path(npz, run, th)
            if f.is_file():
                calib_energy.apply(s, _json_cached(f))
        if 'ref_energy_window' in s:
            apply_windows(s)
    return s


def write_json(path, obj):
    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, np.ndarray):
            return conv(o.tolist())
        if isinstance(o, (np.floating, float)):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    Path(path).write_text(json.dumps(conv(obj), indent=1) + '\n')
