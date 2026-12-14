#!/usr/bin/env python3
"""Energy intercalibration of the DUT channels for one cfg (prerequisite of the pipeline, needed once per group).

Uncalibrated DUT energy spectra (step1 selections, coincidence with --ref) -> root file -> macros/writeTOFHIRcalib.py
(not modified: run with its paths replaced) -> <out>/<label>/TOFHIR_calibration_factors.csv, to be put in the cfg as
'interCalibration'. A subset of --max-files reco files, spread over the runs, is enough.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import preliminary_selection as ps
import tri_io

OUT = tri_io.ENERGY_CALIB
LO = ('/eos/cms/store/group/dpg_mtd/comm_mtd/TB/MTDTB_H8_Sep2025/TOFHIR/IntercalibFactors/'
      'FE4587_OV3p00_SM32110020004436_Conf90_Run4306/module_32110020004436_LO_calibration_factors.csv')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cfg', required=True)
    p.add_argument('--ref', type=int, default=7, help='coincidence REF bar')
    p.add_argument('--max-files', type=int, default=60)
    p.add_argument('--lo', default=LO, help='QAQC light-output factors of the module')
    p.add_argument('--sensor-module', default='32110020004436')
    p.add_argument('--out', default=OUT)
    a = p.parse_args()
    import ROOT
    ROOT.gROOT.SetBatch(True)
    cfg = ps.read_cfg(a.cfg)
    runs, vov = ps.parse_runs(cfg['runs']), float(cfg['vov'][0])
    label = ps.run_label(runs, cfg)
    full, _ = ps.build_chain(ROOT, ps.RECO, runs, vov)
    files = [f.GetTitle() for f in full.GetListOfFiles()]
    chain = ROOT.TChain('data')
    for i in np.unique(np.linspace(0, len(files) - 1, min(a.max_files, len(files))).astype(int)):
        chain.Add(files[i])
    m = [int(x) for x in cfg['channelMapping']]
    ch = lambda asic: ([m[2 * i] + 32 * asic for i in range(16)], [m[2 * i + 1] + 32 * asic for i in range(16)])
    (dL, dR), (rL, rR) = ch(int(cfg['DUTasic'][0])), ch(int(cfg['REFasic'][0]))
    zeros, rcal = ps.thr_zeros(cfg['discCalibration'][0]), ps.calib_map(cfg['interCalibration_ref'][0])
    V = lambda t, x: ROOT.std.vector[t](x)
    F = lambda x: V('float', x)
    ROOT.gInterpreter.Declare(ps.CODE)
    o = ROOT.reco_loop(chain, vov, ps.MAX_ACTIVE_BARS, V('int', dL), V('int', dR), V('int', rL), V('int', rR),
                       V('int', [a.ref]), F([zeros.get(c, 0.) for c in dL]), F([zeros.get(c, 0.) for c in dR]),
                       F([1.] * 1024), F([1.] * 1024),
                       F([rcal.get((i, 'L', 300, 10), 1.) for i in range(16)]), F([rcal.get((i, 'R', 300, 10), 1.) for i in range(16)]))
    get = lambda k: np.asarray(getattr(o, k))
    rv, av = get('r_vth'), get('r_avEn')
    ok = np.zeros(len(rv), bool)
    for th in np.unique(rv):
        lo, hi, _ = ps.ref_window(ROOT, av[rv == th], a.ref, th)
        ok |= (rv == th) & (av >= lo) & (av <= hi)
    keep = np.isin(get('d_evt'), get('r_evt')[ok])
    work = Path(a.out) / label
    for d in ('plots', 'cfg'):
        (work / d).mkdir(parents=True, exist_ok=True)
    name = f'energy_{label}'
    f = ROOT.TFile(str(work / 'plots' / f'moduleCharacterization_step1_{name}.root'), 'RECREATE')
    b, t = get('d_bar'), get('d_vth')
    for th in np.unique(t):
        for bar in range(16):
            q = keep & (b == bar) & (t == th)
            for side in 'LR':
                h = ROOT.TH1F(f'h1_energy_bar{bar:02d}{side}_Vov{vov:.2f}_th{th:02d}', '', 512, 0, 1024)
                e = get('d_e' + side)[q].astype(np.float64)
                if len(e):
                    h.FillN(len(e), e, ROOT.nullptr)
                h.Write()
    f.Close()
    shutil.copy(a.lo, work / 'plots' / f'module_{a.sensor_module}_LO_calibration_factors.csv')
    shutil.copy(ps.min_energies_file(cfg), work / 'cfg')
    macros = Path(__file__).resolve().parent / 'lab5015'
    src = (macros / 'writeTOFHIRcalib.py').read_text().splitlines()
    for key, val in (('eos_path', work), ('outdir_base', a.out)):
        hit = [i for i, l in enumerate(src) if l.startswith(f'{key} = ')]
        assert len(hit) == 1, key
        src[hit[0]] = f'{key} = {str(val)!r}'
    (work / 'writeTOFHIRcalib_run.py').write_text('\n'.join(src) + '\n')
    mine = ps.min_energies_file(cfg).stem.replace('minEnergies_', '')
    r = subprocess.run([sys.executable, str(work / 'writeTOFHIRcalib_run.py'), '-i', name, '-o', label, '-sm', a.sensor_module,
                        '--minEnergy', mine, '--fitCheck', '--drawCalib'], env=dict(os.environ, PYTHONPATH=str(macros)),
                       stdout=open(work / 'fit.log', 'w'), stderr=subprocess.STDOUT)
    out = work / 'TOFHIR_calibration_factors.csv'
    if r.returncode or not out.is_file():
        sys.exit(f'[ERROR] writeTOFHIRcalib failed, see {work}/fit.log')
    c = [float(l.split(',')[4]) for l in out.read_text().splitlines()[1:]]
    print(f'{label}: {len(c)} factors, range {min(c):.3f} - {max(c):.3f} -> {out}')


if __name__ == '__main__':
    main()
