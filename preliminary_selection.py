#!/usr/bin/env python3
"""Preliminary selection: TOFHIR reco files -> per-group .npz files, with the moduleCharacterization_step1 cuts.

It reproduces main/moduleCharacterization_step1.cpp (sourceName TB, Coincidence yes, vetoOtherBars 1,
useTrackInfo 0) for several REF bars in a single pass over the reco files, then applies extra_cuts
(ToT in [0, 25] ns, valid energy) and the DUT energy range of refCharacterization (energyBin01).
The runs come from the cfg ('runs 4281' or 'runs 4281 4282 ...'). Several runs are chained and analysed
together, as step1 does: the energy windows are fitted on the merged spectra and the output is one merge.
Output, one file per REF bar, DUT bar and threshold:  <output>/<runs joined by _>/refNN/barBB_VovV_thTT.npz
"""
import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

import numpy as np

import tri_io

RECO = '/eos/cms/store/group/dpg_mtd/comm_mtd/TB/MTDTB_H8_Sep2025/TOFHIR/reco'
REF_BARS = [4, 5, 7, 8, 9, 10, 11, 12]
MAX_ACTIVE_BARS = 3   # hard-coded in step1
PLOTDIR = tri_io.WWW   # <PLOTDIR>/<label>/preselection/refNN/*.png
INDEX_PHP = Path(PLOTDIR).parent / 'index.php'   # plot-gallery page of your www, copied into each plot folder if present

# One pass over the chain; all cuts of step1 except the REF energy window, which needs the Landau fit first.
CODE = r'''
#include "TChain.h"
struct RecoRows {
  std::vector<long long> r_evt, r_tL, r_tR; std::vector<int> r_ref, r_vth;
  std::vector<float> r_eL, r_eR, r_avEn, r_totL, r_totR; std::vector<unsigned short> r_phL, r_phR;
  std::vector<long long> d_evt, d_tL, d_tR; std::vector<int> d_bar, d_vth;
  std::vector<float> d_eL, d_eR, d_totL, d_totR; std::vector<unsigned short> d_phL, d_phR;
  // clock-phase quantities: qT1 (calibrated phase, cycles), t1coarse, qcoarse (QDC integration end), TAC
  std::vector<float> r_qT1L, r_qT1R, d_qT1L, d_qT1R;
  std::vector<unsigned short> r_t1cL, r_t1cR, r_qcL, r_qcR, r_tacL, r_tacR, d_t1cL, d_t1cR, d_qcL, d_qcR, d_tacL, d_tacR;
  // MIP veto input: largest eL+eR (intercalibrated) among the OTHER bars of the same array, 0 if none
  std::vector<float> r_eOther, d_eOther;
};
// largest s[j] with j != i
static float maxOther(const float* s, int n, int i) { float m = 0; for (int j = 0; j < n; ++j) if (j != i && s[j] > m) m = s[j]; return m; }
RecoRows reco_loop(TChain* tree, float my_step1, int maxActive,
                   const std::vector<int>& dutL, const std::vector<int>& dutR,
                   const std::vector<int>& refL, const std::vector<int>& refR, const std::vector<int>& refBars,
                   const std::vector<float>& zeroL, const std::vector<float>& zeroR,
                   const std::vector<float>& calL, const std::vector<float>& calR,
                   const std::vector<float>& rcalL, const std::vector<float>& rcalR) {
  RecoRows o;
  float step1, step2; int channelIdx[256];
  std::vector<float> *tot = 0, *energy = 0, *qT1 = 0; std::vector<long long> *time = 0;
  std::vector<unsigned short> *t1fine = 0, *t1coarse = 0, *qcoarse = 0, *tacID = 0;
  tree->SetBranchStatus("*", 0);
  for (auto b : {"step1", "step2", "channelIdx", "tot", "energy", "time", "t1fine", "qT1", "t1coarse", "qcoarse", "tacID"})
    tree->SetBranchStatus(b, 1);
  tree->SetBranchAddress("qT1", &qT1); tree->SetBranchAddress("t1coarse", &t1coarse);
  tree->SetBranchAddress("qcoarse", &qcoarse); tree->SetBranchAddress("tacID", &tacID);
  tree->SetBranchAddress("step1", &step1); tree->SetBranchAddress("step2", &step2);
  tree->SetBranchAddress("channelIdx", channelIdx); tree->SetBranchAddress("tot", &tot);
  tree->SetBranchAddress("energy", &energy); tree->SetBranchAddress("time", &time); tree->SetBranchAddress("t1fine", &t1fine);
  const int nBars = dutL.size();
  float totL[16], totR[16], eL[16], eR[16], sumD[16], sumR[16];
  const Long64_t n = tree->GetEntries();
  for (Long64_t entry = 0; entry < n; ++entry) {
    tree->GetEntry(entry);
    if (entry % 1000000 == 0) std::cout << ">>> entry " << entry << " / " << n << "\t(" << float(entry)/n << "%)" << std::endl;
    if (my_step1 > 0 && my_step1 != step1) continue;
    float vth1 = float(int(step2/10000)-1);   // step2 = 10000*(vth1+1) + 100*(vth2+1) + (vthE+1); Input.vth = vth1
    // REF-array shower veto (raw energies, as in step1)
    int nActiveRef = 0;
    for (int i = 0; i < nBars; ++i) {
      if (channelIdx[refL[i]] < 0 || channelIdx[refR[i]] < 0) continue;
      float tl = 0.001*(*tot)[channelIdx[refL[i]]], tr = 0.001*(*tot)[channelIdx[refR[i]]];
      if (tl > -10 && tl < 100 && tr > -10 && tr < 100 && ((*energy)[channelIdx[refL[i]]]+(*energy)[channelIdx[refR[i]]])/2 > 0) ++nActiveRef;
    }
    if (nActiveRef > maxActive) continue;
    for (int i = 0; i < nBars; ++i) {
      int iL = channelIdx[refL[i]], iR = channelIdx[refR[i]];
      float s = (iL < 0 || iR < 0) ? 0.f : (*energy)[iL]*rcalL[i] + (*energy)[iR]*rcalR[i];
      sumR[i] = s > 0 ? s : 0.f;
    }
    bool anyRef = false;
    for (int r : refBars) {
      int iL = channelIdx[refL[r]], iR = channelIdx[refR[r]];
      if (iL < 0 || iR < 0) continue;
      anyRef = true;
      float el = (*energy)[iL]*rcalL[r], er = (*energy)[iR]*rcalR[r];
      o.r_evt.push_back(entry); o.r_ref.push_back(r); o.r_vth.push_back(int(vth1));
      o.r_eL.push_back(el); o.r_eR.push_back(er); o.r_avEn.push_back(0.5*(el+er)); o.r_eOther.push_back(maxOther(sumR, nBars, r));
      o.r_totL.push_back(0.001*(*tot)[iL]); o.r_totR.push_back(0.001*(*tot)[iR]);
      o.r_tL.push_back((*time)[iL]); o.r_tR.push_back((*time)[iR]);
      o.r_phL.push_back((*t1fine)[iL]); o.r_phR.push_back((*t1fine)[iR]);
      o.r_qT1L.push_back((*qT1)[iL]); o.r_qT1R.push_back((*qT1)[iR]); o.r_t1cL.push_back((*t1coarse)[iL]); o.r_t1cR.push_back((*t1coarse)[iR]);
      o.r_qcL.push_back((*qcoarse)[iL]); o.r_qcR.push_back((*qcoarse)[iR]); o.r_tacL.push_back((*tacID)[iL]); o.r_tacR.push_back((*tacID)[iR]);
    }
    if (!anyRef) continue;
    // DUT bars and DUT-array shower veto (calibrated energies)
    int nActive = 0;
    for (int i = 0; i < nBars; ++i) {
      int iL = channelIdx[dutL[i]], iR = channelIdx[dutR[i]];
      if (iL < 0 || iR < 0) { totL[i] = totR[i] = -9999; sumD[i] = 0; continue; }
      totL[i] = 0.001*(*tot)[iL]; totR[i] = 0.001*(*tot)[iR];
      int t = int(vth1); bool c = t >= 0 && t < 64;   // no factor outside the table, as applyCalibration
      eL[i] = (*energy)[iL]*(c ? calL[i*64+t] : 1.f); eR[i] = (*energy)[iR]*(c ? calR[i*64+t] : 1.f);
      sumD[i] = (eL[i] > 0 && eR[i] > 0) ? eL[i] + eR[i] : 0.f;
      if (totL[i] > -10 && totR[i] > -10 && totL[i] < 100 && totR[i] < 100 && eL[i] > 0 && eR[i] > 0 && (eL[i]+eR[i])/2 > 0) ++nActive;
    }
    if (nActive > maxActive) continue;
    for (int i = 0; i < nBars; ++i) {
      if (!(totL[i] > -10 && totR[i] > -10 && totL[i] < 50 && totR[i] < 50)) continue;
      if (zeroL[i] + vth1 > 63. || zeroR[i] + vth1 > 63.) continue;
      int iL = channelIdx[dutL[i]], iR = channelIdx[dutR[i]];
      o.d_evt.push_back(entry); o.d_bar.push_back(i); o.d_vth.push_back(int(vth1));
      o.d_eL.push_back(eL[i]); o.d_eR.push_back(eR[i]); o.d_eOther.push_back(maxOther(sumD, nBars, i)); o.d_totL.push_back(totL[i]); o.d_totR.push_back(totR[i]);
      o.d_tL.push_back((*time)[iL]); o.d_tR.push_back((*time)[iR]);
      o.d_phL.push_back((*t1fine)[iL]); o.d_phR.push_back((*t1fine)[iR]);
      o.d_qT1L.push_back((*qT1)[iL]); o.d_qT1R.push_back((*qT1)[iR]); o.d_t1cL.push_back((*t1coarse)[iL]); o.d_t1cR.push_back((*t1coarse)[iR]);
      o.d_qcL.push_back((*qcoarse)[iL]); o.d_qcR.push_back((*qcoarse)[iR]); o.d_tacL.push_back((*tacID)[iL]); o.d_tacR.push_back((*tacID)[iR]);
    }
  }
  return o;
}
'''
PHASE_KEYS = ('qT1L', 'qT1R', 't1cL', 't1cR', 'qcL', 'qcR', 'tacL', 'tacR')   # saved as is, REF ones with prefix 'r'


def read_cfg(path):
    """key -> list of tokens, from a step1 cfg (sections are ignored)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        tok = line.split()
        if len(tok) >= 2 and not tok[0].startswith(('#', '<')):
            out[tok[0]] = tok[1:]
    return out


def calib_map(path):
    """(bar, side, vov*100, th) -> factor, as loadCalibrationMap in src/AnalysisUtils.cc."""
    out = {}
    if path == '0':
        return out
    for line in Path(path).read_text().splitlines()[1:]:
        b, s, v, t, c = line.split(',')[:5]
        out[(int(b), s, int(float(v) * 100 + 0.5), int(t))] = float(c)
    return out


def thr_zeros(path):
    """global channel -> zero_T1 (Input.vth = vth1), as TOFHIRThresholdZero; missing channels give 0."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith('#'):
            continue
        t = line.split('\t')
        out[int(t[3]) + 32 * int(t[2])] = float(t[6])
    return out


def curve(f):
    """Fitted TF1 sampled over its fit range, for the plots."""
    x = np.linspace(f.GetXmin(), f.GetXmax(), 200)
    return x, np.array([f.Eval(v) for v in x])


def ref_window(ROOT, aven, ref, vth):
    """REF energy window [0.7*Landau MPV, 950], same histogram and fit as step1."""
    h = ROOT.TH1F(f'h_ext_ref{ref}_th{vth}', '', 512, 0, 1024)
    h.FillN(len(aven), aven.astype(np.float64), ROOT.nullptr)
    h.GetXaxis().SetRangeUser(200, 900)
    mx = float(np.float32(h.GetBinCenter(h.GetMaximumBin())))   # float in step1
    h.GetXaxis().SetRangeUser(0, 1024)
    f = ROOT.TF1(f'f_ext_ref{ref}_th{vth}', '[0]*TMath::Landau(x,[1],[2])', 0, 1000.)
    f.SetRange(mx * 0.70, mx * 1.5)
    f.SetParameters(h.Integral(h.GetMaximumBin(), h.GetNbinsX()) / 10, mx, 0.1 * mx)
    f.SetParLimits(1, 0, 9999)
    f.SetParLimits(2, 0, 9999)
    h.Fit(f, 'QRS+')
    mpv = f.GetParameter(1)
    return (np.float32(0.70 * mpv) if mpv > 20 else np.float32(20)), np.float32(950), curve(f)


def min_energies_file(cfg):
    """Cuts.minEnergiesFileName; a relative path is relative to this repository."""
    return Path(__file__).resolve().parent / cfg['minEnergiesFileName'][0]


def intercalib_file(cfg):
    """Input.interCalibration; a relative path is relative to tri_io.ENERGY_CALIB (energy_calibration.py output)."""
    return Path(tri_io.ENERGY_CALIB) / cfg['interCalibration'][0]


def min_energies(cfg, vov):
    """bar -> minimum DUT energy for the Landau fit (Cuts.minEnergiesFileName), as in refCharacterization.cpp.
    Bars missing from the file get Plots.energyMins of this Vov."""
    default = float(dict(zip(map(float, cfg['Vov']), cfg['energyMins']))[vov])
    out = {}
    for line in min_energies_file(cfg).read_text().splitlines():
        t = line.split()
        if len(t) >= 3 and np.float32(t[1]) == np.float32(vov):
            out[int(t[0])] = float(np.float32(t[2]))
    return lambda bar: out.get(bar, default)


def dut_window(ROOT, aven, minE, tag):
    """DUT energy range of energyBin01, [MPV - 2*|width|, 940), from the two-step Landau fit of the step1 DUT
    <E> spectrum in refCharacterization.cpp. Falls back to [minE, 940) when the fit is unusable."""
    f32 = lambda x: float(np.float32(x))   # float variables in the C++
    h = ROOT.TH1F(f'h_dut_{tag}', '', 512, 0, 1024)
    h.FillN(len(aven), aven.astype(np.float64), ROOT.nullptr)
    mx = f32(h.GetBinCenter(h.GetMaximumBin()))   # maximum over the full range, before SetRangeUser
    h.GetXaxis().SetRangeUser(minE, 950)
    f = ROOT.TF1(f'f_dut_{tag}', '[0]*TMath::Landau(x,[1],[2])', 0, 1000.)
    f.SetRange(f32(mx * 0.65), f32(min(mx * 2.5, 940.)))
    f.SetParameters(h.Integral(h.GetMaximumBin(), h.GetNbinsX()) / 10, mx, 0.1 * mx)
    f.SetParLimits(1, 0, 9999)
    f.SetParLimits(2, 0, 9999)
    h.Fit(f, 'QRS')
    if f.GetParameter(1) > 0:
        p1, p2 = f.GetParameter(1), f.GetParameter(2)
        xmin = f32(p1 - 2 * abs(p2))
        xmin = minE if xmin < minE else xmin
        f.SetRange(xmin, f32(min(p1 * 2.5, 940.)))
        f.SetParameters(h.Integral(h.GetMaximumBin(), h.GetNbinsX()) / 10, p1, 0.1 * p1)
    h.Fit(f, 'QRS')
    p1, lo = f.GetParameter(1), f.GetParameter(1) - 2.0 * abs(f.GetParameter(2))
    ok = f.GetNDF() > 0 and p1 > minE and minE <= lo < 950
    return np.float32(lo if ok else minE), np.float32(940), curve(f)


def in_window(x, w):
    """lo <= <E_DUT> < hi, with the float32 sum of the timing closure."""
    e = 0.5 * (x['eL'].astype(np.float32) + x['eR'].astype(np.float32)).astype(np.float64)
    return (e >= w[0]) & (e < w[1])


def extra_cuts(x):
    """Cuts after step1, taken from the timing-closure PassSelection: ToT in [0, 25] ns for the DUT and REF
    channels, and a valid DUT energy (finite eL, eR, and eR != 0 because eL/eR is used)."""
    m = np.isfinite(x['eL']) & np.isfinite(x['eR']) & (x['eR'] != 0)
    for k in ('totL', 'totR', 'rtotL', 'rtotR'):
        m &= np.isfinite(x[k]) & (x[k] >= 0) & (x[k] <= 25)
    return m


def run_label(runs, cfg=None):
    """Output folder name: the cfg key 'label' if given, else '4281' for one run, '4281_4282_4283' for a merge."""
    return (cfg or {}).get('label', ['_'.join(map(str, runs))])[0]


def chain_signature(chain, starts):
    """Hash of the chained files and their first entries. Outputs joined on 'entry' must have the same signature."""
    text = ' '.join(f'{f.GetTitle()}:{s}' for f, s in zip(chain.GetListOfFiles(), starts))
    return hashlib.sha1(text.encode()).hexdigest()


def parse_runs(tokens):
    """cfg 'runs' value -> run list. Runs separated by spaces or commas, 'a-b' for a range (step1 syntax)."""
    out = []
    for tok in ' '.join(tokens).replace(',', ' ').split():
        lo, _, hi = tok.partition('-')
        out += list(range(int(lo), int(hi or lo) + 1))
    if len(set(out)) != len(out):
        sys.exit(f'[ERROR] run listed twice in the cfg: {out}')
    return out


def build_chain(ROOT, reco, runs, vov):
    """All files of the runs whose first entry has step1 == vov (file-level Vov selection of step1), chained in
    run order as in step1. Also returns the run of each chain entry range: (first entries, runs)."""
    chain = ROOT.TChain('data')
    starts, owners, n = [], [], 0
    for run in runs:
        d = Path(reco) / f'{run:04d}'
        for name in sorted(n for n in os.listdir(d) if n.endswith('_e.root')):
            f = ROOT.TFile.Open(str(d / name))
            t = f.Get('data') if f and not f.IsZombie() else None
            if not t:
                # skipping it would shift the entry numbers of this output only
                raise RuntimeError(f'unreadable file: {d / name}')
            t.GetEntry(0)
            if not (vov > 0 and t.step1 != np.float32(vov)):
                chain.Add(str(d / name))
                starts.append(n); owners.append(run)
                n += t.GetEntries()
            f.Close()
    if chain.GetEntries() != n:
        raise RuntimeError('chain entries differ from the sum of the file entries')
    return chain, (np.array(starts, np.int64), np.array(owners, np.int64))


def convert(a, ROOT):
    cfg = read_cfg(a.cfg)
    runs = parse_runs(cfg['runs'])
    label = run_label(runs, cfg)
    mapping = [int(x) for x in cfg['channelMapping']]
    dut_asic, ref_asic = int(cfg['DUTasic'][0]), int(cfg['REFasic'][0])
    nb = len(mapping) // 2
    dutL = [mapping[2 * i] + 32 * dut_asic for i in range(nb)]
    dutR = [mapping[2 * i + 1] + 32 * dut_asic for i in range(nb)]
    refL = [mapping[2 * i] + 32 * ref_asic for i in range(nb)]
    refR = [mapping[2 * i + 1] + 32 * ref_asic for i in range(nb)]
    zeros = thr_zeros(cfg['discCalibration'][0])
    cal, rcal = calib_map(intercalib_file(cfg)), calib_map(cfg['interCalibration_ref'][0])
    v100 = int(a.vov * 100 + 0.5)
    calL = [cal.get((i, 'L', v100, t), 1.0) for i in range(nb) for t in range(64)]
    calR = [cal.get((i, 'R', v100, t), 1.0) for i in range(nb) for t in range(64)]
    rcalL = [rcal.get((i, 'L', 300, 10), 1.0) for i in range(nb)]   # step1 hard-codes REF calib at Vov 3, th 10
    rcalR = [rcal.get((i, 'R', 300, 10), 1.0) for i in range(nb)]
    minE = min_energies(cfg, a.vov)

    V = lambda t, x: ROOT.std.vector[t](x)
    ROOT.gInterpreter.Declare(CODE)
    chain, (starts, owners) = build_chain(ROOT, a.reco, runs, a.vov)
    sig = chain_signature(chain, starts)
    print(f'runs {runs} -> {label}: {chain.GetNtrees()} reco files, {chain.GetEntries()} entries')
    o = ROOT.reco_loop(chain, a.vov, MAX_ACTIVE_BARS, V('int', dutL), V('int', dutR), V('int', refL), V('int', refR),
                       V('int', a.refs), V('float', [zeros.get(c, 0.0) for c in dutL]),
                       V('float', [zeros.get(c, 0.0) for c in dutR]), V('float', calL), V('float', calR),
                       V('float', rcalL), V('float', rcalR))
    R = {k: np.asarray(getattr(o, 'r_' + k)).copy() for k in
         ('evt', 'ref', 'vth', 'eL', 'eR', 'avEn', 'totL', 'totR', 'tL', 'tR', 'phL', 'phR', 'eOther') + PHASE_KEYS}
    D = {k: np.asarray(getattr(o, 'd_' + k)).copy() for k in
         ('evt', 'bar', 'vth', 'eL', 'eR', 'totL', 'totR', 'tL', 'tR', 'phL', 'phR', 'eOther') + PHASE_KEYS}

    written = []
    for ref in a.refs:
        rm = R['ref'] == ref
        r = {k: v[rm] for k, v in R.items()}
        keep = np.zeros(len(r['evt']), bool)
        windows, ref_plots, dut_plots = {}, {}, {}
        for vth in np.unique(r['vth']):
            m = r['vth'] == vth
            lo, hi, fit = ref_window(ROOT, r['avEn'][m], ref, vth)
            windows[int(vth)] = (float(lo), float(hi))
            ref_plots[int(vth)] = dict(e=r['avEn'][m], eL=r['eL'][m], eR=r['eR'][m], totL=r['totL'][m],
                                       totR=r['totR'][m], win=(lo, hi), fit=fit)
            keep |= m & (r['avEn'] >= lo) & (r['avEn'] <= hi)
            print(f'ref{ref:02d} th{vth:02d}: REF energy window {lo:.2f} - {hi:.0f}')
        # Events outside the REF and DUT energy windows are kept (flag / window values saved): the windows are applied
        # by tri_io.load_sample, after the energy correction of calib_energy.py, which needs the uncut spectra.
        dm = np.isin(D['evt'], r['evt'])
        d = {k: v[dm] for k, v in D.items()}
        pos = np.searchsorted(r['evt'], d['evt'])   # r['evt'] is sorted and unique for one REF bar
        assert np.array_equal(r['evt'][pos], d['evt'])
        out = Path(a.output) / label / f'ref{ref:02d}'
        out.mkdir(parents=True, exist_ok=True)
        n = 0
        for bar, vth in sorted(set(zip(d['bar'].tolist(), d['vth'].tolist()))):
            m = (d['bar'] == bar) & (d['vth'] == vth)
            p = pos[m]
            g = dict(entry=d['evt'][m], tL=d['tL'][m], tR=d['tR'][m], eL=d['eL'][m], eR=d['eR'][m],
                     phL=d['phL'][m], phR=d['phR'][m], totL=d['totL'][m], totR=d['totR'][m],
                     rtL=r['tL'][p], rtR=r['tR'][p], reL=r['eL'][p], reR=r['eR'][p], rphL=r['phL'][p],
                     rphR=r['phR'][p], rtotL=r['totL'][p], rtotR=r['totR'][p], eOther=d['eOther'][m], reOther=r['eOther'][p],
                     **{k: d[k][m] for k in PHASE_KEYS}, **{'r' + k: r[k][p] for k in PHASE_KEYS})
            rk = keep[p]                                  # inside the REF energy window
            # energyBin01 range from the step1 events of this group, before the extra cuts (as refCharacterization)
            lo, hi, fit = dut_window(ROOT, 0.5 * (g['eL'][rk] + g['eR'][rk]).astype(np.float64), minE(bar), f'ref{ref}_bar{bar}_th{vth}')
            win = (lo, hi)
            c = extra_cuts(g)
            dut_plots.setdefault(vth, {})[bar] = dict(eL=g['eL'][rk], eR=g['eR'][rk], totL=g['totL'][rk], totR=g['totR'][rk],
                                                      sel=(c & in_window(g, win))[rk], win=win, fit=fit)
            if not c.any():
                continue
            g = {k: v[c] for k, v in g.items()}
            fp = out / tri_io.npz_path('', label, ref, bar, a.vov, vth).name
            np.savez_compressed(fp, keys=np.column_stack([g['tL'], g['tR']]), **g,
                                run=owners[np.searchsorted(starts, g['entry'], 'right') - 1], runs=runs, chain_sig=sig,
                                ref=ref, bar=bar, vov=a.vov, th=vth, ref_energy_window=windows[vth],
                                dut_energy_window=[float(win[0]), float(win[1])],
                                dut_ch=[dutL[bar], dutR[bar]], ref_ch=[refL[ref], refR[ref]])
            written.append((ref, bar, vth, fp))
            n += int(c.sum())
        print(f'ref{ref:02d}: {n} DUT hits written to {out}')
        plot_sample(Path(a.plotdir) / label / 'preselection', ref, ref_plots, dut_plots)
    return written, runs


# ----------------------------------------------------------------------------- plots

EBINS = np.linspace(0, 1024, 513)      # same binning as the fitted step1 histograms
TOTBINS = np.linspace(-2, 40, 85)      # ns; step1 keeps (-10, 50), the extra cut keeps [0, 25]


def _energy_panel(ax, e, sel_e, win, fit, title):
    ax.hist(e, EBINS, histtype='step', color='#3182bd', label='step1')
    if sel_e is not None:
        ax.hist(sel_e, EBINS, histtype='stepfilled', color='#9ecae1', alpha=0.7, label='selected')
    ax.plot(*fit, color='#d62728', lw=1.5, label='Landau fit')
    for v in win:
        ax.axvline(v, color='#d62728', ls='--', lw=0.8)
    ax.set(title=title, xlabel='<E> [ADC]', xlim=(0, 1024))


def _tot_panel(ax, totL, totR, title):
    ax.hist(totL, TOTBINS, histtype='step', color='#1f77b4', label='L')
    ax.hist(totR, TOTBINS, histtype='step', color='#ff7f0e', label='R')
    for v in (0, 25):
        ax.axvline(v, color='k', ls='--', lw=0.8)
    ax.set(title=title, xlabel='ToT [ns]')


def _tot_energy_panel(ax, e, tot, title):
    from matplotlib.colors import LogNorm
    ax.hist2d(e, tot, bins=(np.linspace(0, 1024, 129), TOTBINS), norm=LogNorm(), cmin=1, cmap='viridis')
    ax.axhline(0, color='k', ls='--', lw=0.6)
    ax.axhline(25, color='k', ls='--', lw=0.6)
    ax.set(title=title, xlabel='energy [ADC]', ylabel='ToT [ns]')


def plot_sample(base, ref, ref_plots, dut_plots):
    """Energy spectra with the Landau fits, ToT spectra and ToT vs energy, for the REF bar and every DUT bar,
    per threshold. Step1-level events (the fit inputs); dashed lines = cuts. Written to <base>/refNN/."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = base / f'ref{ref:02d}'
    out.mkdir(parents=True, exist_ok=True)
    if Path(INDEX_PHP).is_file():
        for d in (base.parent, base, out):
            shutil.copy(INDEX_PHP, d / 'index.php')
    ths = sorted(ref_plots)
    fig, axs = plt.subplots(len(ths), 4, figsize=(20, 3.6 * len(ths)), squeeze=False)
    for row, th in zip(axs, ths):
        q = ref_plots[th]
        _energy_panel(row[0], q['e'], None, q['win'], q['fit'], f'REF{ref} th{th}: <E>, N={len(q["e"])}')
        _tot_panel(row[1], q['totL'], q['totR'], f'REF{ref} th{th}: ToT')
        _tot_energy_panel(row[2], q['eL'], q['totL'], f'REF{ref} th{th}: L')
        _tot_energy_panel(row[3], q['eR'], q['totR'], f'REF{ref} th{th}: R')
    axs[0, 0].legend(fontsize=8); axs[0, 1].legend(fontsize=8)
    fig.suptitle(f'REF bar {ref}: events with both REF channels, OV and REF-array veto (REF energy window dashed)')
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(out / f'ref{ref:02d}_energy_tot.png', dpi=80); plt.close(fig)
    for th, bars in sorted(dut_plots.items()):
        figs = {k: plt.subplots(4, n, figsize=(5 * n, 15), squeeze=False)
                for k, n in (('energy', 4), ('tot', 4), ('tot_vs_energy', 8))}
        for bar in range(16):
            i, j = divmod(bar, 4)
            q = bars.get(bar)
            if q is None:
                for k, (f, ax) in figs.items():
                    for a in (ax[i, j],) if k != 'tot_vs_energy' else (ax[i, 2 * j], ax[i, 2 * j + 1]):
                        a.set_axis_off()
                continue
            e = 0.5 * (q['eL'] + q['eR'])
            _energy_panel(figs['energy'][1][i, j], e, e[q['sel']], q['win'], q['fit'],
                          f'bar {bar}: N step1 {len(e)}, selected {int(q["sel"].sum())}')
            _tot_panel(figs['tot'][1][i, j], q['totL'], q['totR'], f'bar {bar}')
            _tot_energy_panel(figs['tot_vs_energy'][1][i, 2 * j], q['eL'], q['totL'], f'bar {bar} L')
            _tot_energy_panel(figs['tot_vs_energy'][1][i, 2 * j + 1], q['eR'], q['totR'], f'bar {bar} R')
        for k, (f, ax) in figs.items():
            for a in ax.flat:
                if a.has_data() and k != 'tot_vs_energy':
                    a.legend(fontsize=7)
                    break
            f.suptitle(f'DUT bars, REF{ref} coincidence, th {th}: {k.replace("_", " ")} (step1 events; dashed = cuts)')
            f.tight_layout(rect=(0, 0, 1, 0.97)); f.savefig(out / f'dut_{k}_th{th:02d}.png', dpi=70); plt.close(f)
    print(f'ref{ref:02d}: plots in {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--refs', type=int, nargs='+', default=REF_BARS, help='REF bars (coincidence bar of step1)')
    p.add_argument('--vov', type=float, default=None, help="default: 'vov' of the cfg")
    p.add_argument('--cfg', required=True, help='step1 cfg: runs (several = merged), channelMapping, ASICs, '
                                                'calibration files (e.g. cfg/run4281.cfg)')
    p.add_argument('--reco', default=RECO)
    p.add_argument('--output', default=tri_io.NPZ)
    p.add_argument('--plotdir', default=PLOTDIR, help='plots go to <plotdir>/<label>/preselection/refNN/')
    a = p.parse_args()
    if a.vov is None:
        a.vov = float(read_cfg(a.cfg).get('vov', ['3.0'])[0])
    import ROOT
    ROOT.gROOT.SetBatch(True)
    convert(a, ROOT)


if __name__ == '__main__':
    main()
