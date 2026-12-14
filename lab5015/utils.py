"""Subset of Lab5015Analysis macros/utils.py + macros/calibration_utils.py (commit b34dfc4): only what writeTOFHIRcalib.py uses."""
import argparse, csv, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ROOT

cms_colors = [
    ROOT.TColor.GetColor("#3f90da"),
    ROOT.TColor.GetColor("#ffa90e"),
    ROOT.TColor.GetColor("#bd1f01"),
    ROOT.TColor.GetColor("#94a4a2"),
    ROOT.TColor.GetColor("#832db6"),
    ROOT.TColor.GetColor("#a96b59"),
    ROOT.TColor.GetColor("#e76300"),
    ROOT.TColor.GetColor("#b9ac70"),
    ROOT.TColor.GetColor("#717581"),
    ROOT.TColor.GetColor("#92dadd")
]


def plot_TOFHIR_calibration(csv_file):
    """
    Reads a CSV file with TOFHIR calibration factors and creates:
      1. calib factor vs bar per vov and threshold
      2. heatmaps of calibration vs threshold/bar
    """
    calib_min = 0.5
    calib_max = 1.5
    csv_path = Path(csv_file)
    outdir = csv_path.parent
    df = pd.read_csv(csv_file)
    sides = ["L", "R"]
    colors = {"L": "red", "R": "blue"}
    # we expect one vov only per moduleCharacterization now, but leaving the possibility of having more than one value
    vovs = sorted(df["vov"].unique())
    thresholds = sorted(df["th"].unique())
    for vov in vovs:
        # calibration vs bar
        df_vov = df[df["vov"] == vov]
        for thr in thresholds:
            subset = df_vov[df_vov["th"] == thr]
            plt.figure(figsize=(12,10))
            for side in sides:
                s = subset[subset["side"] == side].sort_values("bar")
                rms = s["calib"].std()
                label_plot = f"{side} (RMS={rms:.3f})"
                plt.plot(s["bar"].to_numpy(), s["calib"].to_numpy(),
                         marker="o", label=label_plot, color=colors[side])
            plt.xlabel("Bar")
            plt.ylabel("TOFHIR calibration")
            plt.title(f"Vov={vov}, th={thr}")
            plt.ylim(calib_min,calib_max)
            plt.legend()
            plt.grid(True)
            filename = outdir / f"TOFHIR_calibration_vs_bar_Vov{vov:.2f}_th{thr:02d}.png"
            plt.savefig(filename, dpi=300, bbox_inches="tight")
            plt.close()
        # heatmap
        for side in sides:
            subset = df_vov[df_vov["side"] == side]
            heatmap_data = subset.pivot(index="th", columns="bar", values="calib")
            plt.figure(figsize=(12,10))
            plt.imshow(heatmap_data, aspect="auto", vmin=calib_min, vmax=calib_max, cmap="turbo")
            plt.colorbar(label="Calibration")
            plt.xticks(range(len(heatmap_data.columns)), heatmap_data.columns)
            plt.yticks(range(len(heatmap_data.index)), heatmap_data.index)
            plt.title(f"{side} - Vov={vov}")
            plt.xlabel("Bar")
            plt.ylabel("Threshold")
            filename = outdir / f"TOFHIR_calibration_heatmap_{side}_Vov{vov:.2f}.png"
            plt.savefig(filename, dpi=300, bbox_inches="tight")
            plt.close()
    print(f"[INFO] Saved TOFHIR calibrations plot in: {outdir}")


def get_rebin_factor(integral):
    """
    Chooeses a rebin factor based on the signal integral
    """
    if integral > 23000:
        return 1
    elif integral > 15000:
        return 2
    elif integral > 8000:
        return 4
    elif integral > 4000:
        return 8
    else:
        return 16
    
def read_min_energy(txt_file):
    """
    Function to read minimum energy values from the minEnergy file
    """
    min_energy = {}
    with open(txt_file, "r") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 3:
                continue
            bar = int(parts[0])
            vov = float(parts[1])
            energy = float(parts[2])
            min_energy[(bar, vov)] = energy
    return min_energy


def correct_histogram_x(h_orig, p0=0.0, p1=1.0, new_name=None):
    """
    Return a histogram with linearly corrected x-axis (smoothed)
    Developed for correcting energy histogram with calibration factors per bin
    """
    if new_name is None:
        new_name = h_orig.GetName() + "_calib"
    h_corr = h_orig.Clone(new_name)
    h_corr.Reset()
    for ibin in range(1, h_orig.GetNbinsX() + 1):
        E = h_orig.GetBinCenter(ibin)
        N = h_orig.GetBinContent(ibin)
        if N == 0:
            continue
        E_corr = p0 + p1*E
        # find adjacent bins
        bin_left = max(1, h_corr.GetXaxis().FindBin(E_corr) - 1)
        bin_right = bin_left + 1
        x_left = h_corr.GetBinCenter(bin_left)
        x_right = h_corr.GetBinCenter(bin_right)
        # linear weights to adjacent bins
        if x_right == x_left:
            w_left = 1.0
            w_right = 0.0
        else:
            w_right = (E_corr - x_left) / (x_right - x_left)
            w_left = 1.0 - w_right
        # proportional content
        h_corr.SetBinContent(bin_left, h_corr.GetBinContent(bin_left) + N*w_left)
        h_corr.SetBinContent(bin_right, h_corr.GetBinContent(bin_right) + N*w_right)
    return h_corr


def fit_landau_langaus(h, emin, emax, landau_only=False):
    """
    Given an histogram and the x range, it provides two fit functions and a dict:
      - landau fit function
      - langaus fit function
      - a dictionary containing the fit parameters
    Usage: 
      f_landau, f_lg, result = fit_landau_langaus(h, emin, emax)
    """
    integral = h.Integral()
    rebin = get_rebin_factor(integral)
    if rebin > 1:
        h.Rebin(rebin)
    bin_min = h.GetXaxis().FindBin(emin)
    bin_max = h.GetXaxis().FindBin(emax)
    max_bin = max(range(bin_min, bin_max+1), key=lambda b: h.GetBinContent(b))
    max_content = h.GetBinContent(max_bin)
    max_energy  = h.GetBinCenter(max_bin)
    f_landau = ROOT.TF1("f_landau", "[0]*TMath::Landau(x,[1],[2])", emin, emax)
    f_landau.SetParLimits(1, 0, 900)
    f_landau.SetParLimits(2, 0, 100)
    f_landau.SetParameters(max_content, max_energy, max_energy*0.15)
    h.Fit(f_landau, "QRS")
    mpv_landau = f_landau.GetParameter(1)
    w_landau = f_landau.GetParameter(2)
    mpv_landau_err = f_landau.GetParError(1)
    w_landau_err = f_landau.GetParError(2)    
    if landau_only:
        return f_landau, {
            "landau_mpv" : mpv_landau,
            "landau_width" : w_landau,
            "landau_mpv_err" : mpv_landau_err,
            "landau_width_err" : w_landau_err
        }
    else:
        f_lg = ROOT.TF1("f_lg", getattr(ROOT,"langaufun"), mpv_landau*0.8, mpv_landau*1.6, 4)
        f_lg.SetParLimits(0, 0.5*w_landau, 1.5*w_landau)
        f_lg.SetParLimits(1, mpv_landau*0.5, mpv_landau*1.5)    # MPV
        f_lg.SetParLimits(2, 0.5*integral, 25*integral)
        f_lg.SetParLimits(3, 0.01*mpv_landau, 0.15*mpv_landau)   # Gaussian sigma
        f_lg.SetParameters(w_landau, mpv_landau, integral, 0.04*mpv_landau)
        h.Fit(f_lg, "QRS")
        mpv_lang = f_lg.GetParameter(1)
        sigma    = f_lg.GetParameter(3)
        mpv_lang_err = f_lg.GetParError(1)
        sigma_err    = f_lg.GetParError(3)
        return f_landau, f_lg, {
            "landau_mpv" : mpv_landau,
            "landau_width" : w_landau,
            "landau_mpv_err" : mpv_landau_err,
            "landau_width_err" : w_landau_err,
            "langaus_width" : f_lg.GetParameter(0),
            "langaus_mpv": mpv_lang,
            "langaus_sigma": sigma,
            "langaus_mpv_err": mpv_lang_err,
            "langaus_sigma_err": sigma_err
        }
