# Method

What each step of the analysis does. How to run it: [README](../README.md).

## 1. Preliminary selection (`preliminary_selection.py`, step `presel`)

It reads the TOFHIR reco files `/eos/cms/store/group/dpg_mtd/comm_mtd/TB/MTDTB_H8_Sep2025/TOFHIR/reco/<run>/*_e.root` in one
pass for all the REF bars, and reproduces the selection of `moduleCharacterization_step1.cpp` of Lab5015Analysis (TB mode,
`Coincidence status yes`, `vetoOtherBars 1`, `useTrackInfo 0`). Output, one file per REF bar, DUT bar and threshold:

```
$TRI_NPZ/<label>/refNN/barBB_VovV_thTT.npz
```

**Runs and merging.** The runs of the cfg are chained in one pass, as step1 does with a list of runs. The REF and DUT energy
windows (cuts 4 and 9) are fitted on the merged spectra and the output is one merged sample; every event keeps its `run`. The
calibrations of the cfg apply to all the runs, so merge only runs with the same DUT module and settings.

**Selections (as step1).**
1. OV: only reco files and entries with `step1` = the OV of the cfg. The threshold is `vth1`, decoded from `step2`.
2. REF bar: both REF channels (L, R on the REF ASIC) have a hit.
3. REF-array shower veto: at most 3 REF bars with both channels, 0.001·ToT in (−10, 100) ns and raw ⟨E⟩ > 0.
4. REF energy window, per threshold: ⟨E_REF⟩ = (E_L+E_R)/2 in [0.7·MPV, 950]. MPV from a Landau fit in [0.7, 1.5]×peak of the
   ⟨E_REF⟩ spectrum of the events passing 1–3 (peak searched in 200–900; MPV ≤ 20 → lower edge 20).
5. DUT-array shower veto: at most 3 DUT bars with both channels, ToT in (−10, 100) ns and intercalibrated E_L, E_R > 0.
6. DUT bar: both channels with a hit, ToT in (−10, 50) ns, and threshold zero (disc calibration, T1) + vth ≤ 63 on both channels.

**Extra cuts** (from refCharacterization and the timing-closure `PassSelection`; functions `extra_cuts`, `dut_window`):

7. ToT in [0, 25] ns on all four channels (DUT L, R and REF L, R).
8. Valid DUT energy: E_L and E_R finite, E_R ≠ 0 (E_L/E_R is the variable of the tDiff correction).
9. DUT energy range (`energyBin01` of `refCharacterization.cpp`): ⟨E_DUT⟩ in [MPV − 2·|width|, 940), per REF bar, DUT bar and
   threshold. Landau fit of the ⟨E_DUT⟩ spectrum of the step1 events (512 bins, 0–1024) in two passes: [0.65, 2.5]×peak, then
   [max(MPV − 2·|width|, minE), min(2.5·MPV, 940)]. If the fit is unusable the lower edge is minE, the per-bar value of
   `minEnergiesFileName` (100 ADC for most bars).

The energy windows (4 and 9) are stored in the npz and applied when the files are read (`tri_io.load_sample`), after the
energy correction of `calib_energy.py`, which needs the uncut spectra.

**MIP veto, on reading** (`tri_io.MIP_VETO` = 0.3): the analysed DUT bar and REF bar must be the most energetic of their arrays,
every other bar below 0.3 × their eL+eR (`eOther`, `reOther` in the npz). `MIP_VETO = None` switches it off.

Not applied, unlike `PassSelection`: |DUT−REF residual| < 5 ns.

The selection was checked event by event against the production `step1.root` of Lab5015Analysis (run 4281): identical events
and energy windows.

**npz content.** DUT: `tL tR` (raw times), `eL eR` (intercalibrated energies), `phL phR` (t1fine), `totL totR`, `qT1L qT1R`
(calibrated phase, in clock cycles), `t1cL t1cR`, `qcL qcR`, `tacL tacR`; the same for the REF bar with prefix `r`. Per event
also `entry` (reco chain entry, unique also across merged runs: the MCP table is joined on it) and `run`. Per file: `runs ref
bar vov th ref_energy_window dut_energy_window dut_ch ref_ch chain_sig`.

**Plots** in `$TRI_WWW/<label>/preselection/refNN/`: REF energy and ToT spectra with the fit and the window, and for the 16 DUT
bars the energy spectra (step1 events and selected), ToT and ToT vs energy, per threshold. Dashed lines mark the cuts.

## 2. Energy correction (`calib_energy.py`, step `calib_energy`)

The energy depends on the QDC integration time ti = ((qcoarse − t1coarse) mod 1024) + qT1. Model dE/dti = c0 + c1·E per channel
and run, fitted on quantiles of the uncut spectra; every event is moved to ti = 4. `tri_io.load_sample` applies it to all the
later steps.

Energy intercalibration factors (`energy_calibration.py`, not a step of the chain) are keyed on (OV, threshold): missing keys
silently give 1, so each OV needs its own file. The REF module stays at OV 3 in all the runs.

## 3. Triangulation without the MCP (`dutref_triangulation.py`)

One (DUT bar, REF bar) pair at a time.

**Events.** All the events of the pair, with every DUT and REF channel above 0.8 × the peak of its energy distribution, and
|D − R| within 5 σ_eff (another particle in one of the bars). Pairs with fewer than `--min-events` (500) are skipped.

**Corrections**, k-fold (`--folds` 5, fold = entry % k): the fold-f events are corrected with the fits made without them.
- Channels: DUT L, R against the corrected REF tAve, then REF L, R against the corrected DUT tAve, alternated `--n-iter` (3)
  times. Each channel: walk polN(E) (`--walk-degree` 1) common to all the runs + lookup in qT1 (`--phase-bins` 12) per run
  (`corrections.RunPhaseCorrection`; a bin with fewer than `--min-bin` 30 events in a run takes the value of all the runs).
- Method A of each bar: tL − tR of the corrected channels vs pol3(eL/eR) + lookup in the mean phase.

**Estimators of σ(tAve).** D, R = corrected tAve of DUT and REF; xL, xR = corrected DUT channels; rL, rR = REF channels;
c_D = cov(xL, xR), c_R = cov(rL, rR). DUT and REF are independent; the L and R channels of one bar are not.

| estimator | formula | gives |
|---|---|---|
| DUT triangle | [V(D−rL) + V(D−rR) − V(rL−rR)] / 2 | σ²_D + c_R |
| REF triangle | [V(R−xL) + V(R−xR) − V(xL−xR)] / 2 | σ²_R + c_D |
| DUT Method A | V(xL − xR − Q_D) / 4 | σ²_D − c_D |
| REF Method A | V(rL − rR − Q_R) / 4 | σ²_R − c_R |
| closure | V(D − R) | σ²_D + σ²_R |

With positive L–R covariances the triangles are an upper and Method A a lower estimate, and
√(σ²_D,tri + σ²_R,tri) ≥ σ(D − R) ≥ √(A²_D + A²_R): all three are reported (`closure_tri`, `sigma_DR`, `closure_A`). The algebra
holds for the variance (RMS); σ_eff and the Gaussian core are not additive. Also reported: Method A without the tDiff
correction (`A_D_matched`, `A_R_matched`).

Metrics: RMS, σ_eff (half-width of the shortest interval with 68.27 % of the values), Gaussian core (`triangulation.py`).
Errors: event bootstrap (`--bootstrap` 200) with the corrections fixed.

**Output** `$TRI_WWW/<label>/thTT/triangulation_nomcp/`: `summary.csv` (one row per pair and metric) and per pair
`barBB_refRR.json` (corrections and results), `.md`, `.png` (corrections of the four channels, Method A), `_residuals.png`.

## 4. Triangulation with the MCP

### Calibrations

- **DUT and REF vs the MCP** (`calib_vs_mcp.py`, steps `calib_dut_mcp`, `calib_ref_mcp`): one calibration per (DUT bar, REF bar)
  pair, on its MCP events (at least `--min-events` 500); `--side dut` fits the DUT channels, `--side ref` the REF channels.
  Alternating fit: channel L, R = walk pol1(E) + 12-bin qT1 lookup per run; MCP = quadrature walk + lookup in `delta`. 5-fold
  (fold = entry % 5). Both sides also fit the Method A residual of the pair, pol3(eL/eR) + lookup in the mean phase (not in
  qT1L − qT1R: that is the fine time of tL − tR itself). Per pair because each pair has its own offset (signal path lengths):
  with one offset per bar these offsets turn into a fake MCP walk.
- **Events of every step**: every DUT and REF channel above 0.8 × the peak of its energy distribution (peak per pair, searched
  in the 1–75 % range). Below it t − M is shifted and much wider.
- **MCP** (`calib_mcp.py`): fit of M − (D+R)/2 with these D, R, all bars and REF bars of the label pooled (median of each sample
  removed): walk `t0 + sqrt((a/A)² + (b/√A)² + c²)` (A = amplitude / 100 ADC; `--mcp-walk quad`), events beyond 3·MAD dropped,
  plus a lookup in `delta`. t0 absorbs the fixed ~145 ns delay of t192; c and t0 are almost degenerate, so only the curve is
  meaningful, not a, b, c separately. Fold f uses the fold-f DUT/REF fits.
- **`mcpCalib`**: the MCP does not depend on the DUT OV, so a group can use the MCP calibration of a group at 3 V, where DUT and
  REF are better references. The triangulation reports both (`nominal` = `mcpCalib`, `own_mcp` = the group's own).
- Older scheme, `--scheme dutref`: DUT–REF calibrations from the events without MCP (`calib_dutref.py`), output
  `triangulation_dutref/`.

### Triangle (`mcp_triangulation.py`)

- Events: one sample per DUT bar × REF bar, with a good MCP pulse and the trigger in time (|t192 − tL − peak| < `--t192-window`,
  3 ns). `--mcp-min-amp` raises the amplitude cut (output in `triangulation_amp<ADC>/`), `--outlier-cut N` drops events beyond
  N σ_eff in D−R, D−M or R−M.
- D = DUT tAve, R = REF tAve, M = MCP: σ_D² = [V(D−R) + V(D−M) − V(R−M)] / 2, and the same for σ_R and σ_M. With the MCP as
  reference it also gives σ_L, σ_R and ρ(tL, tR) of DUT and REF. Method A on the same events. The MCP is read by another
  system, so the TOFHIR ASIC common mode enters only D−R.
- Each event is corrected with the fold fit it did not enter; bootstrap on the events with the calibrations fixed.
- Selection and MCP table must have the same `chain_sig` (same reco files), otherwise the scripts stop.
- Output per sample: `summary.md`, `results.json`, `residuals*.png`, `bootstrap.png`; per label `summary.csv`.

## 5. MCP reconstruction (`mcp_reco.py`, step `mcpreco`)

- Digitizer (`--source h4daq`): H4DAQ `dataTree/<run>/<spill:04d>.root`, V1742 group 0 at 5 GS/s: MCP on ch1, common 160 MHz
  clock on ch3. Scope: `--source scope` (LeCroy files).
- Default `--mcp-method template --clock-method multiedge`: templates of the clock period and of the MCP pulse from the first
  3000 good pulses. MCP time = template fit in −1.0…+0.6 ns around the 50 % point (`--mcp-window`). Every rising clock edge is
  template-fitted and t_j = t0 + j·T fitted with a line (edges more than 150 ps off dropped; `--clock-nedges N` uses the N
  nearest edges). `delta` = t_MCP − line at the nearest edge. Alternative: `--mcp-method cfd --clock-method edge` (CFD at 50 %,
  single clock edge). `--name` writes a variant next to `mcp_hits.npz`.
- Matching: spill N ↔ reco file `N_e.root`; ch192 times and H4DAQ event times aligned with a linear map (nearest neighbour,
  ±300 µs).
- MCP time in the TOFHIR frame: t192 (~0.7 ns jitter) selects the clock cycle, `delta` gives the time inside it. With
  u = (t192 − delta) mod T and c the circular mean of u: `t_mcp = t192 − c − wrap(u − c)`, valid while the t192 jitter ≪ T/2.
- Good pulse: amplitude > 100 ADC, not saturated (minimum > 20 ADC), with a time and a clock phase.
- Plots in `$TRI_WWW/<label>/mcp_reco/`: `mcp_reco.png`, `mcp_phase.png` (the (t192 − delta) mod T peak, match residual and
  efficiency, phase per spill), `mcp_signal.png`, `mcp_fine_time.png`, `mcp_clock.png`.
- **The reco must have ch192 in the same event as the bars**: the trigger arrives ~147 ns after the bar hits, beyond the 125 ns
  of `group_time_window = 20`, so the reco needs a wider group window.

## Caveats

- The RMS is spoiled by events with a hit from another particle (ns–µs away): use σ_eff or the core, or `--outlier-cut 5`.
- With the MCP the samples are small (trigger on ~2 % of the TOFHIR events, MCP pulse on ~27 % of them, split over the
  thresholds): a few hundred events per sample, a few ps of error. The samples of one DUT bar share their MCP events.
- σ_M includes the DRS4 time base (not calibrated), the clock jitter and the MCP itself.
