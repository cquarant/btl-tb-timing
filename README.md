# btl-tb-timing

Time resolution of BTL modules at the September 2025 test beam (CERN SPS H8). For each DUT bar × REF bar pair it measures
the resolution of the average time tAve = (tL+tR)/2 of the DUT and REF bars by triangulation:

- **without the MCP**: DUT – REF only, with DUT and REF calibrated against each other (`dutref_triangulation.py`);
- **with the MCP** as third time reference: DUT – REF – MCP (`mcp_triangulation.py`);

and compares it with Method A, σ(tL−tR)/2, on the same events. How the selection, the calibrations and the estimators work is
described in [docs/method.md](docs/method.md); a sketch of the setup is in `docs/TB_ref-dut.png`.

The input is on the group EOS area `/eos/cms/store/group/dpg_mtd/comm_mtd/TB/MTDTB_H8_Sep2025/`: TOFHIR reco files, and for
the MCP the H4DAQ digitizer or LeCroy scope files. The code does not need Lab5015Analysis.

## 1. Requirements and installation

- lxplus9 (AlmaLinux 9) with the default `python3`: it has ROOT, numpy, scipy, matplotlib, pandas and uproot. No setup script.
- Read access to the group EOS area above (CMS account), and space on your own EOS for the outputs (up to ~10 GB per group).
- Optional: a CERN personal website on `/eos/user/<u>/<user>/www`, to browse the plots.

```bash
git clone https://github.com/cquarant/btl-tb-timing.git
cd btl-tb-timing
python3 mcp_selfcheck.py          # quick check on synthetic data, no input files
```

## 2. Output paths

The outputs go to four folders, set by environment variables. The defaults are in your own EOS and AFS work space, so you
can also leave them alone:

| variable | default | content |
|---|---|---|
| `TRI_NPZ` | `/eos/user/<u>/<user>/btl-tb-timing/npz` | selected events (`.npz`) and MCP tables, per label (~0.5 GB per run) |
| `TRI_WWW` | `/eos/user/<u>/<user>/www/btl-tb-timing` | plots, calibrations (json) and results (`summary.csv`), per label |
| `TRI_ENERGY_CALIB` | `/eos/user/<u>/<user>/btl-tb-timing/energy_calibrations` | energy intercalibrations (section 4) |
| `TRI_CONDOR_WORK` | `/afs/cern.ch/work/<u>/<user>/btl-tb-timing_condor` | HTCondor DAG and job logs |

To change them, put the exports in your `~/.bashrc`, for example:

```bash
export TRI_NPZ=/eos/user/${USER:0:1}/$USER/TB2025/npz
export TRI_WWW=/eos/user/${USER:0:1}/$USER/www/TB2025
```

`submit_groups.py` passes them to the condor jobs. If `TRI_WWW` is in your website, the plots are browsable there; an
`index.php` (plot gallery) in the folder above `TRI_WWW` is copied into every plot folder.

## 3. The cfg: one cfg = one analysis

A cfg describes a group of runs taken with the same settings; its runs are merged into one sample. Choose the runs in
[logbook_groups/groups.md](logbook_groups/groups.md): the logbook grouped into sets of runs with the same DUT, REF, MCP readout,
OV, thresholds and delays (group `G` → cfg `G<G>_Vov<OV>.cfg`). Then copy the closest example and edit it:

- `cfg/G58_Vov3.00.cfg`: group without MCP;
- `cfg/G72_Vov3.00.cfg`: group with the MCP read by the digitizer; `cfg/G62_Vov3.00.cfg`: MCP read by the scope.

The fields to edit:

| field | meaning |
|---|---|
| `label` | name of the analysis and of its output folders. A new name for every new cfg: outputs with the same label are overwritten |
| `runs` | runs to merge (`4306 4307`, also ranges `4306-4310`). Merge only runs of the same group |
| `vov`, `threshold` | OV of the DUT and threshold (ith1) to analyse |
| `mcp` | `yes` / `no`: with or without the MCP |
| `mcpSource` | `h4daq` (digitizer, default) or `scope`: where the MCP was read (column MCP of `groups.md`) |
| `mcpCalib` | label whose MCP calibration is applied in the triangulation (default: its own). Its cfg must be in `cfg/` and have run `calib_mcp` |
| `discCalibration` | discriminator calibration of the DAQ configuration (`.../TOFHIR/configs/config_<CONF>.00/disc_calibration.tsv`, CONF of `groups.md`) |
| `interCalibration`, `interCalibration_ref` | energy intercalibration of the DUT and of the REF module (section 4) |

The other fields (channel mapping, ASICs, binning, `minEnergiesFileName`) change only with another DUT module or ASIC. Comments
must be on their own line.

## 4. Energy intercalibration

`interCalibration` is the TOFHIR intercalibration file of the DUT module at the OV and threshold of the cfg, either:

- an absolute path: the official files are in `/eos/cms/store/group/dpg_mtd/comm_mtd/TB/MTDTB_H8_Sep2025/TOFHIR/IntercalibFactors/`
  (which one to use: https://twiki.cern.ch/twiki/bin/viewauth/CMS/MTDTB202509CERN);
- a path relative to `$TRI_ENERGY_CALIB`, e.g. `G73_Vov2.00/TOFHIR_calibration_factors.csv`, for factors you make yourself
  (or copy there following the twiki). This is what the cfg of G73–G76 (OV ≠ 3 V) use.

To make them, once per group and before running the analysis (a few minutes):

```bash
python3 energy_calibration.py --cfg cfg/G73_Vov2.00.cfg      # -> $TRI_ENERGY_CALIB/G73_Vov2.00/TOFHIR_calibration_factors.csv
```

The default `--lo` (light-output factors) and `--sensor-module` are those of FE4587: change them for another DUT.

## 5. Running the analysis

The analysis is a chain of steps; each one reads the files of the previous ones and writes its own, so any subset can be run
again. The cfg key `mcp` decides which steps apply; the others are skipped:

| step | script | without MCP | with MCP |
|---|---|---|---|
| `presel` | `preliminary_selection.py`: reco → selected events | ✓ | ✓ |
| `mcpreco` | `mcp_reco.py`: MCP time from the waveforms | | ✓ |
| `calib_energy` | `calib_energy.py`: energy vs QDC integration time | ✓ | ✓ |
| `calib_dut_mcp`, `calib_ref_mcp` | `calib_vs_mcp.py`: DUT and REF time calibrations vs the MCP | | ✓ |
| `calib_mcp` | `calib_mcp.py`: MCP time calibration | | ✓ |
| `triangulation` | `dutref_triangulation.py` (no MCP) or `mcp_triangulation.py` (MCP) | ✓ | ✓ |

All commands are run from the repository folder; `--help` of each script lists its options.

### Locally

```bash
python3 run_pipeline.py --cfg cfg/G58_Vov3.00.cfg                         # all the steps
python3 run_pipeline.py --cfg cfg/G58_Vov3.00.cfg --steps triangulation   # only some steps (the others must be done)
python3 run_pipeline.py --cfg cfg/G58_Vov3.00.cfg --refs 7 8 --bars 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
```

`--refs` (default 4 5 7 8 9 10 11 12) are the REF bars, `--bars` (default 10–14, the bars under the MCP) the DUT bars.
Without the MCP every bar can be analysed. Example: G58, one REF bar, all the steps: about 6 min and 3 GB of RAM. Use condor
for `presel` and `mcpreco` of large groups.

**Data with the MCP, analysed without it** (DUT and REF calibrated against each other): after `presel` and `calib_energy`,

```bash
python3 dutref_triangulation.py --label G72_Vov3.00 --vov 3 --threshold 20
```

writes `triangulation_nomcp/` next to the MCP results without touching them. Alternatively, copy the cfg with another `label`
and `mcp no`: a separate analysis with its own `presel` and `calib_energy`.

The step scripts can also be run directly with `--label` instead of the cfg, for options that `run_pipeline.py` does not have
(walk degree, bootstrap replicas, MCP amplitude cut, …). Use a different `--out` to keep the nominal results.

### On HTCondor

```bash
python3 submit_groups.py cfg/G72_Vov3.00.cfg cfg/G73_Vov2.00.cfg     # several groups, all the steps
python3 submit_groups.py cfg/G7*.cfg --steps triangulation           # only some steps
python3 submit_groups.py cfg/G58_Vov3.00.cfg --dry-run               # writes the DAG, submits nothing
```

It builds one DAG: per cfg, `presel` (one job per REF bar) and `mcpreco` in parallel, then the other steps in the order of the
table. The triangulation also waits for the `calib_mcp` of its `mcpCalib` group if that group is in the same submission
(otherwise it must already exist). The jobs use the default `--refs` and `--bars`.

- One submission at a time: the DAG has a fixed name (`--dag` to change it).
- The jobs run the scripts of this folder: do not edit them while the DAG runs.

Monitoring, with `W=$TRI_CONDOR_WORK`:

```bash
condor_q                                   # summary; condor_q -nobatch: one line per job
tail $W/groups.dag.dagman.out              # Done / Queued / Failed counts
cat $W/log/G73_Vov2p00_mcpreco.{out,err}   # job logs ('.' of the label becomes 'p')
condor_q -hold                             # held jobs and reason; then condor_release <JobId>
condor_rm <DAGMan JobId>                   # stops the DAG and all its jobs
```

After a failure (each job is retried once) DAGMan writes `groups.dag.rescue001`; fix the problem and resume with
`cd $W && condor_submit_dag groups.dag` (no `-f`).

### What to rerun after a change

| change | rerun |
|---|---|
| runs, reco files, energy intercalibration | everything from `presel` (and `mcpreco` if the runs change) |
| MCP reconstruction | `mcpreco calib_dut_mcp calib_ref_mcp calib_mcp triangulation` |
| energy correction | `calib_energy` and all the later steps |
| DUT/REF calibration options | `calib_dut_mcp calib_ref_mcp calib_mcp triangulation` |
| MCP amplitude cut, bootstrap, `mcpCalib` | `triangulation` |
| `calib_mcp` of a group used as `mcpCalib` | `triangulation` of every group that uses it |

## 6. Results

In `$TRI_WWW/<label>/`:

```
preselection/refNN/       energy and ToT spectra with the cuts, REF bar and DUT bars
mcp_reco/                 MCP reconstruction checks (with MCP)
thTT/calib_energy/        energy correction
thTT/calib_dut_mcp/  thTT/calib_ref_mcp/  thTT/calib_mcp/      time calibrations (with MCP)
thTT/triangulation/       results with the MCP: summary.csv + one folder per sample
thTT/triangulation_nomcp/ results without the MCP: summary.csv + json, md, png per pair
```

`summary.csv` has one row per DUT bar, REF bar and metric (`rms`, `eff` = σ_eff, `core` = Gaussian core), with every estimator
and its bootstrap error; with the MCP, block `nominal` uses the `mcpCalib` calibration and `own_mcp` the group's own.
Use σ_eff or the core: the RMS is spoiled by events with a hit from another particle. The estimators are described in
[docs/method.md](docs/method.md).

## 7. Self-checks

```bash
python3 mcp_selfcheck.py                     # mcp_reco.py on synthetic waveforms
python3 corrections.py                       # walk + phase corrections
python3 calib_energy.py --selfcheck
python3 calib_vs_mcp.py --selfcheck
python3 dutref_triangulation.py --selfcheck  # the four estimators give back the true resolutions
```

## Files

| file | content |
|---|---|
| `run_pipeline.py`, `submit_groups.py`, `condor_step.sh` | run the steps of one cfg locally / of several cfg on HTCondor |
| `preliminary_selection.py` | `presel`: TOFHIR reco → selected events (`.npz`) |
| `mcp_reco.py` | `mcpreco`: MCP and clock waveforms → MCP times |
| `calib_energy.py`, `calib_vs_mcp.py`, `calib_mcp.py`, `calib_dutref.py` | calibration steps |
| `dutref_triangulation.py`, `mcp_triangulation.py` | triangulation without / with the MCP |
| `energy_calibration.py`, `lab5015/` | energy intercalibration (`lab5015/`: copy of the Lab5015Analysis macro) |
| `tri_io.py`, `triangulation.py`, `corrections.py` | input layer and paths, resolution metrics, time-walk and phase corrections |
| `cfg/` | one cfg per analysis (`G*` groups, `R*` single runs), single-run cfg `run*.cfg`, `minEnergies_*.txt` |
| `logbook_groups/` | the test beam logbook grouped into run groups (`groups.md`, `groups.csv`). The logbook itself is not in the repository: to remake them, put its csv export here as `logbook_2026-12-01.csv` and run `python3 group_runs.py` |
| `docs/` | description of the method, sketch of the setup |
