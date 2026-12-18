# Conformal adaptive martingales (CAM) — reproducibility code

Code and results for the paper *Conformal adaptive martingales for distribution-free change detection*
(A. Laurenzi, M. Borrotti, D. Demaria, V. Zippo). Section, table and figure numbers refer to the version submitted
in December 2026 and to its Supplementary Material (Appendices A-H).
Every table, figure and simulation number in the paper is produced by the scripts in this folder, and the
stored results in `results_*/` reproduce them exactly.

## Requirements

Python 3.13 with the versions in `requirements.txt` (tested: numpy 2.5.3, pandas 3.0.5, scipy 1.18.1,
matplotlib 3.11.2). Random numbers come from `numpy.random.default_rng` with seeds derived from the scenario
names, so every run is deterministic; other library versions may change results in the last digits.
R with the package `cpm` (2.3) is needed only for the optional check `cpm_check.R`.
All scripts are run from this folder and use all available cores (`multiprocessing`).

## 1. Regenerate the tables and figures from the stored results (a few minutes)

```bash
pip install -r requirements.txt
python make_figs.py        # Figures 1-2 and H.1-H.2 (in-control ARL, heatmap, summary, burn-in); Tables H.1 and H.3; summary.json
python make_gamma.py       # Figure F.1 and Table F.1 (delay vs threshold)
python make_curves.py      # ARL0 = 500 recalibration (Section 5.1, Appendix H.1) and in-control curves
python make_ar1.py         # AR(1) check quoted in Section 6 (ar1.tex)
python make_extended.py    # Table H.2 (60 scenarios) and the numbers of Section 5.4
SDD_DATA=path/to/Sensorless_drive_diagnosis.txt python make_sensor.py   # Table 1 and the numbers of Section 5.5
python theory_table.py     # Table E.1 (numerical check of the delay theorem)
python theory_constants.py # Table C.1 and the constants of Section 4.5 and Appendix C (D*, I/D*, gain of learning)
```

Outputs are written to `paper_outputs/img` and `paper_outputs/tables`.

To check that the stored results come from this code, `verify_sample.py` recomputes from scratch the calibrated
threshold of CAM, nine cells of the main study and of the extended grid, two triples of the sensor benchmark
(if `SDD_DATA` is set) and 1,600 crossing times of Appendix E, and compares them with the stored values
(about 5 minutes on 2 cores; every line should end with `equal: True`).

```bash
SDD_DATA=path/to/Sensorless_drive_diagnosis.txt python verify_sample.py
```

## 2. Map from the paper to the code

| Paper | Script that produces the results | Results | Table/figure script |
|---|---|---|---|
| Table C.1 (drift of the initial bets) | `theory_constants.py` | printed | — |
| Section 4.5 and Appendix C: D\*, I/D\*, D\* / best initial bet | `theory_constants.py` | printed | — |
| Section 5.2, Figure 1 (in-control ARL) | `full2.py incontrol` | `results_full2/incontrol_*.csv` | `make_figs.py` |
| Section 5.3, Figure 2, Figure H.1, Table H.1 (24 scenarios, n = 800, 400) | `full.py`, `full7.py main` (CPM-CvM) | `results_full*/`, `results_cvm/` | `make_figs.py` |
| Section 5.4, Table H.2 (36 further scenarios) | `run_extended.py` | `results_extended/` | `make_extended.py` |
| Section 5.5, Table 1 (sensor data) | `run_sensor.py` | `results_sensor/` | `make_sensor.py` |
| Two scores or four bets (Section 5.6, Appendix H.4) | `full4.py` | `results_scores_n800/` | numbers in `summary.json` |
| CAM-fixed ablation (Section 5.3, Appendix H.2) | `ablation.py` | `results_ablation/` | numbers in `summary.json` |
| Comparison with the oracle (Section 5.6, Appendix H.5, Table H.3) | `full.py` (oracle cells) | `results_full*/` | `make_figs.py` |
| Burn-in size, late changes (Section 5.6, Appendix H.6, Figure H.2) | `full2.py burnin late`, `full3.py` (OKC), `full7.py burnin` | `results_full2/` | `make_figs.py` |
| Appendix E, Table E.1 | `theory_check.py` | `results_theory/oracle_delays.csv` | `theory_table.py` |
| Appendix F, Figure F.1, Table F.1 (delay vs threshold) | `full6.py run` | `results_gamma/` | `make_gamma.py` |
| ARL0 = 500 recalibration (Section 5.1, Appendix H.1) | `full9.py traj curves arl500` | `results_curves/` | `make_curves.py` |
| AR(1) in-control data (Section 6) | `full8.py ar1` | `results_extra/ar1.csv` | `make_ar1.py` |
| Sensitivity to the constants (Appendix G) | `sens_v2.py` | `results_sensitivity/sensitivity_v2.csv` | — |
| CPM with splits over the whole sequence (Appendix G) | `cpm_allsplits_run.py` | `results_cpm_allsplits/` | — |
| Check of the CPM statistics against the R package `cpm` | `cpm_check_make.py`, `cpm_check.R` | printed | — |
| Validation of the OKC port against Wei & Xie (Appendix G) | `okc_validate.py` (`okc_md.py`) | `okc_validation.json` | — |

Method names in the code and in the paper: `CAM-4` = CAM; `CAM` = CAM-2; `B&R mixture` = BR-mix;
`cpm-Lepage` = CPM-Lepage; `cpm-CvM` = CPM-CvM; `OKC` = OKC.

## 3. Full reproduction from scratch

The full study takes many hours on a small machine. Run in this order (each script documents its stages):

```bash
# main study (Section 5.3): calibration to the common target, 24 scenarios, collection
CAM_NBURN=800 CAM_OUT=results_full python full.py calibrate
CAM_NBURN=800 CAM_OUT=results_full python full.py evaluate
CAM_NBURN=800 CAM_OUT=results_full python full.py collect
CAM_NBURN=400 CAM_OUT=results_full_n400 CAM_OKC_B=25 CAM_OKC_N=15 python full.py calibrate   # then evaluate, collect
CAM_NBURN=800 CAM_OUT=results_full python full7.py main          # CPM-CvM (also with CAM_NBURN=400)
CAM_NBURN=800 CAM_OUT=results_full python ablation.py            # CAM-fixed
python full2.py incontrol ; python full2.py late ; python full2.py burnin ; python full2.py collect
python full3.py ; python full7.py burnin ; python full7.py collect
python full4.py calibrate ; python full4.py evaluate ; python full4.py collect
python full6.py run ; python full6.py collect
python full9.py traj ; python full9.py curves ; python full9.py arl500 ; python full9.py collect
python full8.py ar1
python sens_v2.py
# Section 5.4 and 5.5
CAM_NBURN=800 python run_extended.py ; CAM_NBURN=400 CAM_OKC_B=25 CAM_OKC_N=15 python run_extended.py
SDD_DATA=... CAM_NBURN=800 python run_sensor.py ; SDD_DATA=... CAM_NBURN=400 CAM_OKC_B=25 CAM_OKC_N=15 python run_sensor.py
# Appendix E
python theory_check.py 1000 results_theory/oracle_delays.csv
```

Then run the scripts of Section 1.

## 4. Contents

| File | Content |
|---|---|
| `cam_grid6.py` | Core library: online randomised conformal p-values; CAM components (initial bets, method-of-moments Beta fit with clipping, cap and shrinkage, switching level gamma0 = 10, return rule delta0 = 0.01); BR-mix; CPM-Lepage; oracle CUSUM; data generators; calibration by bisection; delay measures. |
| `pilot2.py`, `pilot.py` | Four-component CAM (`CAMMulti` with the U-shaped and central components) and the Python port of the online kernel CUSUM of Wei & Xie (`OKCStable`). |
| `cpm_cvm.py` | Change-point model with the Cramér–von Mises statistic (Ross & Adams, 2012). |
| `full.py` | Common protocol: scenarios, methods, calibration to the common target ARL, main study. |
| `full2.py` … `full9.py`, `ablation.py`, `sens_v2.py` | Further experiments of Section 5 and the appendices (see the table above). |
| `run_extended.py`, `run_sensor.py`, `theory_check.py` | Section 5.4, Section 5.5, Appendix E. |
| `make_*.py`, `theory_table.py`, `theory_constants.py` | Tables, figures and numbers of the paper. |
| `verify_sample.py` | Recomputes a sample of the stored results from scratch. |
| `cpm_check*.{py,R}`, `cpm_allsplits*.py`, `okc_md.py`, `okc_validate.py` | Checks of the competitor implementations. |

Notes.
- The common target ARL (1,626.1 for n = 800, 1,622.6 for n = 400; 1,600.8, 1,597.7 and 1,617.6 in the
  burn-in study) is the realised ARL of CAM-2 at its design threshold gamma = 200 in the original version of the
  study; it is fixed in `full.py` and `full2.py`, and every method, CAM-2 included, is calibrated to it.
- The sensor benchmark needs `Sensorless_drive_diagnosis.txt` from the UCI Machine Learning Repository
  (Bator, 2013, doi:10.24432/C5VP5F); it is not redistributed here.
- Some modules define methods that the paper does not report (`MixturePower` in `cam_mixture.py`, BR-rich and
  SR-CUSUM in `ablation.py`, the additional scenarios of `full8.py`); they are calibrated or run by the same
  scripts but play no role in the paper.
