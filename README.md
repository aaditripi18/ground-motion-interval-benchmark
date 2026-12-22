# Reliability benchmark of 90% ground-motion prediction intervals

Code, protocol, split indices and aggregated results for the manuscript *Most 90% ground-motion prediction intervals
under-cover at unseen earthquakes and stations and in a new region* (A. Tripathi and P. Krishnamoorthy).

Nine ways of building 90% intervals for PGA, SA(0.2 s) and SA(1.0 s) are fitted once per seed on NGA-West2 and scored in
five regimes: random records (R1), unseen earthquakes (R2), unseen stations (R3), both unseen (R4, primary) and the
ITA18 dataset (R5).

## Main results

Event-balanced coverage of 90% intervals for PGA, in percent:

| Method | R1 | R4 | R5 (ITA18) |
|---|---|---|---|
| BSSA14 | 85.5 | 84.9 | 76.1 |
| Mixed-effects | 86.7 | 86.8 | 78.1 |
| Quantile forest | 91.4 | 89.1 | 79.7 |
| LightGBM quantile | 83.3 | 78.8 | 66.3 |
| Neural ensemble | 88.3 | 85.0 | 73.5 |
| Gaussian process | 87.9 | 85.3 | 76.5 |
| Split conformal | 86.7 | 76.9 | 61.3 |
| CQR | 88.2 | 83.4 | 71.0 |
| CES-CP (events and stations held out) | 93.2 | 90.8 | 80.7 |

BSSA14 was developed from NGA-West2, so only its R5 result is out-of-sample.

Pre-registered gates (PGA, R4 unless stated; full wording in `PROTOCOL.md`):

| Gate | Result | Verdict |
|---|---|---|
| H1: both record-level conformal methods lose at least 5 points from R1 to R4 | split conformal 9.8, CQR 4.7 | **Fail** |
| H2: CES-CP coverage at least 89%, lower 95% limit at least 87% | 90.8% (87.6-93.3) | Pass |
| H3: CES-CP interval score better than split conformal and CQR | 3.65 against 4.11 (Holm P = 1.0) and 3.62 | **Fail** |
| H4: score not materially worse than the mixed-effects Gaussian interval | ratio 0.95 (0.88-1.02) | Pass |
| H5: coverage at least 85% in the worse high-hazard subgroup | 90.7% | Pass |

The pre-registered main claim (H1, H2 and H3 all pass) is **not supported**. The study is presented as a benchmark, a
decision made after the PGA results were seen. That decision, and the correction of a wrong damping file, are recorded
in `AMENDMENTS.md`.

The protocol was hashed before any model was fitted to real targets. It was not deposited in a public registry.

## Contents

```
PROTOCOL.md, AMENDMENTS.md        protocol v1.0 and the three dated amendments
*_FREEZE*.sha256                  hashes recorded before the run and after amendment A2
src/xlsx_to_csv.py                convert the PEER workbook to CSV
src/prepare_data.py               filters, overlap removal and split roles
src/bssa14.py                     published BSSA14 equation
src/run.py                        all methods, one task per seed and target
src/analyze.py                    metrics, tests, bootstrap intervals and gates
splits/splits.csv                 NGA-West2 record sequence number, roles and regime for ten seeds
results/out/                      aggregated results: metrics, tests, confidence intervals, gates
explore/                          exploratory analyses made after the results were seen
checks/                           unit tests, split checks and the simulation of the calibration rule
paper/make_figures.py             Figures 1-5
```

`AMENDMENTS.md` was extended after the second hash file was written (amendment A3), so its current hash differs from
the ones listed. `src/prepare_data.py` differs from its hash in `PROTOCOL_FREEZE.sha256` because amendment A2 corrected
the damping file path; its current hash is in `CODE_FREEZE_A2.sha256`. The hash files also list the cleaned tables, which are not included here.

## Data

No flatfile, cleaned table or record-level prediction is included, because those contain NGA-West2 values.

- **NGA-West2** is copyright of The Regents of the University of California. Download
  [part 1 of the updated flatfiles](https://apps.peer.berkeley.edu/publications/ngawest2_files/Updated_NGA_West2_flatfiles_part1.zip)
  from PEER and use the **d050** workbook (5% damping; `d005` is 0.5%).
- **ITA18** is CC BY 4.0, https://doi.org/10.13127/ita18/sa_flatfile. Download
  [ITA18_SA_flatfile.zip](https://shake.mi.ingv.it/ita18-flatfile/ITA18_SA_flatfile.zip).

Checksums of the downloaded files are in `data_raw/SHA256SUMS.txt`.

## Reproduce

Python 3.12 on a CPU. Run everything from the repository root.

```bash
pip install -r requirements.txt
mkdir -p data_raw/ngaw2/x data_raw/ita18/x data_clean
# unzip the d050 workbook into data_raw/ngaw2/x and the ITA18 archive into data_raw/ita18/x, then:
python src/xlsx_to_csv.py data_raw/ngaw2/x/Updated_NGA_West2_Flatfile_RotD50_d050_public_version.xlsx data_raw/ngaw2/x/d050.csv
python src/prepare_data.py
python checks/check_splits.py
for t in grad cross lme learners; do python checks/unit_tests.py $t; done
python src/run.py results --procs 4          # 30 tasks; finished tasks are skipped on restart
python src/analyze.py results results/out
python explore/transfer.py
python explore/share_better.py
python explore/normality.py
python paper/make_figures.py
```

`src/run.py --tasks 0:pga` runs a single seed and target.

## Licence and citation

The code is under the MIT licence. Please also cite the NGA-West2 database (https://doi.org/10.1193/070913EQS197M) and
the ITA18 flatfile and model (https://doi.org/10.1785/0120180210).
