# Pre-registration protocol, v1.0

**Study:** Distribution-free prediction intervals for earthquake ground motion at unseen events and stations
**Target journal:** Scientific Reports (ISSN 2045-2322)
**Written:** 2026-12-22, before any model was fitted to either dataset
**Status:** takes effect when the author approves it. Its SHA-256 is in `PROTOCOL_FREEZE.sha256`.

## 1. What was seen before this was written

- Record counts, missing values, metadata ranges, the PGA summary statistics of each flatfile, and a unit check (ITA18 SA(0.01 s)/PGA median = 1.001).
- Split sizes under the frozen seeds.
- A simulation of the calibration rule using synthetic scores placed on the real event-station pattern.
- No model was fitted to real targets, and no residual, coverage or interval width was computed on them.

## 2. Question and hypotheses

Records share earthquakes (rows) and stations (columns). Do 90% intervals stay reliable when the earthquake and the station are both new, and does calibrating on held-out events *and* held-out stations fix it?

All gates use ln PGA in regime R4 unless stated. Results for SA(0.2 s) and SA(1.0 s) are secondary.

| Gate | Statement | Passes if |
|---|---|---|
| H1 | Record-level calibration loses coverage at new events and stations | Event-balanced PICP of **both** B7 and B8 is at least 0.05 lower in R4 than in R1 |
| H2 | CES-CP is valid | Event-balanced PICP >= 0.89 **and** lower 95% bootstrap limit >= 0.87 |
| H3 | CES-CP gives better intervals than record-level calibration | Lower mean event-level Winkler score than B7 **and** B8, both Holm-adjusted p < 0.05 |
| H4 | CES-CP is not materially worse than the classical Gaussian interval | Upper 95% bootstrap limit of the Winkler ratio CES-CP / B2 <= 1.05 |
| H5 | CES-CP holds in high-hazard subgroups | Worst-subgroup event-balanced PICP >= 0.85 |

**Verdict:** the main claim is SUPPORTED only if H1, H2 and H3 all pass. H4 and H5 are reported as separate verdicts. A failed gate is reported as failed and its threshold is not changed.

## 3. Data

| | NGA-West2 (development) | ITA18 (external test) |
|---|---|---|
| File | Updated flatfile, RotD50, 5% damping, 17 Jan 2015 release | `ITA18_SA_flatfile.zip` |
| Raw rows | 21,540 | 5,778 (156 events) |
| Analysis set | **19,619 records, 561 events, 3,844 stations** | **4,779 records, 99 events, 1,382 stations** |
| M >= 6 | 5,444 records, 86 events | 1,107 records, 9 events |
| RJB <= 30 km | 3,187 records, 462 events | 998 records, 91 events |

**Filters, both sets:** complete core fields; M >= 3; 0 <= RJB <= 300 km; positive targets; lowest usable frequency <= 1 Hz.
**NGA-West2 only:** quality flags 0 or blank; first record kept for a repeated event-station pair.
**ITA18 only:** late-triggered records removed; lowest usable frequency = 1.25 x the larger horizontal high-pass corner; Vs30 is the measured value, else the flatfile's slope proxy; if RJB is missing and Mw <= 5.5, epicentral distance is used (3,273 records).
**Overlap:** an ITA18 event is removed if any NGA-West2 event lies within 1 day and 1 degree in latitude and longitude. This deliberately over-removes (52 events).

**Targets:** natural log of RotD50 PGA (primary), SA(0.2 s) and SA(1.0 s), in g.
**Predictors, all fitted models:** M, RJB, ln(sqrt(RJB^2 + 4.5^2)), ln Vs30, hypocentral depth, mechanism (SS, NF, TF). Event, station and region identifiers are never predictors.

## 4. Splits and regimes

Ten seeds (20261222 to 20261231). In each seed, events and stations are independently assigned to train 60%, calibration 20% and test 20%. Roles are frozen in `splits/splits.csv`.

| Regime | Test records | Median size per seed |
|---|---|---|
| R1 Random | Random 10% of records with non-test event and non-test station, withheld from everything | 1,263 |
| R2 Unseen event | Test event, non-test station | 2,945 |
| R3 Unseen station | Non-test event, test station | 3,176 |
| **R4 Both unseen (primary)** | Test event and test station | 732 (84.5 events) |
| R5 External | All ITA18 analysis records | 4,779 |

- Each method is fitted **once per seed and target** and scored in all five regimes, so differences between regimes are not caused by refitting.
- B2 to B8 use the full fitting block (median 11,505 records).
- CES-CP fits on train events x train stations (6,535) and calibrates on calibration events x calibration stations (724). The remaining block records are unused. It therefore trains on fewer records than its competitors, and this cost is part of the comparison.

## 5. Methods

| ID | Method | 90% interval |
|---|---|---|
| B1 | Published equation BSSA14 (Boore et al., 2014), PEER spreadsheet v5.7 coefficients, no refit | median +/- 1.645 x its published sigma(M, RJB, Vs30) |
| B2 | Linear mixed-effects regression, crossed random intercepts for event and station, maximum likelihood | +/- 1.645 x sigma_total, sigma_total^2 = tau^2 + phi_S2S^2 + phi_0^2 |
| B3 | Quantile random forest, 500 trees | 0.05 and 0.95 quantiles |
| B4 | LightGBM quantile regression | 0.05 and 0.95 quantiles |
| B5 | Ensemble of 5 neural networks with Gaussian outputs | mixture mean +/- 1.645 x mixture SD |
| B6 | Exact Gaussian process, Matern-5/2 with ARD, on a random 3,000 fitting records | +/- 1.645 x predictive SD |
| B7 | Pooled split conformal on LightGBM mean, 25% of records held out at random | absolute residual |
| B8 | Conformalized quantile regression (CQR) on LightGBM, same 25% | CQR score |
| **P** | **CES-CP: crossed event-station conformal prediction** | CQR score, Section 6 |

- **B2 fixed effects:** M, M^2, max(M - 5.5, 0), ln R, (M - 4.5) ln R, R, ln(Vs30/760), mechanism; R = sqrt(RJB^2 + 4.5^2).
- **B1 details:** regional anelastic term by event location (Italy/Japan, China/Turkey, otherwise global); no basin term. BSSA14 was developed from NGA-West2, so R1 to R4 are **not** out-of-sample for it. This will be stated wherever B1 is shown; R5 is its fair test.
- **Tuning:** B3, B4, B5, B7, B8 and P choose among four configurations by 3-fold event-grouped cross-validation inside their own fitting records, using pinball loss (B3, B4, B8, P), squared error (B7) or Gaussian likelihood (B5).
  - LightGBM: leaves {15, 31} x minimum leaf {20, 60}; 400 trees, learning rate 0.05.
  - Forest: minimum leaf {5, 15} x features per split {2, 4}.
  - Network: width {64, 128} x weight decay {1e-4, 1e-2}; two hidden layers, 200 epochs, Adam, learning rate 1e-3.
- Quantile crossings are fixed by sorting. No other tuning is allowed.

**Prespecified ablations of P** (descriptive, not gated): P-pool, same data with ordinary unweighted conformal calibration; P-event, held-out events only; P-station, held-out stations only; P-abs, absolute-residual score; P-Mw, calibration separately for M < 6 and M >= 6.

## 6. CES-CP and its guarantee

For a test pair (e*, s*), let I be the calibration events plus e*, and J the calibration stations plus s*. M_ij = 1 if event i was recorded at station j, S_ij is the CQR score, R_i = sum over j in J of M_ij, and w_ij = M_ij / R_i, so every earthquake carries equal total weight.

Some records in the I x J grid lie in the test row or column and are not in the calibration set. Their scores are set to +infinity; only their existence is used, never their target. With F(s) the weighted fraction of grid scores >= s, the interval contains every y whose score s has **F(s) > alpha**.

**Proposition 1.** Suppose the model is fitted on data independent of the I x J grid given the split, and (S_ij, M_ij) is invariant in distribution under separate permutations of I and of J. Then

E[w_e\*s\* 1{Y_e\*s\* not in C}] <= alpha E[w_e\*s\*],

that is, event-balanced coverage is at least 1 - alpha.

*Proof.* For any fixed array, the cells whose weighted upper-tail fraction is at most alpha carry at most a fraction alpha of the total weight, because they are the cells with the largest scores. So sum_ij w_ij 1{F_ij <= alpha} <= alpha sum_ij w_ij. The weights and tail fractions are equivariant under row and column permutations, so every cell has the same expectation on each side, and the inequality holds for the cell (e*, s*). Replacing unused scores by +infinity can only raise F, which only enlarges the interval. QED

**Scope of the claim**
- In R4, random role assignment makes the invariance hold by design, conditional on the dataset.
- For future earthquakes it is an assumption. In R1, R2, R3 and R5 the same rule is applied with **no guarantee claimed**.
- Coverage is averaged over events. It is not guaranteed for one earthquake or one magnitude range.
- The proof uses a standard exchangeability argument. We claim the crossed event-station construction and its evaluation, not new general theory.

**Simulation check** (`checks/sim_theorem.py`, 180 replicates): event-balanced coverage was 0.906 to 0.932 across 12 blocks, with at most 0.28% infinite intervals. P-pool also stayed near nominal (0.893 to 0.913), so most of the benefit is expected to come from the crossed hold-out, not from the weighting.

## 7. Metrics

- **PICP, event-balanced (primary):** coverage weighted by w = 1/(1 + number of records of the test event at calibration stations), the weights in Proposition 1. In R5 every event has equal weight. Record-level PICP and simple event-mean PICP are also reported.
- **MPIW:** mean width in ln units. **Winkler interval score** at alpha = 0.10, lower is better.
- **Worst-subgroup PICP:** the lower of M >= 6.0 and RJB <= 30 km. Their intersection is reported with its counts.
- Infinite intervals are counted and reported. For MPIW and Winkler they are replaced by the range of the training target, for every method.
- Point accuracy (RMSE, bias) is descriptive.

## 8. Statistics

- **Unit of analysis:** the held-out event. Each event's score is averaged over its records within a seed, then over the seeds in which it was tested (428 distinct events in R4). Seeds are never treated as independent samples.
- **Tests:** Friedman test over the 9 methods, then two-sided Wilcoxon signed-rank tests of P against each of the 8 baselines, Holm-adjusted over 8, at 0.05. If Friedman is not significant, H3 fails.
- **Station-level repeat:** the same tests with the held-out station as the unit; primary for R3, supportive for R4.
- **Confidence intervals:** 2,000 two-way bootstrap resamples of events and stations, percentile 95%.
- Secondary targets and regimes are adjusted within their own family of 8 and labelled secondary.
- Events that share stations are not fully independent, so Wilcoxon p-values are approximate. The two-way bootstrap is the check on this.

**R5 sensitivity analyses:** Italian events only; excluding 675 records at stations within 0.5 km of an NGA-West2 station; excluding records with substituted distance.

## 9. Closest work and what is new

| Work | What it does | What this study adds |
|---|---|---|
| Sreenath, Gatti & Jehel, arXiv 2508.19031 | Interpretable neural model; event-level split; variance components | Per-prediction intervals; held-out stations; coverage |
| Gong & Zhao, Sci. Rep. 16, 15653 (2026) | XGBoost inelastic spectra; **event-level 8:1:1 split**; tau, phi, sigma | Held-out stations; interval coverage. Their split is not leaky and must not be described as such |
| Feng, Zhu & Lu (QuakeFormer), arXiv 2412.00815 | Transformer; unseen events and unseen sites | Calibrated intervals; both unseen together, with a guarantee |
| Lunde et al., arXiv 2606.11136 | Conformal prediction for jointly exchangeable node pairs with missingness | Two different unit types; event-balanced weights; test row and column handled when unobserved |
| Shao & Zhang, arXiv 2305.11640 | Conformal matrix-entry prediction under arbitrary missingness | Covariate-based split calibration for a new row **and** new column |
| Lee, Barber & Willett, arXiv 2306.06342 | Conformal prediction for one grouping factor | Two crossed grouping factors |
| **Our Paper 3**, MLWA-D-26-02632 (under review) | Battery life; one grouping factor (cell); adapts using labelled target cells; jackknife+ | Earthquakes; two crossed factors; no target labels, no adaptation; different data, rule and proposition |

Paper 3 will be cited and declared to the editor as related work under review.

## 10. Data terms, release and conduct

- **NGA-West2** is copyright 2013 The Regents of the University of California, all rights reserved, supplied "as is", with acknowledgement of PEER requested. We found no redistribution licence. We release no flatfile, cleaned table or target value: only record numbers with split roles, code, and download instructions. Cite Ancheta et al. (2014), doi:10.1193/070913EQS197M, and PEER Report 2013/03.
- **ITA18** is CC BY 4.0. Cite the flatfile and Lanzano et al. (2019), doi:10.1785/0120180210.
- Code is hashed before the confirmatory run. The run is executed once; a crash may be resumed, not re-tuned.
- Any change after approval is a dated amendment, saying whether results had been seen. Analyses not listed here are labelled exploratory.
- Use of AI tools will be disclosed as the journal's policy requires at submission.
- Compute: this desktop only (8 cores, 31.1 GiB RAM), at most 8 threads, no GPU.
