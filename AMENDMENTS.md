# Amendments and implementation notes

## A1, 2026-12-22, before any model was fitted to real targets

**Seen so far:** unit tests and a 4-seed full-pipeline rehearsal on synthetic targets only (`results_synth/`). In that rehearsal H1, H3 and H4 failed, and H2 and H5 passed. No gate, threshold, split, metric, test or method definition was changed as a result.

**Software:** Windows Application Control blocks the PyTorch and scikit-learn binaries on this PC. The policy was left in place.
- B3 is a quantile regression forest (leaf co-membership weights over all fitting records) on 500 LightGBM random-forest trees. Each tree uses a 63.2% subsample without replacement instead of a bootstrap sample.
- B5 and B6 are NumPy implementations. Their gradients were checked against finite differences.

**Details the protocol left open**
- B5: batch size 256; inputs and target standardized; one network per configuration during tuning.
- B6: 100 Adam steps (rate 0.1) on the marginal likelihood, starting from unit length scales.
- B7 and B8 use the same random 25% calibration records.
- B1 regions are latitude/longitude boxes given in `src/run.py`.
- An exact tie F(s) = alpha counts as not covered, with a 1e-9 rounding tolerance.
- P-event and P-station weight each group equally and place one unseen group at +infinity.
- Infinite intervals are replaced by the range of the fitting-block target.

## A2, 2026-12-22, AFTER all results had been seen: wrong damping file corrected

**Error:** `src/prepare_data.py` read the NGA-West2 file `d005`, which holds 0.5% damped spectra. The protocol specifies 5% damping, which is file `d050`. ITA18 was already at 5%.
**How it was found:** BSSA14 coverage was implausibly low for SA(0.2 s) and SA(1.0 s) (0.73 to 0.76), with a bias of about 0.6 ln units.
**Effect:** only the NGA-West2 SA(0.2 s) and SA(1.0 s) targets were wrong. Records, predictors, splits and PGA are identical in both files, so the primary PGA results and all gates H1 to H5 are unaffected and were not rerun.
**Fix:** one path changed in `src/prepare_data.py`. The 20 spectral tasks were rerun with unchanged `src/run.py` and `src/analyze.py`. The wrong outputs are kept in `superseded_wrong_damping/` and must not be reported as results.
**PGA outcome already known at this point:** H1 fail, H2 pass, H3 fail, H4 pass, H5 pass; main claim NOT SUPPORTED.

## A3, 2026-12-22, AFTER the PGA results were seen: change of framing

The author chose to present the study as a reliability benchmark of 90% ground-motion intervals, not as a paper claiming a better method. The five gates and the NOT SUPPORTED verdict stay in the paper unchanged. CES-CP is reported as one of the compared methods. The benchmark framing was chosen after seeing results and will be described that way. Every analysis added from here on is labelled exploratory.

## A4, 2026-12-22, AFTER all results had been seen: two exploratory sensitivity analyses

Written before either analysis was run. Neither is part of the protocol, neither can change a gate, and `results/out/` is not modified. Both are reported whatever they show, in Supplementary Table S16. The earlier Table S16 (transfer) becomes S17.

1. **CQR-matched.** CES-CP trains and calibrates on fewer records than CQR, so the two differ in sample size as well as in what is held out. CQR-matched is CQR given the same number of training and calibration records as CES-CP in the same seed (medians 6,535 and 724), drawn at random without replacement from the fitting block. Learner, tuning, score, calibration rule and seeds are those of CQR in `src/run.py`. It is scored on R4 for all ten seeds and three targets.
2. **Paired score differences.** 95% percentile intervals for the difference in mean event-level Winkler score (CES-CP minus CQR, quantile forest and CQR-matched) in R4, from the same 2,000 two-way event and station resamples as in `src/analyze.py`. No multiplicity correction is applied.

Code: `explore/matched_cqr.py` and `explore/paired_ci.py`. Outputs: `results/explore/`.
