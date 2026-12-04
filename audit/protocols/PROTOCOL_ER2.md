# ER2 — Rough Bergomi calibration audit against a verified fine-grid reference (frozen 4 December 2026)

## Question

Do the ER1 findings carry over to the paper's principal model, which has no exact pricer? Rough Bergomi (flat
forward variance) is calibrated with (xi0, eta, rho) free on real SPXW quotes by four simulation engines at
practitioner grids, and each fit is compared with a fine-grid RoughCert-CE reference whose own residual grid error
is measured.

## Sessions

Every second historical session in date order (panel indices 1, 3, ..., 127; 64 sessions, 1 July–30 December 2022)
plus the separate Cboe 25 August 2023 session, reported separately. Chosen from cost alone (about 4.5 minutes per
session, at most two processes in the available memory); no ER2 output had been computed. Same frozen quotes, split,
weights, forwards and objective as ER1 and Round 04.

## Model, parameters, objective

v_t = xi0 exp(eta Y_t - eta^2 t^(2H)/2), H = 0.10 fixed, correlation rho. Box: xi0 in [0.004, 0.36], eta in
[0.2, 5.0], rho in [-0.99, 0]. Objective, optimiser and tolerances as ER1 (half-spread-scaled premium residuals,
TRF least squares, 1e-10).

## Engines and simulation design

- Left-point Euler, RoughCert-CE and Jensen-J on the exact (dW, Y) grid (identical to `calibration/core.py`; checked
  pathwise to 6e-16 in price), and the McCrickerd–Pakkanen/BLP hybrid with two exact near-field lags (identical
  paths to `src/competitors.py::price_mp2018_hybrid`; checked through the mean of the martingale factor, difference
  0). All four use the fixed bounded delta control. Grids n = 16, 32, 64 over [0, T].
- Fit banks: 4 scrambled-Sobol replicates of 4,096 antithetic paths per (session, grid), shared by the three
  exact-grid engines; the hybrid uses its own replicates. Disjoint scoring banks of the same size. Seeds:
  60,000,000 + 100,000 x index + 100 n + 10 x purpose + replicate (purpose 0 fit grid, 1 fit hybrid, 2 score grid,
  3 score hybrid).
- Engine fit: four generic starts (v^2, 1.5, -0.7), (v^2, 2.5, -0.5), (0.8 v^2, 1.0, -0.9), (v^2, 0.8, -0.8) with
  v the frozen ATM anchor, on replicate 0; best start polished on the pooled 16,384 paths (primary); each replicate
  refitted from the pooled solution for the simulation s.e. No engine fit uses a reference solution as a start.

## Reference and its verification

- Reference: RoughCert-CE at n = 256 with 8 x 4,096 = 32,768 paths (seed 80,000,000 + 1,000 x index + replicate;
  the n = 128 check uses 81,000,000 + ..., the n = 512 check 82,000,000 + ...),
  started from the pooled CE n = 64 and left-point n = 16 market fits; four generic starts are added when the two
  disagree by more than 1e-4. Identification s.e. from its Gauss–Newton Jacobian (quotes uniform within the spread).
- Residual grid error: on every session the reference is refitted at n = 128 with its own 32,768 paths; the
  reference is adequate if the median |rho_256 - rho_128| is at most a quarter of the median 1.96 s.e. On eight
  sessions (indices 9, 25, 41, 57, 73, 89, 105, 121) a further fit at n = 512 (16,384 paths) is compared with n = 256.

## Populations and estimands

Market and synthetic twin (targets = reference engine prices at the reference fit, same strikes and weights), as in
ER1. Delta(theta) = engine fit minus reference fit; material if |Delta rho| > 1.96 se_ref(rho). Held-out MAE in index
points by own-engine fresh paths and by reference repricing; point-in-spread counts. Interior stratum: reference fit
with no active bound.

## Hypotheses

- R1 Materiality: at n = 16 the material-shift frequency is at least 10% of interior sessions for left-point and
  for the hybrid.
- R2 Direction: twin mean Delta rho is negative at n = 16 for left-point and RoughCert-CE, and its magnitude decreases
  from 16 to 64.
- R3 Validation blindness: for at least one engine at n = 16, own-engine held-out MAE is below the reference-repriced
  MAE with a material shift on a majority of interior sessions.
- R4 Steep-smile exploitation recurs: the interior sessions where market and twin shifts differ by more than 0.03 in
  at least one engine and grid (the ER1 definition) overlap the ER1 exploited sessions more than expected by chance
  (hypergeometric p < 0.05 within the ER2 interior subsample).

Failures are reported as results. ER3 (no-reference diagnostic) is fixed separately in PROTOCOL_ER3_DIAGNOSTIC.md.
