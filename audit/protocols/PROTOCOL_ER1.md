# ER1 — Exact-reference calibration audit on real SPXW quotes (frozen 3 December 2026)

## Question

When a simulation engine is calibrated to option quotes, how far does its discretisation error move the fitted
parameters, and is that movement larger than the precision with which the quotes themselves identify the
parameters? On real data the true correlation is latent. Rough Stein–Stein (RSS) removes that obstacle: its
characteristic function is an exact Gaussian identity, so the parameters the model would give *without*
discretisation error can be computed on every session. The difference between an engine's fit and the exact fit is
then a measured numerical error, not an engine-sensitivity statement.

## Data (unchanged Round 04 inputs)

- 127 HistoricalData.net SPXW sessions, 1 July – 30 December 2022, and the separate Cboe 25 August 2023 15:45 ET
  session, exactly as frozen in `market_inputs/prepared/selected_quotes.csv` and `calibration/outputs/sessions.csv`:
  one PM-settled expiry nearest 30 days, eight training and eight held-out OTM quotes per session (alternating
  listed-strike ranks), training-only parity forward and discount, half-spread weights floored at 0.05 points.
- No quote, date, filter or split is changed. The Cboe session is reported separately and never pooled.

## Model and parameters

- RSS: sigma_t = sigma0 + nu * int sqrt(2H)(t-s)^(H-1/2) dW_s, correlation rho, no mean reversion, H = 0.10 fixed.
- Free parameters theta = (sigma0, nu, rho) on the box [0.02, 1.00] x [0, 3] x [-0.99, 0].
- Objective: mean squared training residual (model premium - mid premium) x D F / max(0.05, half-spread), i.e.
  premium error in half-spreads (Round 04 objective). scipy least_squares (TRF), tolerances 1e-10.

## Exact reference

- Lewis inversion of the RSS characteristic function, Legendre–Galerkin operator, Carleman–Fredholm det_2 with
  exact trace correction (`src/exact_laws.py`, batched). 60 Gauss–Legendre nodes on [0,200]. Operator orders 64
  and 128 Richardson-extrapolated with rate 1-2H. Pre-run checks: CF identical to the repository routine (9e-16
  relative); extrapolation agrees with the (256,512) extrapolation to 5.4e-7 per unit forward at a market-like
  point, against a median half-spread of 7.0e-5.
- Exact fit: started from the pooled CE n=128 market fit and from the pooled left-point n=16 market fit. If the two
  converged solutions differ by more than 1e-4 in any parameter, four generic starts are added and the best loss is
  kept. Agreement is recorded.

## Engines and simulation design

- Engines: left-point Euler (`leftpoint`), RoughCert-CE (`ce_i_only`), Jensen-J ablation (`ce_adapted`), all on the
  repository's exact joint (dW, Y) grid generator; identical arithmetic to `calibration/core.py` (checked pathwise to
  2e-16). Grids n = 16, 32, 64, 128 steps over [0, T].
- Per (session, n): 8 independent scrambled-Sobol replicates of 4,096 antithetic paths for fitting and 8 disjoint
  replicates for own-engine held-out scoring. Seed = 50,000,000 + 100,000 x session index + 100 n + 50 x purpose +
  replicate (purpose 0 fit, 1 score). The three engines share paths within a replicate (paired comparison).
- Engine fit: four generic starts (v, .3, -.7), (v, .8, -.5), (.9v, .5, -.9), (v, .15, -.8) with v the frozen ATM
  anchor, evaluated on replicate 0; the best start is polished on the pooled 32,768-path bank (primary estimate).
  Each replicate is then refitted from the pooled solution; their spread gives the simulation standard error.
- No engine fit ever uses the exact solution as a start.

## Populations

1. Market: the frozen training quotes.
2. Synthetic twin (known truth): on each session, targets are exact RSS prices at that session's exact fit, on the
   same 16 strikes with the same weights. Engines fit the twin with the same paths as the market fit.

## Estimands and decision rules (per session, engine, grid)

- Absorbed parameter error: Delta(theta) = theta_engine - theta_exact (market) and theta_engine - theta_true (twin).
- Market resolution: Gauss–Newton standard error of the exact fit with quote errors uniform within the spread,
  se_spread = sqrt(diag((J'J)^-1) / 3); a residual-based se is reported as a secondary yardstick.
- Material shift: |Delta rho| > 1.96 se_spread(rho). Reported as dated counts with denominators.
- Held-out accuracy (index points, 8 contracts per session): own-engine MAE on fresh paths; exact repricing of the
  engine's fitted parameters; exact fit's MAE; point-in-spread counts. Hidden error = exact-repriced MAE minus
  own-engine MAE.
- Censoring: sessions whose exact fit has an active bound form a separate stratum. Primary summaries use sessions with
  an interior exact fit; all-session summaries are also reported.
- Date-level means with five-session moving-block bootstrap intervals (5,000 draws), conditional on the simulation
  design; simulation standard errors from the replicates.

## Hypotheses fixed before the comparison

- H1 (mechanism, twin): the Jensen-J shift in rho is negative at n = 16 and its magnitude decreases from 16 to 128.
- H2 (engine property): mean market and twin shifts agree within 0.005 in rho for each engine and grid.
- H3 (materiality): for at least one engine routinely used in practice (left-point or CE), the material-shift
  frequency at n <= 32 is at least 10% of interior sessions. Below 10% for both is a null result for practice.
- H4 (validation blindness): for some engine and grid, own-engine held-out MAE is lower than the exact repricing of
  the same parameters on most interior sessions while the parameter shift is material.

Any of these can fail; failures are reported as results.

## Exploration disclosed

Before freezing: exact fits on three sessions (bounds, timing) and a CE n=128 (8,192-path) scan of all sessions to
set the parameter box and starts (14 of 128 at rho = -0.99; local minima on 59). On two of the three exploratory
sessions the CE n=128 and exact fits were both seen. No design choice above was changed after seeing them.
