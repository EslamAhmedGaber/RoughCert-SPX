# ER1-X — Parameter extrapolation across grids (addendum, fixed before aggregate ER1 results)

Motivation and disclosure: added after the single-session timing run (session 64, 30 September 2022) showed
fitted-rho shifts falling roughly like 1/n for all three engines. No aggregate ER1 result had been computed or seen.
The addendum uses ER1 outputs only; no new fits.

## Estimators (per session, population, engine)

- Grid-extrapolated parameters: theta_RE(n, 2n) = theta_2n + (theta_2n - theta_n) / (2^a - 1) for each component,
  with (n, 2n) in {(16, 32), (32, 64), (64, 128)}. Primary a = 1; sensitivity a = 0.8 (the
  Friz–Salkeld–Wagenhofer weak rate min(3H + 1/2, 1) at H = 0.10).
- Comparators: the raw fits theta_n for n = 16, 32, 64, 128.
- Cost proxy: total time steps per path summed over the fits used (RE(16,32) = 48; raw n = 128 is 128).

## Outcomes

- Error against the exact fit (market) or the truth (twin); mean, mean absolute error, and the material-error count
  |error_rho| > 1.96 se_spread(rho) with interior-session denominators.
- Primary comparison: RE(16,32) against raw n = 128 for left-point and RoughCert-CE.
- Refinement-trigger diagnostic, needing no exact pricer: flag a session at grid n when
  |rho_n - rho_2n| > 1.96 se_spread(rho). Sensitivity and specificity for detecting a material raw shift at n,
  for n = 16, 32, 64. (se_spread is taken from the exact fit; an engine's own Gauss–Newton yardstick is checked
  on a subset.)

## Decision rule

- Success: for left-point and RoughCert-CE, RE(16,32) has a material-error frequency no larger than raw n = 128 and
  a smaller mean absolute rho error, on both populations. Otherwise reported as a null or partial result.
