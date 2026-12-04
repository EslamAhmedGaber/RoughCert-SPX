# ER3 — A no-reference calibration-reliability diagnostic (frozen 4 December 2026, before any ER2 output)

## Rule (developed on ER1 rough Stein–Stein data; tested here out of model)

A practitioner who calibrates with a simulation engine at n steps also calibrates at 2n on the same quotes. Under
first-order convergence the absorbed shift at n is estimated by S_n = 2 (rho_n - rho_2n). The calibration at n is
flagged as numerically unreliable when

    |S_n| > 1.96 se_own(rho),

where se_own is the spread-based Gauss–Newton standard error of rho computed from the engine's own Jacobian at its
2n fit (quote errors uniform within the spread). No exact or reference pricer is used. The companion bias-corrected
estimate is rho_RE = 2 rho_2n - rho_n.

Development evidence (ER1, post hoc, with the exact se in place of se_own): at n = 16 sensitivity 0.94 and
specificity 0.84 (left-point), 0.94 and 0.94 (RoughCert-CE); the unscaled pre-registered rule had sensitivity 0.57
and 0.53. ER1 also showed rho_RE removes the grid bias (twin mean error +0.0014 left-point, +0.0001 CE at
RE(16,32)) at the cost of about sqrt(5) times the simulation noise.

## Test (ER2, rough Bergomi, PROTOCOL_ER2.md)

- Truth: material shift at n, |rho_n - rho_ref| > 1.96 se_ref(rho), reference = RoughCert-CE at n = 256.
- Population: interior ER2 sessions, market quotes; n = 16 (primary) and 32.
- Engines in the success criterion: left-point, RoughCert-CE and the hybrid. Jensen-J is reported but excluded,
  because its leverage deficit decays like n^(-2H), not like 1/n.
- Success: sensitivity >= 0.80 and specificity >= 0.80 at n = 16 for each of the three engines.
- Also reported: the same rule with a = 0.8 (factor 1/(1 - 2^-0.8)), the agreement of se_own with se_ref, and the
  error of rho_RE(16,32) against the reference compared with raw n = 32 and n = 64 fits.
