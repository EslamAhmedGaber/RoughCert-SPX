# Machine-readable check records (ER1)
JSON files are reproduced here because the shared folder accepts no JSON.

## protocol_hash.json

```json
{
  "protocol": "PROTOCOL_ER1.md",
  "sha256": "4811b72ba04c1dd05c83fd2db490114dfba5b11323dab70fd026c5cb40c28744",
  "frozen_utc": "2026-12-03T21:50:53Z",
  "addendum_X": {
    "file": "PROTOCOL_ER1_ADDENDUM_X.md",
    "sha256": "4b7736c938244207389f0979e23646bdcb0ebf4b46cb6983fdc61ae738a326a5",
    "frozen_utc": "2026-12-03T22:03:25+00:00",
    "aggregate_results_seen": false
  }
}
```

## hypotheses.json

```json
{
  "checks": {
    "sessions": 128,
    "duplicate_sessions": 0,
    "fit_rows": 3072,
    "replicate_rows": 24576,
    "fit_rows_expected": 3072,
    "historical": 127,
    "interior": 111,
    "bound_stratum": 16,
    "generic_starts_used": 5,
    "max_start_disagreement_after_selection": 0.1895249802499224
  },
  "hypotheses": {
    "H1_jensen_negative_at_16": false,
    "H1_jensen_magnitude_decreases_16_to_128": false,
    "H2_max_abs_mean_market_minus_twin": 0.014319619293337539,
    "H2_pass_within_0.005": false,
    "H3_material_frequency_practical_engines_n_le_32": {
      "leftpoint@16": 0.6036036036036037,
      "ce_i_only@16": 0.42342342342342343,
      "leftpoint@32": 0.45045045045045046,
      "ce_i_only@32": 0.3063063063063063
    },
    "H3_pass_ge_10pct": true,
    "H4_share_own_below_repriced_and_material": {
      "leftpoint@16": 0.6036036036036037,
      "ce_i_only@16": 0.42342342342342343,
      "ce_adapted@16": 0.36936936936936937,
      "leftpoint@32": 0.44144144144144143,
      "ce_i_only@32": 0.2972972972972973,
      "ce_adapted@32": 0.3063063063063063,
      "leftpoint@64": 0.2702702702702703,
      "ce_i_only@64": 0.18018018018018017,
      "ce_adapted@64": 0.22522522522522523,
      "leftpoint@128": 0.13513513513513514,
      "ce_i_only@128": 0.11711711711711711,
      "ce_adapted@128": 0.11711711711711711
    },
    "H4_pass_majority_somewhere": true
  }
}
```

## extrapolation_verdict.json

```json
{
  "market/leftpoint": {
    "RE16_32_material": 17,
    "raw128_material": 18,
    "RE16_32_mae": 0.018848004341391153,
    "raw128_mae": 0.016525959842073213,
    "success": false
  },
  "market/ce_i_only": {
    "RE16_32_material": 17,
    "raw128_material": 18,
    "RE16_32_mae": 0.021773678266914287,
    "raw128_mae": 0.015159377644945253,
    "success": false
  },
  "twin/leftpoint": {
    "RE16_32_material": 9,
    "raw128_material": 14,
    "RE16_32_mae": 0.00953935381748554,
    "raw128_mae": 0.009243881790493009,
    "success": false
  },
  "twin/ce_i_only": {
    "RE16_32_material": 10,
    "raw128_material": 14,
    "RE16_32_mae": 0.008801495893060987,
    "raw128_mae": 0.007358814186531205,
    "success": false
  },
  "overall_success": false
}
```

## branch_check.json

```json
{
  "parameter_vectors":3200,
  "min_eigenvalue":1.0000198675,
  "all_positive":true
}
```

## fig_meta.json

```json
{
  "band_1p96_median_se_rho": 0.02953461139984362,
  "exact_fit_mae_interior": 0.164791097622072,
  "interior_sessions": 111,
  "heldout_quotes": 888,
  "exploited_sessions": [
    13,
    15,
    20,
    28,
    30,
    31,
    32,
    47,
    48,
    49,
    50,
    86,
    125
  ],
  "well_identified": 98
}
```

## Erratum: hash of PROTOCOL_ER1_ADDENDUM_X.md (recorded 4 Dec 2026)

The frozen hash in `outputs/er1/protocol_hash.json` (sha256 `4b7736c938244207389f0979e23646bdcb0ebf4b46cb6983fdc61ae738a326a5`,
1,737 bytes, frozen 2026-12-03T22:03:25Z, aggregate results not seen) was computed in the same step as an edit that
removed a typing slip from the sensitivity-rate line. The frozen text read "sensitivity a = 1 - 2H... no: a = 0.8 (the
Friz–Salkeld–Wagenhofer weak rate ...)"; the archived file reads "sensitivity a = 0.8 (the Friz–Salkeld–Wagenhofer weak
rate ...)" (sha256 `5f4ed74ac0db113e05197f5f1763f6d79933a10925d5a335ff6f79a48be1e2af`, 1,719 bytes). Re-inserting the slipped wording into the archived file reproduces
the frozen hash exactly, so this is the only difference; the decision rule (primary a = 1, sensitivity a = 0.8) is
unchanged.
