# Calibration audit ER1-ER3 (Sections 7-10 of the article)

The audit measures how much discretisation error the simulation engines pass into calibrated parameters, against
references that do not share that error: the exact Fourier price of rough Stein-Stein (ER1) and a verified 256-step
RoughCert-CE reference for rough Bergomi (ER2). ER3 evaluates a two-grid refinement rule that was fixed before the
rough Bergomi fits.

## Layout

| Path | Content |
|---|---|
| `protocols/` | `PROTOCOL_ER1.md`, `PROTOCOL_ER1_ADDENDUM_X.md`, `PROTOCOL_ER2.md`, `PROTOCOL_ER3_DIAGNOSTIC.md`; their SHA-256 records, frozen before the results, are `outputs/er1/protocol_hash.json` and `outputs/er2/protocol_hash.json` |
| `CHECKS.md` | Checks run during the study, with one erratum on the hash record of the ER1 addendum |
| `rss_exact.py` | Exact rough Stein-Stein call prices (Volterra-Legendre operator, unit-maturity scaling, Fourier inversion) |
| `rss_mc.py`, `rb_engines.py` | Simulation engines for rough Stein-Stein and rough Bergomi: left-point Euler, RoughCert-CE, the Jensen-J ablation and the hybrid scheme (kappa = 2) |
| `calib.py` | Session panel, bounded least-squares fits, bid-ask identification standard errors |
| `run_er1.py`, `verify_er1.py`, `branch_check.py`, `aggregate_er1.py`, `analyze_x.py` | ER1: fits to the quotes and to known-parameter twins, reference checks, branch safety of the characteristic function, pre-specified summaries, parameter extrapolation and refinement trigger |
| `run_er2.py`, `run_er2_512.py`, `aggregate_er2.py` | ER2 fits, the 512-step check of the reference, summaries and the ER3 evaluation |
| `run_conv_study.py`, `run_engine_convergence.py`, `run_strike_split_rescore.py` | Operator-order convergence of the Fourier reference, engine convergence on session 64, rescoring of the round-04 strike splits with the exact reference |
| `build_lead_numbers.py`, `build_lead_numbers_er2.py` | Every number and table of Sections 7-10 and of the supplementary audit tables |
| `make_figure_er1.py`, `make_figures_audit.py`, `plot_style.py` | Figures 8-10 |
| `check_protocol_hashes.py` | Recomputes the protocol hashes |
| `outputs/` | Archived results: `er1/shard*/` (exact fits, engine fits, replicate fits), `er1_verify/`, `er2/shard*/`, summaries, hypothesis and diagnostic tables, the number ledger |
| `round04/` | Quote selection and the round-04 known-correlation studies (`calibration/`), the session table and fit tables the audit reads (`calibration/outputs/`), the supplier digests (`calibration/outputs/sources.json`), instructions for the market inputs (`market_inputs/README.md`) |

## From the archived results (no market data needed)

Run from the repository root:

    python -B audit/check_protocol_hashes.py
    python -B audit/branch_check.py
    python -B audit/aggregate_er1.py
    python -B audit/analyze_x.py
    python -B audit/aggregate_er2.py
    python -B audit/run_conv_study.py
    python -B audit/run_strike_split_rescore.py
    python -B audit/build_lead_numbers.py
    python -B audit/make_figure_er1.py
    python -B audit/make_figures_audit.py

With the versions in `requirements.txt`, the summaries, the generated tables and the figures are identical to the
shipped files. `outputs/conv_study.npy` and the two strike-split files agree with the shipped files to within 1e-15
(last-bit floating-point differences), and every number printed from them is unchanged.

## From the market data (several hours)

1. Rebuild the selected quotes as described in `round04/market_inputs/README.md`.
2. ER1: `python -B audit/run_er1.py --shard k --nshards 6` for k = 0, ..., 5; `python -B audit/verify_er1.py --part ref
   --shard k --nshards 4` and `python -B audit/verify_er1.py --part refit --shard k --nshards 4` for k = 0, ..., 3;
   then `python -B audit/branch_check.py` and the aggregation scripts above.
3. ER2 and ER3: `python -B audit/run_er2.py --shard k --nshards 2` for k = 0, 1; the 512-step check on the eight
   pre-registered sessions, `python -B audit/run_er2_512.py` (or in parts, `python -B audit/run_er2_512.py 9 41`, ...,
   followed by `python -B audit/run_er2_512.py merge`); then `python -B audit/aggregate_er2.py`.
4. `python -B audit/run_engine_convergence.py`, then the generator and the figure scripts above.

Every process uses one thread, and the seeds are fixed in the scripts.
