# RoughCert-SPX: code and data (v4.0.1)

Code, archived results and manuscript sources for *RoughCert-SPX: Certified pricing and exact-reference calibration audits for rough volatility on SPX options* (Eslam Ahmed, Mohamed A. El-Beltagy, Ahmed Etman,
Sroor M. Elnady). Release v4.0.1 contains release v3.0.0 (experiments E1-E6) and the calibration audit of
Sections 7-10 of the article (studies ER1-ER3, folder `audit/`). Every number, table and figure of the article is
generated from the archived results by the scripts listed below.

## Layout

| Folder | Content |
|---|---|
| `src/` | Engines: Arb Black-Scholes and implied volatility (`bs_arb.py`), Volterra kernels and Arb kernel norms (`volterra_arb.py`), deterministic SPX brackets (`deterministic_spx.py`), exact-bridge RQMC envelopes (`bridge_rqmc.py`), exact laws (`exact_laws.py`) and the published competitors (`competitors.py`) |
| `scripts/` | Experiment drivers E1-E6, verification scripts, number/table/figure generators of E1-E6 |
| `results/` | Archived results of every E1-E6 experiment and verification run (JSON) |
| `audit/` | Calibration audit ER1-ER3: hashed protocols, scripts, per-session fits and replicate fits, number generator, figure scripts; see `audit/README.md` |
| `manuscript/` | Modular LaTeX sources: `qf.tex` (Quantitative Finance edition; `rQUF2e.cls` and `rQUF.bst` are the Taylor & Francis author template, unchanged), `main.tex` (master of the Elsevier editions `one_column.tex` and `two_columns.tex`), `sections/`, `tables/` (generated), `figures/` (generated), `supplement/` |

## Generators of the printed numbers, tables and figures

| Script | Output |
|---|---|
| `scripts/build_numbers_and_tables.py` | `manuscript/tables/spx_numbers.tex`, tables of E1-E6 and five supplementary tables, plus the supplementary copy of the Regimes B/C table (directed rounding) |
| `scripts/build_figures.py` | Figures 1-7 (`manuscript/figures/fig_e*.pdf`) |
| `audit/build_lead_numbers.py` | `manuscript/tables/lead_numbers.tex`, the audit tables `tab_er1_shifts`, `tab_er2_shifts`, `tab_er3_diag`, `tab_s_er1_bound`, `tab_s_cboe` and the ledger `audit/outputs/numbers_ledger.csv` |
| `audit/make_figure_er1.py`, `audit/make_figures_audit.py` | Figures 8-10 (`manuscript/figures/fig_er*.pdf`) |

## Reproduction

1. `python -m pip install -r requirements.txt` (tested versions; Python 3.12 on Windows).
2. `python -B scripts/run_unit_verifications.py` runs seven test groups (about three minutes on one thread).
3. `python -B scripts/build_numbers_and_tables.py` and `python -B audit/build_lead_numbers.py` regenerate
   `manuscript/tables/` from `results/` and `audit/outputs/`; the output is byte-identical to the shipped files.
4. `python -B scripts/build_figures.py`, `python -B audit/make_figure_er1.py` and `python -B audit/make_figures_audit.py`
   regenerate `manuscript/figures/` (previews in `figure_previews/`).
5. `audit/README.md` lists the audit checks that run from the archived results in minutes and the full recomputation
   from the suppliers' market data. The E1-E6 experiment drivers in `scripts/` rerun the experiments from fixed seeds
   (single thread; several hours in total).
6. Manuscript: the article and the supplement read each other's labels. In `manuscript/` run `pdflatex qf`; in
   `manuscript/supplement/` run `pdflatex supplement`; back in `manuscript/` run `bibtex qf` and `pdflatex qf` twice;
   then `pdflatex supplement` twice in `manuscript/supplement/`. The Elsevier editions `one_column.tex` and
   `two_columns.tex` then follow with `pdflatex`, `bibtex` and two more `pdflatex` runs each.

## Data

The calibration audit uses the free July-December 2022 SPXW end-of-day sample of HistoricalData.net and the
25 August 2023 Cboe DataShop sample. The quotes are not redistributed; `audit/round04/market_inputs/README.md` explains
how to rebuild the selected quotes from the suppliers' archives, whose SHA-256 digests are recorded.

## Conventions

* Arb ball arithmetic runs at 52 decimal digits, which python-flint maps to 176 bits. Lower endpoints are rounded down
  and upper endpoints up when converted to floating point.
* Printed E1-E6 numbers follow `manuscript/tables/spx_numbers_rules.json`. Audit point estimates are rounded to
  nearest and counts are exact.
* All runs use one thread per process (`OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = 1`) and fixed
  seeds recorded in the scripts and result files.

Software and data releases: [v4.0.1](https://github.com/EslamAhmedGaber/RoughCert-SPX/releases/tag/v4.0.1) (this
release), [v4.0.0](https://github.com/EslamAhmedGaber/RoughCert-SPX/releases/tag/v4.0.0), [v3.0.0](https://github.com/EslamAhmedGaber/RoughCert-SPX/releases/tag/v3.0.0). The two VIX input files from the companion working paper v5.0.0 are in [results/companion_v5](results/companion_v5). Code under the MIT License (`LICENSE`).
