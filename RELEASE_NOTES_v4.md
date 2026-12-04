# RoughCert-SPX v4.0.1

The manuscript sources are prepared for *Quantitative Finance*; the code, the results and every printed number are
those of v4.0.0.

* `manuscript/qf.tex`: Quantitative Finance edition with the Taylor & Francis class `rQUF2e.cls` and the reference
  style `rQUF.bst` (author template, unchanged), an abstract under 200 words, six keywords, JEL codes, a word count and the
  Taylor & Francis declaration headings. The 2014 class replaces the LaTeX kernel's `\document` and `\enddocument`;
  `qf.tex` keeps the current kernel's commands so that the class compiles with current LaTeX.
* `manuscript/sections/00_abstract_body.tex`: the shortened abstract, shared by every edition.
* The computational protocol appears in the supplement. The two companion VIX inputs used in E6 are included in results/companion_v5. The QF manuscript uses the current kernel's page output routine and numbered submission pages.
* The supplement reads its cross-references from `qf.aux`; the numbers are the same in every edition.

# RoughCert-SPX v4.0.0

This release accompanies the article *RoughCert-SPX: Certified pricing and exact-reference calibration audits for rough volatility on SPX options*. It contains release v3.0.0 (experiments E1-E6) and the calibration
audit of Sections 7-10.

* `audit/`: exact-reference calibration audit. ER1: rough Stein-Stein with an exact Fourier reference on 127 SPXW
  sessions (July-December 2022) and the Cboe session of 25 August 2023. ER2: rough Bergomi with a verified 256-step
  reference on 65 sessions. ER3: the two-grid refinement diagnostic fixed before the ER2 fits. The folder holds the
  hashed protocols, all scripts, the per-session fits and replicate fits, and the generator of every number in
  Sections 7-10.
* `manuscript/`: sources of the article and its supplementary material.
* `scripts/build_numbers_and_tables.py`: the E6 table labels the pure rough Bergomi rows "Pure (eta = 1.9)", and the
  generator also writes the supplementary copy of the Regimes B/C table. No number changes.
* All ten figures are drawn with the versions pinned in `requirements.txt`; Figures 1-7 use the code and data of
  v3.0.0, and their bounding boxes differ from the v3.0.0 files by at most 1.1 pt. Figure previews are written to
  `figure_previews/`.
* The market quotes are not redistributed. `audit/round04/market_inputs/README.md` explains how to rebuild them from
  the suppliers' archives, whose SHA-256 digests are recorded.
