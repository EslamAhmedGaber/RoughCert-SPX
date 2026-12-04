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
