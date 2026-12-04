# Market inputs (not redistributed)

The audit uses two free samples, which readers can obtain from the suppliers:

* HistoricalData.net, SPX options end-of-day sample, July-December 2022 (238,583,748 bytes, SHA-256
  `8517b069f4d41e44f950dc79a3cdab694359b0fae91664190011e39dd8e48b76`). Place the ZIP archive in
  `audit/round04/market_inputs/historicaldata/`.
* Cboe DataShop, Option EOD Summary sample of 25 August 2023 (2,952,557 bytes, SHA-256
  `981be1aafe6970e798d5be42f049e6c5b6e507f01cb1509ab513e9bc2e08da24`). Place the ZIP archive in
  `audit/round04/market_inputs/cboe_sample/`.

Then run `python -B audit/round04/calibration/market_inputs.py`. The script checks the archive digests (also recorded
in `../calibration/outputs/sources.json`) and every member file, selects on each date the expiry between 21 and 45
days that is closest to 30 days, assigns alternate strikes to training and scoring, and writes
`prepared/selected_quotes.csv`, `prepared/selected_quotes_wing.csv` and `../calibration/outputs/sessions.csv`.
The files used in the article have SHA-256 `7e4747af55175734e1e2db681cf4c5f894d9cce0d882d3afd1da03d817d45103` (`selected_quotes.csv`) and `72648aa9e6d033b8363f97961c96ed52b123d5f0956764a1cbd2ea480b5315ce` (`selected_quotes_wing.csv`).
