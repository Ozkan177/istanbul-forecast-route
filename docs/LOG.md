# Log

Dated notes of results. One short entry per finished step: what was run, key numbers, where the files are.

| Date | Phase | What | Result | Files |
|---|---|---|---|---|
| 2026-11-29 | 0 | Environment setup | Python 3.12.10, torch 2.11.0+cu128 (CUDA 12.8), RTX 5060 capability 12.0, 7.9 GB, driver 621.40; `check_env.py` all OK; bf16 matmul on GPU works; pytest smoke tests pass | `scripts/check_env.py`, `tests/test_smoke.py` |
| 2026-11-29 | 1 | IBB download | 44 monthly CSVs 2021-06 → 2025-01, 5.02 GB, CKAN API not blocked. CKAN `size` is stale for 2022-09/10/12: server files are larger by exactly rows+1 bytes (CRLF vs LF), data complete | `data/raw/manifest.json` |
| 2026-11-29 | 1 | Weather | Open-Meteo ERA5, 2 points (europe 41.04/28.98, asia 40.99/29.10), 32,184 h each, no gaps | `data/raw/weather_*.csv` |
| 2026-11-29 | 1 | Holidays | All 10 Ramazan/Kurban bayrams 2021–2025 in `holidays` match the hand-checked table; `is_arife` flag added. Government 9-day bayram extensions (e.g. 2024) are not modelled (limitation) | `src/ftr/data/calendar_tr.py` |
| 2026-11-29 | 1 | EDA | 2,395 regular cells (5,012 distinct incl. a glitch hour on 2021-06-22); 30,447/32,184 hours present; 1,797 outage hours (<50% of cells). Largest gaps: 2021-06-14..20, 2024-01-15..21 (Jan 2024 only 406/744 h), Dec 2024 17/18/21/22/28/29/30. Rows with <5 vehicles: 8.4% overall, 21.8% at 03:00. Vehicles q5/q50/q95 = 3/44/298 | `outputs/metrics/eda_monthly.csv`, `eda_summary.json`, `outputs/figures/eda_monthly_coverage.png` |
| 2026-11-29 | 1 | Time-zone check | Data are Istanbul local time: weekday mean speed drops 58.4 → 54.2 km/h between 06:00 and 08:00 and bottoms out at 18:00 (51.8 km/h); with UTC stamps these would sit at 05:00/15:00 | `outputs/figures/eda_speed_profile.png` |
| 2026-11-29 | 1 | Region | bbox 40.97–41.12 N, 28.80–29.05 E: 557 cells, 516 with ≥95% coverage of valid hours, all in one 8-connected component → **N = 516** (~40 cells on the Asian shore, Kadıköy/Üsküdar, linked through Bosphorus-crossing cells) | `data/processed/cells.csv`, `outputs/figures/cells_map.png`, `cells_map.html` |
| 2026-11-29 | 1 | Tensors | T = 32,184 h, N = 516, F = 20 (10 calendar + 10 weather, train-standardised). Observed 94.3%, loss mask 92.6%; 1,789 hours with <50% of cells set missing; 7 speeds >150 km/h dropped; adjacency 1,804 edges, mean degree 7.0 | `data/processed/tensors.npz`, `outputs/figures/speed_heatmap_week.png` |
| 2026-11-29 | 1 | Samples | train 28,988 (τ every hour, 1,241 issue days, ≥50% observed input and target); val 23 days (8 December days lost to outages); test 31 days incl. 1 Jan (val/test filter on target only) | `src/ftr/data/dataset.py` |
