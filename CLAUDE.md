# CLAUDE.md — Forecast, Then Route (CSE 445 Deep Learning project)

Day-ahead hourly traffic-speed forecasting for Istanbul from IBB open data, then
time-dependent route planning on the OpenStreetMap road network. Forecasters are
ranked by forecast error **and** by routing regret against the real traffic of the day.

The submitted proposal is `docs/proposal/proposal.tex` (PDF next to it). The course
hand-out is `docs/DL_Project_Hand-Out.pdf`. The work plan with phases and checkboxes is
`PLAN.md`. Ready-made phase prompts are in `PROMPTS.md`. Muhammed İkbal's onboarding plan and
prompts for role A are `PLAN_A.md` and `PROMPTS_A.md`; results so far are in `docs/LOG.md`.

## People and roles
- Özkan Damdelen (20220808057), role **B**: cell→edge mapping, time-dependent A*, regret pipeline, demo.
- Muhammed İkbal Ceyhan (20220808037), role **A**: data cleaning, joins, baselines, LSTM / Graph WaveNet training.
- Özkan drives this repository with Claude Code. Both push to the same GitHub repo.

## How to work with the user
- Talk to the user in **Turkish**, short and direct. Write code, comments, docstrings,
  commit messages, README and the paper in **English**.
- Work one phase of `PLAN.md` at a time. Start each phase in plan mode, show the plan,
  then implement. At the end of a phase: run the checks listed for it, tick the boxes in
  `PLAN.md`, append the key numbers to `docs/LOG.md`, and give the user a short Turkish summary.
- Ask before: installing system software (winget, drivers), deleting anything under
  `data/` or `outputs/`, starting a run expected to take more than ~30 minutes, and any
  `git push`.
- **Never** add `Co-Authored-By: Claude`, "Generated with Claude Code" or any other Claude
  attribution line to commit messages or PR descriptions.
- Commit after each working step with a plain English message. Never commit `data/`,
  `outputs/` (except `outputs/metrics/*.csv`), `.venv/`, model checkpoints or any file over 50 MB.
- Muhammed İkbal works on branches (`a/<topic>`) and opens pull requests with `gh`; Özkan
  merges. Do not push to `main` from his machine.

## Machine
- Özkan's machine: Windows 11 Pro, Ryzen 5 7500F, 32 GB RAM, RTX 5060 8 GB (Blackwell,
  compute capability 12.0). The timings in `docs/LOG.md` were measured there.
- Muhammed İkbal's machine is different: check its GPU, VRAM and compute capability first
  (`nvidia-smi`, `scripts/check_env.py`) and adapt the PyTorch CUDA build, batch size and time
  estimates to it.
- PyTorch must be a CUDA 12.8+ build for the RTX 5060 (`--index-url https://download.pytorch.org/whl/cu128`
  or newer); older CUDA builds do not support Blackwell. Verify with `python scripts/check_env.py`.
- Python 3.12 in `.venv` at the repo root. Use `.venv\Scripts\python` explicitly in commands.
- Shell is PowerShell (Git Bash also available). Use paths that work on Windows (`pathlib`).
- Raw data (~5 GB for 2021-06 → 2025-01) goes in `data/raw/`; with `.venv` (~5 GB) the repo is
  best kept outside OneDrive-synced folders.
- 8 GB VRAM: use mixed precision (`torch.autocast` with bf16/fp16), keep batch sizes modest,
  and start with the core region (300–800 cells) before trying the whole city.

## Repository layout (create as you go)
```
configs/default.yaml        all paths, dates, region, hyper-parameters
src/ftr/                    package ("forecast then route")
  config.py                 load YAML, resolve paths, set seeds
  data/download_ibb.py      CKAN download of monthly CSVs
  data/download_weather.py  Open-Meteo ERA5 hourly archive
  data/calendar_tr.py       Turkish holidays + calendar features
  data/build.py             CSV -> parquet, cleaning, cell selection, tensors
  data/cells.py             geohash helpers, neighbours, adjacency
  data/dataset.py           torch Dataset for (issue time -> next-day 24 h)
  models/baselines.py       free-flow, historical average, seasonal naive
  models/lgbm.py            graph-free LightGBM
  models/lstm.py            graph-free LSTM
  models/gwnet.py           Graph WaveNet
  train.py                  generic trainer (masked loss, AMP, early stopping)
  forecast_eval.py          MAE / RMSE / MAPE tables
  routing/graph.py          OSMnx drive network for the region
  routing/mapping.py        edge -> geohash-cell length shares
  routing/speeds.py         per-edge hourly speed tables from cell speeds
  routing/tdastar.py        time-dependent A* (FIFO step-speed travel times)
  routing/regret.py         OD sampling, re-timing with real speeds, regret
  viz/                      figures and folium maps
app/demo.py                 optional Streamlit demo
tests/                      pytest
notebooks/                  EDA only, never the source of truth
paper/                      IEEE LaTeX paper (phase 7)
docs/LOG.md                 dated log of results
```
Every step must be runnable from the command line, e.g.
`.venv\Scripts\python -m ftr.data.build --config configs/default.yaml`.
Install the package in editable mode (`pip install -e .` with a small `pyproject.toml`).

## Data facts (verified during proposal research, Nov 2026)
**IBB Hourly Traffic Density** (`hourly-traffic-density-data-set` on data.ibb.gov.tr)
- CKAN API: `https://data.ibb.gov.tr/api/3/action/package_show?id=hourly-traffic-density-data-set`
  returns the resource list with download URLs. If the portal blocks scripted access
  (403 / robots), stop and ask the user to download the CSVs in the browser into `data/raw/`.
- 61 monthly CSVs, Jan 2020 – Jan 2025, about 105–125 MiB each, about 7 GB total. Nothing
  after Jan 2025 is published. The Feb 2024 file is named `traffic_density__202402.csv`
  (double underscore).
- Columns: `DATE_TIME, LATITUDE, LONGITUDE, GEOHASH, MINIMUM_SPEED, MAXIMUM_SPEED,
  AVERAGE_SPEED, NUMBER_OF_VEHICLES`. Types differ between years: read everything as
  string, then cast. Speeds are km/h; `NUMBER_OF_VEHICLES` = distinct vehicles in the cell-hour.
- Geohash precision 6, about 0.6 km × 0.9 km at Istanbul's latitude; about 2,450 cells;
  ~97% cell-hour coverage in Oct 2024. There are short outages (e.g. an hour with only
  35 cells): treat hours where fewer than 50% of selected cells report as missing.
  Rows with fewer than 5 vehicles are noisy (≈19% of rows at 03:00): mask them in the loss
  (threshold in config).
- Check the timezone of `DATE_TIME` once: the morning and evening rush-hour speed dips should
  appear around 08:00 and 18:00 Istanbul time. Store everything in Europe/Istanbul local time.
- License: IBB Open Data License. Data source of speeds is not disclosed by IBB (probe/GPS).
- 2020 and the spring-2021 full lockdown are out of distribution; default training starts
  2021-06-01 (configurable).

**Weather**: Open-Meteo archive API (ERA5), `https://archive-api.open-meteo.com/v1/archive`,
hourly `temperature_2m, precipitation, rain, snowfall, wind_speed_10m`,
`timezone=Europe/Istanbul`. Free, no key, CC BY 4.0 (cite it). Use one or two points
(European and Asian side). Using observed ERA5 for the target day is a "perfect weather
forecast" assumption; state it in the paper.

**Holidays**: `holidays` package, country `TR`. Check that Ramazan and Kurban Bayramı dates
are present for 2021–2025; add `arife` (eve) as a separate flag.

**Road network**: OSMnx, `network_type="drive"`, region polygon from the selected cells plus
a 1 km buffer; keep the largest strongly connected component. Cache the graph in `data/interim/`.

## Problem definition (do not change without asking)
- Issue time τ = 00:00 of day t. Input: the 168 hours before τ. Target: the 24 hourly mean
  speeds of day t+1, i.e. hours [τ+24, τ+48). Calendar and weather features for the target
  day are allowed (known/assumed in advance). No information after τ may leak into inputs.
- Training samples may use every hour as τ (data augmentation); validation and test use
  τ = 00:00 only.
- Splits: train 2021-06-01 → 2024-11-30, validation December 2024, test January 2025
  (the test inputs use the last week of December as history).
- Historical-average statistics, normalisation and the free-flow reference are computed on
  the training period only.
- Loss: masked MAE (Huber optional) over observed, non-noisy target cell-hours.

## Models
- Baselines: (1) free-flow (OSM edge speeds for routing; per-cell 85th percentile of
  02:00–05:00 training speeds for forecasting), (2) historical average per cell × weekday ×
  hour (holiday days use the Sunday profile), (3) seasonal naive (same hour one week before),
  (4) graph-free LightGBM.
- DL: (5) graph-free LSTM shared across cells, (6) Graph WaveNet with geohash 8-neighbour
  adjacency + adaptive adjacency, 24-hour output head. Main hypothesis: calendar/holiday and
  weather features reduce day-ahead error and routing regret; the graph may or may not help.
  A 2026 preprint found no significant graph gain at +1 h, so report the result either way.

## Routing (role B)
- Edge→cell shares: sample points every 25 m along each edge geometry, encode geohash-6,
  share = length fraction per cell.
- Edge speed at hour h (default "ratio" method): `v_e(h) = v_e_osm_freeflow × Σ_c share_c ×
  clip(v_c(h) / v_c_freeflow, 0.1, 1.2)`; cells without data use ratio 1.0.
  Ablation: raw cell speed instead of the ratio.
- Travel time on an edge uses the FIFO step-speed model (Ichoua et al. 2003): speed is
  piecewise constant per hour and the traversal can cross hour boundaries.
- Time-dependent A* on arrival time; heuristic = great-circle distance / max speed in the
  network over all hours (admissible). Implement on NumPy/CSR arrays with `heapq`, not
  `networkx` shortest paths (speed).
- Regret evaluation: 1,000 random OD pairs (straight-line distance ≥ 3 km) on test days,
  departure hours 06:00–22:00. For each method: plan with its speeds, re-time with the real
  speeds of that day. Regret = real time(method route) − real time(oracle route) ≥ 0.
  Report mean, p90, share of zero-regret trips, and ETA error |planned − real|.

## Quality bar
- Unit tests for: geohash neighbours, edge→cell shares summing to 1, FIFO travel time across
  an hour boundary, TD-A* equal to Dijkstra when speeds are constant, regret ≥ 0.
- Fixed seeds; every metric table saved as CSV under `outputs/metrics/`; every figure saved
  as PNG (300 dpi) and PDF under `outputs/figures/`.
- The final paper must reproduce from the repo (hand-out requirement): keep a single
  `scripts/run_all.ps1` that rebuilds data, trains, evaluates and draws figures.
