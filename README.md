# Forecast, Then Route

Day-ahead traffic prediction for route planning in Istanbul.
CSE 445 Deep Learning course project, Akdeniz University, Computer Engineering.

Özkan Damdelen, Muhammed İkbal Ceyhan

We forecast the next day's 24 hourly mean speeds for geohash cells of Istanbul from the
IBB Hourly Traffic Density open data, map them onto the OpenStreetMap road network and plan
time-dependent routes. Forecasters are compared by forecast error and by routing regret
against the traffic that actually happened.

## Results (test month: January 2025)

| Forecast | MAE (km/h) | ETA error (s) | Mean regret (s) |
|---|---|---|---|
| Free flow | 12.78 | 552 | 38.5 |
| Seasonal naive | 3.41 | 88 | 11.6 |
| Historical average | 2.81 | 72 | 6.6 |
| LightGBM | **2.47** | **56** | **5.9** |
| LSTM | 2.53 | 58 | 6.0 |
| Graph WaveNet | 2.55 | 59 | 6.2 |

The learned models reduce the forecast error and the arrival time error. Their routes are not
significantly better than those of the historical average. The paper is `paper/main.pdf`.

## Data
- IBB Hourly Traffic Density (data.ibb.gov.tr), IBB Open Data License
- Open-Meteo historical weather (ERA5), CC BY 4.0
- OpenStreetMap road network, © OpenStreetMap contributors (ODbL), via OSMnx

## Setup
```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python scripts\check_env.py
```
On macOS (Apple Silicon; PyTorch runs on the GPU through MPS, there is no CUDA) or Linux, after
`brew install python@3.12 libomp` on macOS: `bash scripts/setup_venv.sh`, then use `.venv/bin/python`.

## Reproduce
`scripts\run_all.ps1` rebuilds everything (add `-SkipDownload`, `-SkipTraining` or `-SkipAblations`
to reuse earlier outputs). A full run takes 3 to 4 hours on a Ryzen 5 7500F with an RTX 5060
(8 GB) and needs about 10 GB of disk space; Graph WaveNet alone trains for about 50 minutes.
The raw data are not in the repository, the script downloads them from the open data portals.
All metric tables of our run are in `outputs/metrics/`. The main steps:

```powershell
.venv\Scripts\python -m ftr.data.download_ibb          # 44 monthly CSVs (2021-06..2025-01), ~5 GB -> data/raw
.venv\Scripts\python -m ftr.data.download_weather      # Open-Meteo ERA5, 2 points
.venv\Scripts\python -m ftr.data.build all             # parquet, EDA, 516-cell region, tensors
.venv\Scripts\python -m ftr.forecast_eval              # free-flow, historical average, seasonal naive, LightGBM
.venv\Scripts\python -m ftr.train --model lstm         # graph-free LSTM
.venv\Scripts\python -m ftr.train --model gwnet        # Graph WaveNet (~50 min on an 8 GB GPU)
.venv\Scripts\python -m ftr.forecast_eval --combine lstm gwnet
.venv\Scripts\python -m ftr.routing.graph              # OSM drive network (Overpass), cached
.venv\Scripts\python -m ftr.routing.regret --methods freeflow snaive histavg lgbm lstm gwnet
.venv\Scripts\python -m ftr.ablations --model gwnet
.venv\Scripts\python -m ftr.viz.figures
.venv\Scripts\python -m ftr.viz.demo                   # outputs/figures/demo.html
```

Tables are written to `outputs/metrics/` (tracked in git), figures to `outputs/figures/`,
predictions to `outputs/preds/`. If the IBB portal refuses scripted downloads, the downloader
prints the file list to fetch in a browser into `data/raw/`.

## Paper
`paper/main.tex` is the 4-page IEEE conference paper. Its numbers and tables are generated from
`outputs/metrics` and the figures copied from `outputs/figures`:

```powershell
.venv\Scripts\python -m ftr.paper     # paper/generated/*.tex and paper/figures/*.pdf
cd paper; tectonic main.tex           # or upload the paper/ folder to Overleaf (pdfLaTeX)
```

`scripts\make_submission.py --video <YouTube link>` puts the video link into the abstract, checks
the course rules (4 pages, links open without a login) and writes the final PDF to `submission/`.

## Layout
`src/ftr/data` (download, cleaning, cells, dataset), `src/ftr/models` (baselines, LightGBM,
LSTM, Graph WaveNet), `src/ftr/train.py`, `src/ftr/forecast_eval.py`, `src/ftr/routing`
(OSM graph, edge-to-cell shares, edge speeds, time-dependent A*, regret), `src/ftr/viz`
(figures, route maps, demo), `tests/` (pytest). Results log: `docs/LOG.md`.
