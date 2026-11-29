# Forecast, Then Route

Day-ahead traffic prediction for route planning in Istanbul.
CSE 445 Deep Learning course project, Akdeniz University, Computer Engineering.

Özkan Damdelen, Muhammed İkbal Ceyhan

We forecast the next day's 24 hourly mean speeds for geohash cells of Istanbul from the
IBB Hourly Traffic Density open data, map them onto the OpenStreetMap road network and plan
time-dependent routes. Forecasters are compared by forecast error and by routing regret
against the traffic that actually happened.

## Data
- IBB Hourly Traffic Density (data.ibb.gov.tr), IBB Open Data License
- Open-Meteo historical weather (ERA5), CC BY 4.0
- OpenStreetMap road network (ODbL), via OSMnx

## Setup
```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python scripts\check_env.py
```

## Reproduce
`scripts\run_all.ps1` (added in phase 5) rebuilds the data, trains the models, evaluates and draws the figures.
