# Google Mumbai Data Challenge · PM2.5 Forecasting

Forecast hourly PM2.5 at Mumbai monitoring stations using data available when a forecast is issued. The final Zindi evaluation uses held-out observations and reports RMSE.

## Project work

- Built a feature pipeline around explicit issue times, reporting delays, station histories, and forecast horizons.
- Compared statistical models, time-series foundation models, and weather-conditioned forecasts using chronological replay.

## Evaluation

**31.25** · best recorded PM2.5 RMSE, lower is better. The recorded value was 31.25394944, with submission comment `B549` and ID `239B9RKL`.

[Official challenge information](https://zindi.world/competitions/google-mumbai-data-challenge/)

## Forecast design

Historical replay held the forecast issue time fixed for each backtest. The feature pipeline excluded future observations and compared reporting gaps of zero, one, three, and five days. Seven- and 28-day references provided controls for tree models and time-series foundation models.

| Local three-day-gap replay | Recent RMSE | Seasonal stress RMSE |
| --- | ---: | ---: |
| 7-day reference | 14.43 | 74.53 |
| 28-day reference | 19.14 | 51.10 |
| Residual CatBoost | 12.36 | 61.60 |
| Weather-conditioned trees | 14.71 | 74.78 |

These local results come from chronological development windows. They complement the separate Zindi result above. The seasonal comparison shows why a longer-history baseline remained valuable even when tree models led the recent-window replay.

## Check the forecasting code

The Python modules cover observation cutoffs, feature generation, time-series backtesting, and forecast export. Use Python 3.12 and an isolated environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest==8.3.5
export PYTHONPATH=src
python -m mumbai.cli --help
python -m pytest -q tests/test_contracts.py
```

The five tests exercise the time cutoff, scoring, and feature-availability checks on generated inputs. Replaying the competition needs the original inputs and candidate artifacts. The related AirBreak prototype shows how a school might use forecast windows for planning outdoor activities. [AirBreak Mumbai](https://github.com/rajpatilrobotics/airbreak-mumbai)
