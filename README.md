# Google Mumbai Data Challenge 2026 · PM2.5 Forecasting

We built a machine learning pipeline to forecast hourly fine-particle pollution at four Mumbai monitoring stations. The central challenge was forecasting from **the readings actually available when a forecast was issued**. We built simple seasonal baselines first, then tested CatBoost, time-series foundation models, and issued weather forecasts to see which approaches held up as observations became stale.

| Best recorded RMSE | Direction | Submission comment | Submission ID |
| ---: | --- | --- | --- |
| **31.25 µg/m³** (`31.25394944`) | Lower is better | `B549` | `239B9RKL` |

[Official challenge](https://zindi.world/competitions/google-mumbai-data-challenge/) · [Forecast design](#the-v549-forecast) · [Run the source checks](#run-the-source-checks) · [AirBreak Mumbai](https://airbreak-mumbai.vercel.app/)

## The challenge

Google ran the challenge on Zindi with programme partner Beyond. The forecasting task used monitoring data from India's Central Pollution Control Board (CPCB). It ran from **26 October to 10 November 2026**, spanning Diwali on **8 November**. The organizers used observations from **11–12 November** for the final private scoring window. That distinction mattered because the evaluation period came after the submission deadline. [Competition brief](https://zindi.world/competitions/google-mumbai-data-challenge/) · [Diwali date](https://www.indiapost.gov.in/holidays-list)

The target was hourly **PM2.5 concentration in micrograms per cubic metre**. The full submission template contained **2,592 station-hour rows** with `ID` and `Target` columns. The 48-hour private scoring window covered **192 scheduled station-hours** across four stations. The metric was **root mean squared error (RMSE)**, which gives larger misses more weight. [Data and submission format](https://zindi.world/competitions/google-mumbai-data-challenge/data)

| Station | Monitoring agency |
| --- | --- |
| Borivali East | IITM |
| Malad West | IITM |
| Byculla | BMC |
| Shivaji Nagar | BMC |

## How we built the forecast

1. **Reconciled the station histories.** We aligned observations by station and hour in India Standard Time. An hour built from 15-minute readings required at least three valid quarters and became available at the end of its last contributing interval. We gave the official data precedence on overlaps and added supplementary CPCB and OpenCity history for development. The initial audit expanded coverage from **47,116 official station-hours** to **87,806 unique station-hours**.
2. **Made time availability explicit.** Each replay had a forecast issue time and an observation cutoff. The pipeline built lag, same-hour history, recent variability, calendar, missingness, and horizon features using only readings available at that cutoff. We tested **0-, 1-, 3-, and 5-day reporting gaps** as sensitivity scenarios for stale observations.
3. **Built controls before testing more complex models.** The 7-day and 28-day references established a seasonal baseline. We compared direct, robust, and residual CatBoost models, then tested Chronos and TimesFM for long forecast horizons. Weather experiments used fields from issued forecast runs, including temperature, humidity, wind, precipitation, and boundary-layer height. The weather checks also considered when the source run would have been available.
4. **Compared late-stage forecasts.** We tested targeted residual calibration and a separate V581 experiment that blended a Chronos-based update from an archived ECMWF forecast into a frozen base forecast. For each export, we checked that every template ID appeared once, in order, with a finite, non-negative prediction.

## The V549 forecast

V549 used a frozen base forecast and an independent **TimesFM 2.5** prediction. We trained a CatBoost model to predict TimesFM's residual error from earlier official station histories around seasonal events. Each historical replay refitted that correction using only targets available by its own cutoff. The final calibration used the official station histories. The augmented history described above was part of earlier experiments. [Google TimesFM 2.5 model card](https://huggingface.co/google/timesfm-2.5-200m-pytorch)

For the targeted post-event hours, we blended **75% base forecast and 25% calibrated TimesFM**. We then formed a higher-pollution scenario by multiplying the blend by **1.10** and adding **1 µg/m³**. This was a fixed scenario adjustment. Its prediction-interval coverage was outside the evaluation.

An archived replay regenerated the released V549 CSV byte for byte after fresh TimesFM inference and a fresh CatBoost fit, using the frozen base forecast. The source checks below cover the reusable components of the workflow using generated data.

## What the backtests showed

We replayed historical forecasts in 48-hour windows, applying an issue time and observation cutoff to each window. Because historical publication delays were unknown, the reporting gaps were simulated. This comparison fixes a **three-day gap**. The table reports local development RMSE in µg/m³.

| Candidate | Recent windows ↓ | Seasonal stress windows ↓ | Later recent window ↓ |
| --- | ---: | ---: | ---: |
| 7-day reference | 14.43 | 74.53 | 21.00 |
| 28-day reference | 19.14 | **51.10** | 28.97 |
| CatBoost with augmented history | 13.13 | 66.05 | 19.06 |
| Robust CatBoost | 12.65 | 56.19 | 17.75 |
| Residual CatBoost | **12.36** | 61.60 | **17.43** |
| Weather-conditioned trees | 14.71 | 74.78 | 21.47 |

Residual CatBoost led the recent windows in this comparison. The 28-day reference led the selected seasonal stress windows, which made longer-history baselines worth keeping. In a separate matched comparison using the same shorter training range, issued weather improved recent-window RMSE from **16.36 to 14.71**. Some historical windows were reused during development, so these experiments show performance under the stated conditions.

## From forecasts to a school-planning prototype

We built **AirBreak Mumbai** to explore how a school could use hourly forecasts when planning an outdoor period. A teacher can compare feasible time windows around lessons, breaks, and shared spaces, then use forecast uncertainty to understand how much the recommendation depends on the forecast. The prototype demonstrates that workflow with illustrative values. Live data integration and school outcomes were outside its evaluation. [Open the AirBreak prototype](https://airbreak-mumbai.vercel.app/) · [AirBreak project README](https://github.com/rajpatilrobotics/airbreak-mumbai)

## Run the source checks

The source uses **Python 3.12**, pandas and NumPy for time-series handling, and CatBoost and scikit-learn for tree models. The checks run on CPU with generated inputs. They cover hourly aggregation, future-information leakage, RMSE aggregation, weather availability, and forecast context slicing. The Chronos test uses a lightweight stand-in for the pretrained model.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest==8.3.5
export PYTHONPATH=src
python -m mumbai.cli --help
python -m pytest -q tests/test_contracts.py
```

| File | Purpose |
| --- | --- |
| [`data.py`](src/mumbai/data.py) | Station data ingestion, hourly aggregation, and availability timestamps |
| [`features.py`](src/mumbai/features.py) | Station history and time-aware forecast features |
| [`models.py`](src/mumbai/models.py) and [`pretrained.py`](src/mumbai/pretrained.py) | Tree-model and pretrained forecasting interfaces |
| [`validation.py`](src/mumbai/validation.py) and [`weather.py`](src/mumbai/weather.py) | Chronological validation, scoring, and weather availability checks |
| [`experiments.py`](src/mumbai/experiments.py) | Backtest orchestration and submission validation |
| [`test_contracts.py`](tests/test_contracts.py) | Five tests using generated inputs |

The repository contains selected forecasting source and its local tests. A full competition replay also requires the original competition inputs, research configurations, archived weather, and model artifacts. Data access and attribution information are available from the organizer. [Competition data](https://zindi.world/competitions/google-mumbai-data-challenge/data)
