# Bay Wheels | Hourly Bike Rental Forecasting

Where will riders need bikes in the next hour, and which stations may need bikes moved in or out? This project uses roughly 3.5 million Bay Wheels trips from May through October 2026 to forecast hourly rentals at individual stations and examine how bikes move across the San Francisco Bay Area. The forecasts estimate how many rentals to expect, while the trip-flow analysis shows which stations consistently gain or lose bikes throughout the day.

**[Explore the interactive Streamlit dashboard](https://baywheels-ridership.streamlit.app)** for ridership patterns, station maps, and hourly forecasts.

<img width="1457" height="837" alt="streamlit" src="https://github.com/user-attachments/assets/4c18042c-1a53-46bb-b7e1-b7e07e75a562" />


## Methodology

1. **Prepare the data.** Clean the [Lyft Bay Wheels trip records](https://www.lyft.com/bikes/bay-wheels/system-data) and aggregate rentals by departure station and hour. Include hours with zero recorded rentals during each station’s observed activity period.
2. **Explore ridership patterns.** Examine how rental activity varies by hour, weekday, month, and station.
3. **Engineer forecasting features.** Use calendar features and rental counts from 1, 24, and 168 hours earlier to forecast the next hour. Recorded rentals serve as a proxy for demand.
4. **Compare models.** Train Linear Regression, Random Forest, and histogram-based Gradient Boosting. Compare them with a baseline that uses historical averages for the same station, weekday, and hour.
5. **Evaluate chronologically.** Train on May–August data and use September validation MAE to select a machine-learning model. Refit the selected model on May–September data and evaluate it against the baseline on held-out October data using MAE, RMSE, and R².

## Repository structure

| Path | Contents |
| --- | --- |
| [`data/`](data/) | Combined and cleaned trip data archives |
| [`notebooks/`](notebooks/) | Data preparation, cleaning, exploratory analysis, feature engineering, and model evaluation |
| [`figures/`](figures/) | Ridership plots, forecast diagnostics, and feature importance |
| [`outputs/`](outputs/) | Saved model and evaluation files |
| [`streamlit_dashboard/`](streamlit_dashboard/) | Interactive dashboard |
| [`requirements.txt`](requirements.txt) | Python dependencies |

## Run locally

Install Git LFS, then run these commands from the repository root.

```bash
git lfs pull
python -m pip install -r requirements.txt
streamlit run streamlit_dashboard/app.py
```

To reproduce the modeling workflow, run the [feature engineering notebook](notebooks/04_lyft_bike_feature_engineering.ipynb) from `notebooks/` to generate `data/baywheels_model_ready.csv`, then run the [model training and evaluation notebook](notebooks/05_lyft_bike_model_training_evaluation.ipynb).

## Team

**University of San Diego · AAI 501 · Team 4**

[Daniel Bertino](https://github.com/Danny4w) · [Sahana Chandran](https://github.com/sahanachandran) · [Anthony Feaster II](https://github.com/anthonyfeaster)
