# Bay Wheels | Hourly Bike Rental Forecasting

Where will riders need bikes in the next hour, and which stations may need bikes moved in or out? This project uses roughly 3.5 million Bay Wheels trips from May through October 2026 to analyze ridership across the San Francisco Bay Area and forecast next-hour rentals at individual stations.

The interactive Streamlit dashboard lets you compare ridership across times and locations, see where trips start and end, and view station-level forecasts. It also compares expected departures with recent arrivals to flag stations that may benefit from rebalancing.

**[Launch the Bay Wheels Dashboard →](https://baywheels-ridership.streamlit.app)** to explore ridership patterns and hourly demand across the Bay Area.

<img width="1457" height="837" alt="streamlit" src="https://github.com/user-attachments/assets/4c18042c-1a53-46bb-b7e1-b7e07e75a562" />

## Methodology

We use [Lyft Bay Wheels trip data](https://www.lyft.com/bikes/bay-wheels/system-data) from May through October 2026 to forecast next-hour rentals at each departure station. Recorded rentals serve as a proxy for demand.

| Step | Approach |
| :--- | :--- |
| Data cleaning and preparation | Clean the raw trip records and aggregate rentals by departure station and hour. Include zero-rental hours within each station’s observed activity period. | 
| Exploratory analysis | Examine ridership by hour, weekday, month, and station to uncover patterns in the data. |
| Feature engineering | Use calendar features and rental counts from 1, 24, and 168 hours earlier. |
| Modeling | Train Linear Regression, Random Forest, and Histogram-Based Gradient Boosting. The baseline averages historical rentals for the same station, weekday, and hour. |

**Chronological evaluation**

| Period | Use |
| :--- | :--- |
| May–August | Train the candidate models. |
| September | Select the model with the lowest validation MAE. |
| May–September | Refit the selected model. |
| October | Compare the refitted model with the baseline using MAE, RMSE, and R². |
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
