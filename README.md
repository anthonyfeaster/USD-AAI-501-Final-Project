
# Bay Wheels | Ridership Analysis & Hourly Demand Forecasting

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)
![Statsmodels](https://img.shields.io/badge/Statsmodels-4051B5?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=flat-square&logo=git&logoColor=white)
![Git LFS](https://img.shields.io/badge/Git_LFS-555555?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

**University of San Diego | M.S. in Applied Artificial Intelligence | AAI 501 Final Project**

---

## Overview

**Where will riders need bikes in the next hour, and which stations may need bikes moved in or out?**

This project leverages approximately 3.5 million Bay Wheels trips from May through October 2026 to analyze ridership patterns and forecast hourly bike rentals at individual stations across the San Francisco Bay Area.

By combining exploratory data analysis, machine learning, and interactive visualizations, the project translates historical trip data into actionable insights that can support bike availability, station management, and rebalancing decisions.

## Interactive Dashboard

The interactive dashboard brings historical ridership and demand forecasts together, allowing users to explore how bike usage varies by time and location, visualize trip flows across the Bay Area, and identify stations that may benefit from rebalancing.

[![Launch Dashboard](https://img.shields.io/badge/Launch_Interactive_Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://baywheels-ridership.streamlit.app)

<img width="1457" height="837" alt="streamlit" src="https://github.com/user-attachments/assets/391b3bd2-3775-4e48-843c-93d5f6de545f" />

---

## Repository Structure

```text
USD-AAI-501-Final-Project/
│
├── data/                    # Raw and processed datasets
├── notebooks/               # Data analysis and modeling notebooks
├── figures/                 # Visualizations and model diagnostics
├── outputs/                 # Model and evaluation outputs
├── streamlit_dashboard/     # Interactive dashboard application
│   └── app.py               # Main Streamlit application
│
├── requirements.txt         # Project dependencies
├── .gitignore               # Git exclusion rules
├── .gitattributes           # Git LFS configuration
├── LICENSE                  # MIT License
└── README.md                # Project documentation
```

## Methodology

### 1. Data Collection

Historical trip data was obtained from the [Bay Wheels System Data](https://www.lyft.com/bikes/bay-wheels/system-data) repository, covering six months of ridership activity from May through October 2026.

### 2. Data Cleaning & Preparation

Monthly datasets were consolidated, cleaned, and standardized to establish a consistent foundation for exploratory analysis and predictive modeling.

### 3. Exploratory Data Analysis

Ridership patterns were examined across several dimensions:

- Hourly, daily, and monthly rental activity
- Weekday and weekend usage patterns
- Geographic distribution of station activity
- Member and casual rider behavior
- Trip duration and station-level usage
- Bike arrivals, departures, and net station flows

### 4. Feature Engineering

Trip-level observations were aggregated into hourly rental counts for individual stations. Temporal, station-level, and lagged demand features were constructed to capture recurring usage patterns and recent rental activity.

### 5. Model Training & Evaluation

Three traditional machine learning models were evaluated against a Historical Average baseline to determine their effectiveness in forecasting hourly station-level rentals.

**Models Evaluated**

- Historical Average (Baseline)
- Linear Regression
- Random Forest
- Gradient Boosting

#### Chronological Evaluation

A chronological split was implemented to preserve the temporal structure of the dataset and prevent future information from influencing model training.

| Dataset | Period | Purpose |
| :--- | :--- | :--- |
| Training | May–August 2026 | Model training |
| Validation | September 2026 | Model selection and hyperparameter tuning |
| Testing | October 2026 | Final performance evaluation |

#### Evaluation Metrics

| Metric | Description |
| :--- | :--- |
| MAE | Mean Absolute Error — measures average absolute prediction error |
| RMSE | Root Mean Squared Error — places greater emphasis on larger prediction errors |
| R² | Coefficient of Determination — measures the proportion of variance explained |

### 6. Dashboard Development

An interactive Streamlit application integrates the project's analytical and predictive components into a unified platform, transforming historical data and forecasting results into accessible, actionable insights.

The dashboard enables users to:

- Explore historical ridership trends and rider behavior.
- Examine station-level activity and geographic usage patterns.
- Visualize bike movements across the Bay Area.
- Explore hourly station-level rental forecasts.
- Identify potential station rebalancing priorities.

#### Rebalancing Insights

Potential rebalancing priorities are identified by comparing expected departures with recent arrivals. Stations with higher expected departures may experience bike depletion, while stations with higher arrivals may experience bike accumulation.

These insights represent potential station imbalances rather than actual bike inventory levels.

## Getting Started

### Prerequisites

- Python
- Git
- Git LFS

### 1. Clone the Repository

```bash
git clone https://github.com/anthonyfeaster/USD-AAI-501-Final-Project.git
cd USD-AAI-501-Final-Project
```

### 2. Retrieve Large Data Files

```bash
git lfs install
git lfs pull
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the Dashboard

```bash
streamlit run streamlit_dashboard/app.py
```

The application can then be accessed locally at:

```text
http://localhost:8501
```

> **Note:** This repository contains large datasets managed through Git LFS. Ensure that Git LFS is installed and all required data files have been retrieved before running the application.

## Contributors

[Daniel Bertino](https://github.com/Danny4w) · [Sahana Chandran](https://github.com/sahanachandran) · [Anthony Feaster II](https://github.com/anthonyfeaster)


## License

This project's original source code is licensed under the [MIT License](LICENSE).

Third-party datasets remain subject to their respective terms of use.
