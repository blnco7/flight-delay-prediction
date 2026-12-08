# Pre-Departure Flight Delay & Disruption Prediction (2024)

An end-to-end data science and SQL analytics project predicting whether a commercial flight will arrive at least **15 minutes late** (`arr_delay >= 15`), built strictly with **pre-departure schedule and historical features** to prevent data leakage.

## Business Problem & Scope
Airlines lose substantial operational margin from cascading arrival delays, missed passenger connections, and crew/gate rescheduling. While post-departure metrics (such as actual taxi-out time or departure delay) strongly correlate with late arrivals, they are unavailable when planning ahead. This project evaluates how much predictive signal exists **before takeoff** across **7,079,081** US commercial flights from 2024 (**6,965,267** completed flights after removing cancelled and diverted operations).

---

## Key SQL & Exploratory Insights (DuckDB)
Using **DuckDB** (`WITH` CTEs and SQL window functions `RANK()`, `LAG()`, and `DENSE_RANK()`), exploratory analysis uncovered clear operational bottlenecks:

* **Baseline Delay Prevalence:** **20.82%** of completed 2024 flights arrived 15+ minutes late (`1,449,972` delayed vs. `5,515,295` on time).
* **Cascading Daily Delays:** Delay rates more than triple across the operating day—from **9.06%** at `05:00` and **9.58%** at `06:00` up to **30.44%** at `20:00` as early turnaround delays propagate through aircraft rotations.
* **Airport Hourly Congestion:** Departure hours with `31+` scheduled flights at the same origin experience a **22.12%** delay rate compared to **18.95%** during low-volume hours (`1–5` flights).
* **High-Delay Hubs (>=20,000 flights):** **MIA** (`27.83%`), **DFW** (`27.10%`), **CLT** (`27.04%`), and **FLL** (`26.73%`) recorded the highest arrival delay rates.

![Delay Rate by Departure Hour](images/delay_by_dep_hour.png)
![Delay Rate by Airport Congestion](images/delay_by_congestion.png)

---

## Methodology & Leakage Prevention
1. **Strict Pre-Departure Feature Set:** Excluded all post-takeoff and post-arrival variables (`dep_delay`, `taxi_out`, `wheels_off`, `air_time`, `actual_elapsed_time`, and delay-cause breakdowns).
2. **Chronological Train/Test Split:** Trained on **Jan–Sep 2024** schedules and evaluated on unseen **Oct–Dec 2024** schedules to prevent temporal leakage.
3. **Train-Only Historical Encoding:** Computed `carrier_hist_delay_rate` and `origin_hist_delay_rate` strictly on the training split before mapping to the test set.
4. **Imbalance-Aware Evaluation:** Evaluated models with **ROC-AUC**, **PR-AUC**, and **threshold-tuned F1-score** rather than raw accuracy.

---

## Model Results (Oct–Dec 2024 Test Set)

| Model | ROC-AUC | PR-AUC | F1-Score | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Logistic Regression** | `0.6121` | `0.2253` | `0.0238` *(at 0.50)* | Linear baseline (`StandardScaler` + `OneHotEncoder`) |
| **LightGBM** | `0.6342` | `0.2428` | **`0.3259`** *(at `0.15`)* | Gradient boosted trees with native categorical splits |

> **Threshold Tuning:** Because delayed flights represent ~21% of traffic, the default `0.50` probability cutoff leaves Recall near zero (`F1 = 0.0064`). Lowering the decision threshold to **`0.15`** raises **F1 to `0.3259`**, capturing **58.64% of actual delays (Recall = `0.5864`)** at **22.56% Precision (`0.2256`)** for proactive disruption alerts.

![Top Feature Drivers](images/feature_importance.png)

---

## Repository Structure

```text
flight-delay-prediction/
├── data/                                    # Local datasets (excluded from Git via .gitignore)
│   ├── flight_data_2024.csv                 # Raw 2024 BTS flight dataset (~7.08M rows)
│   ├── flight_data_2024_sample.csv          # Initial 10k-row exploration sample
│   ├── flights_featured.csv                 # Cleaned & engineered pre-departure dataset
│   └── train_sample_250k.csv                # Reproducible 250k training subset for fast iteration
├── images/
│   ├── delay_by_dep_hour.png
│   ├── delay_by_congestion.png
│   └── feature_importance.png
├── notebooks/
│   ├── 01_eda_and_sql.ipynb
│   └── 02_feature_engineering_and_modeling.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```
## How to Reproduce

1. Clone the repository and install dependencies:
```bash
pip install -r requirements.txt
```
2. Download the Flight Delay Dataset — 2024 from Kaggle and place `flight_data_2024.csv` (and optionally `flight_data_2024_sample.csv`) inside a data/ folder in the project root.
3. Run `notebooks/01_eda_and_sql.ipynb` to clean the raw dataset, execute DuckDB SQL queries, generate charts, and export `data/flights_featured.csv`.
4. Run `notebooks/02_feature_engineering_and_modeling.ipynb` to train the models and reproduce the evaluation metrics.
---

> [!NOTE]
> Development & Tooling: This project was developed with AI-assisted coding and architectural guidance (used for structuring the leak-free ML workflow, DuckDB SQL queries, and documentation), with all data exploration, pipeline execution, validation, and result verification performed locally.
