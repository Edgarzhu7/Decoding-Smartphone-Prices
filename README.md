# Mobile Phone Price Index Analysis Project

A comprehensive analysis of mobile phone price indices using both Traditional and Hedonic regression methods. This project implements multiple modeling approaches to calculate quality-adjusted price indices, comparing results across 14 different models (7 types × 2 time dimensions).

## 📊 Project Overview

This project calculates price indices for mobile phones using:
- **Traditional Jevons Index**: Unadjusted geometric mean price index based on actual market prices
- **Hedonic Price Index**: Quality-adjusted price index using regression models to control for product characteristics

The dataset covers **152 smartphone models** from **4 brands** (Apple 77, Samsung 34, Oppo 23, OnePlus 18), with quarterly Amazon prices (via Keepa) from 2018 Q4 to 2025 Q2. Because few models have prices before 2020, all reported indices start in **2020 Q1** (quarterly) or **2020** (annual).

This project is the code base for the honors thesis *Measuring Smartphone Price Decline: How Modeling and Index Construction Shape Inflation Estimates* (final version April 2, 2026). The LaTeX source of the submitted thesis is in `paper/`.

> **Specification change after the thesis**: the code now extends the thesis specification by adding storage capacity as a feature and one-hot encoding processor level (instead of the ordinal LabelEncoder used in the thesis), and every model has been rerun. All model outputs, regression tables, and coefficient plots in this repository come from that rerun. The figures in `paper/` still use the thesis specification. The model outputs that match the submitted thesis are preserved at the git tag `thesis-spec-final`. See "Results with Storage and One-Hot Processor Level" below.

## 🎯 Key Objectives

1. **Calculate Price Indices**: Compute both Traditional and Hedonic Jevons indices for quarterly and annual data
2. **Quality Adjustment**: Use hedonic regression to control for product characteristics when measuring price changes
3. **Method Comparison**: Compare different modeling approaches (Lasso, Delta, Time Dummy, Error Features)
4. **Time Series Analysis**: Analyze price trends and quality-adjusted price changes over time

## 📁 Project Structure

```
ECON 495/
├── Dataset.xlsx                              # Main dataset with product features and prices
├── quarter/                                  # Quarterly models
│   ├── quarterly_jevons_index_calculator.py # Traditional Jevons Index (quarterly)
│   ├── lasso_price_prediction.py            # Basic Lasso Hedonic model
│   ├── predicted_jevons_index_calculator.py # Basic Hedonic Jevons Index
│   ├── predicted_jevons_index_with_error.py # Basic Hedonic with Error Feature
│   ├── lasso_delta_price_change.py          # Delta Model (Lasso)
│   ├── lasso_delta_price_change_with_error.py # Delta Model with Error Feature
│   ├── ols_delta_price_change.py            # OLS Delta Model
│   └── lasso_time_dummy_model.py            # Time Dummy Model (OLS)
├── annual/                                   # Annual models
│   ├── annually_jevons_index_calculator.py  # Traditional Jevons Index (annual)
│   ├── lasso_price_prediction_annual.py     # Basic Lasso Hedonic model (annual)
│   ├── predicted_annual_jevons_index_calculator.py # Basic Hedonic Jevons Index (annual)
│   ├── predicted_annual_jevons_index_with_error.py # Basic Hedonic with Error Feature (annual)
│   ├── lasso_delta_price_change_annual.py   # Delta Model (Lasso, annual)
│   ├── lasso_delta_price_change_annual_with_error.py # Delta Model with Error Feature (annual)
│   ├── ols_delta_price_change_annual.py     # OLS Delta Model (annual)
│   └── lasso_time_dummy_model_annual.py     # Time Dummy Model (annual, OLS)
├── run_all_models_and_generate_report.py    # Master script to run all models and generate PDF report
├── generate_regression_tables.py            # Per-period regression tables (PDF) -> regression_tables/
├── plot_feature_coefficients.py             # Coefficient-over-time plots with bootstrap 95% CIs -> coefficient_plots/
├── keepa/                                    # Scripts used to collect ASINs and Keepa price histories
├── paper/                                    # LaTeX source and figures of the final submitted thesis
├── requirement.txt                           # Python dependencies
└── README.md                                 # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.7+
- Virtual environment (recommended)

### Installation

1. **Clone or download the repository**

2. **Create and activate virtual environment**:
```bash
# Create virtual environment
python -m venv env

# Activate virtual environment
# On macOS/Linux:
source env/bin/activate
# On Windows:
env\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirement.txt
```

### Run All Models

To run all 14 models and generate a comprehensive PDF report:

```bash
python run_all_models_and_generate_report.py
```

This will:
- Run all 8 quarterly scripts (7 model types; Basic Hedonic has two scripts)
- Run all 8 annual scripts
- Generate a comprehensive PDF report with cumulative results
- Output Excel files for each model

**Output**: `Model_Results_Summary_[timestamp].pdf`

### Run Individual Models

#### Quarterly Models

```bash
# Traditional Jevons Index
cd quarter
python quarterly_jevons_index_calculator.py

# Basic Lasso Hedonic
python lasso_price_prediction.py

# Basic Hedonic with Error Feature
python predicted_jevons_index_with_error.py

# Delta Model (Lasso)
python lasso_delta_price_change.py

# Delta Model with Error Feature
python lasso_delta_price_change_with_error.py

# OLS Delta Model
python ols_delta_price_change.py

# Time Dummy Model
python lasso_time_dummy_model.py
```

#### Annual Models

```bash
# Traditional Jevons Index
cd annual
python annually_jevons_index_calculator.py

# Basic Lasso Hedonic
python lasso_price_prediction_annual.py

# Basic Hedonic with Error Feature
python predicted_annual_jevons_index_with_error.py

# Delta Model (Lasso)
python lasso_delta_price_change_annual.py

# Delta Model with Error Feature
python lasso_delta_price_change_annual_with_error.py

# OLS Delta Model
python ols_delta_price_change_annual.py

# Time Dummy Model
python lasso_time_dummy_model_annual.py
```

## 📈 Models Overview

This project implements **14 models** across two dimensions:

### Model Types (7 types)

| # | Model Type | Description | Regression Method |
|---|-----------|-------------|-------------------|
| 1 | **Traditional Jevons Index** | Unadjusted geometric mean index based on actual prices | None (direct calculation) |
| 2 | **Basic Hedonic** | Hedonic regression with independent period models | LassoCV |
| 3 | **Basic Hedonic + Error** | Basic model with previous period's prediction error as feature | LassoCV |
| 4 | **Delta Model** | Direct modeling of log price changes (differences) | LassoCV |
| 5 | **Delta Model + Error** | Delta model with previous period's error as feature | LassoCV |
| 6 | **OLS Delta Model** | Direct modeling of log price changes using OLS (no regularization) | OLS (Ordinary Least Squares) |
| 7 | **Time Dummy Model** | Pooled regression with time dummy variable | OLS (Ordinary Least Squares) |

### Time Dimensions (2 dimensions)

- **Quarterly**: Uses quarterly price data (2018 Q4 - 2025 Q2)
- **Annual**: Uses annual aggregated data (average of quarterly prices per year)

### Model Matrix

| Model Type | Quarterly | Annual |
|-----------|-----------|--------|
| Traditional Jevons Index | ✅ | ✅ |
| Basic Hedonic | ✅ | ✅ |
| Basic Hedonic + Error | ✅ | ✅ |
| Delta Model (Lasso) | ✅ | ✅ |
| Delta Model + Error | ✅ | ✅ |
| OLS Delta Model | ✅ | ✅ |
| Time Dummy Model | ✅ | ✅ |

## 🔍 Model Details

### 1. Traditional Jevons Index

**Method**: Direct calculation without quality adjustment

**Formula**:
$$I_{t,t-1}^{Jevons} = \exp\left(\frac{1}{N} \sum_i (\ln P_{i,t} - \ln P_{i,t-1})\right)$$

**Key Features**:
- ✅ No quality adjustment
- ✅ Reflects actual market price changes
- ✅ Serves as baseline for comparison

**Prediction Range**: From one period before market entry to one period after market exit (up to 2025 Q2 / 2025)

**Output Files**:
- **Traditional Jevons Indices** (see Output Files section below):
  - Quarterly: `quarter/Quarterly_Jevons_Index_Results.xlsx`
  - Annual: `annual/Annual_Jevons_Index_Results.xlsx`

**Files**:
- Quarterly: `quarter/quarterly_jevons_index_calculator.py`
- Annual: `annual/annually_jevons_index_calculator.py`

---

### 2. Basic Hedonic Model

**Method**: Independent Lasso regression for each period

**Formula**:
$$\ln P_{i,t} = \alpha + \sum_j \beta_j X_{ij} + \epsilon_{i,t}$$

**Key Features**:
- ✅ Quality adjustment through feature control
- ✅ Independent model for each period
- ✅ Generates PDF regression reports (coefficients, confidence intervals, p-values)
- ✅ Automatic alpha selection via LassoCV

**Prediction Range**: 
- **`lasso_price_prediction.py`**: Predicts prices for **all products that have at least one observed price** across **all periods** (from 2020 Q1 / 2020 onwards)
- **`predicted_jevons_index_calculator.py`**: Predicts prices for each product **only during its lifecycle** (from one period before market entry to one period after market exit, up to 2025 Q2 / 2025)

**Output Files**:
- **Predicted Prices & Model Summary**: 
  - Quarterly: `quarter/Lasso_Price_Predictions.xlsx` - Contains predicted prices for each product, model performance summary (R², alpha, selected features), and feature importance
  - Annual: `annual/Lasso_Price_Predictions_Annual.xlsx` - Same structure for annual data
- **Regression Statistics (PDF Report)**:
  - Quarterly: `quarter/Lasso_Regression_Summary.pdf` - Detailed regression statistics for each quarter including coefficients, confidence intervals (95% CI), p-values, and standard errors with significance stars
  - Annual: `annual/Lasso_Regression_Summary_Annual.pdf` - Same structure for annual data
- **Hedonic Jevons Indices**: Calculated separately using `predicted_jevons_index_calculator.py` (see Output Files section below)

**Files**:
- Quarterly: `quarter/lasso_price_prediction.py` (predicts all products × all periods)
- Quarterly: `quarter/predicted_jevons_index_calculator.py` (predicts only during product lifecycle)
- Annual: `annual/lasso_price_prediction_annual.py` (predicts all products × all periods)
- Annual: `annual/predicted_annual_jevons_index_calculator.py` (predicts only during product lifecycle)

---

### 3. Basic Hedonic + Error Feature

**Method**: Sequential training with previous period's prediction error as an additional feature

**Formula**:
$$\ln P_{i,t} = \alpha + \sum_j \beta_j X_{ij} + \gamma \cdot \text{error}_{i,t-1} + \epsilon_{i,t}$$

where $\text{error}_{i,t-1} = \ln P_{i,t-1}^{actual} - \ln P_{i,t-1}^{predicted}$

**Key Features**:
- ✅ Quality adjustment
- ✅ Captures time-series dependencies
- ✅ Error feature helps model learn prediction bias

**Prediction Range**: From one period before market entry to one period after market exit (up to 2025 Q2 / 2025)

**Output Files**:
- **Hedonic Jevons Indices** (see Output Files section below):
  - Quarterly: `quarter/Predicted_Jevons_Index_With_Error_Results.xlsx`
  - Annual: `annual/Predicted_Annual_Jevons_Index_With_Error_Results.xlsx`

**Files**:
- Quarterly: `quarter/predicted_jevons_index_with_error.py`
- Annual: `annual/predicted_annual_jevons_index_with_error.py`

---

### 4. Delta Model (Lasso)

**Method**: Direct modeling of log price changes (differences) between consecutive periods using Lasso regression

**Formula**:
$$\ln P_{i,t+1} - \ln P_{i,t} = \alpha + \sum_j \beta_j X_{ij} + \epsilon_i$$

**Key Features**:
- ✅ Directly models price changes (not absolute prices)
- ✅ Quality adjustment through feature control
- ✅ Avoids accumulation of prediction errors
- ✅ Also computes out-of-fold (OOF) predictions as a diagnostic (`R2_OOF`, `Jevons_Predicted` in `Model_Summary_Delta`); the index itself uses the full-sample model's predictions (see note under Methodology)
- ✅ Automatic feature selection via Lasso
- ✅ More accurate Hedonic Jevons Index

**Prediction Range**: From one period before market entry to one period after market exit (up to 2025 Q2 / 2025)

**Output Files**:
- **Traditional and Hedonic Jevons Indices** (see Output Files section below):
  - Quarterly: `quarter/Lasso_Delta_Models1.xlsx` (`quarter/Lasso_Delta_Models.xlsx` is an old output from Nov 2025)
  - Annual: `annual/Lasso_Delta_Models_Annual.xlsx`

**Files**:
- Quarterly: `quarter/lasso_delta_price_change.py`
- Annual: `annual/lasso_delta_price_change_annual.py`

**Why Delta Model?**
- Traditional methods predict absolute prices and then compute changes, which can accumulate errors
- Delta model directly models changes, which is more stable and avoids error accumulation
- The relationship between features and price changes may be more stable than the relationship between features and absolute prices

---

### 5. Delta Model + Error Feature

**Method**: Combines Delta model approach with error feature from previous period pair

**Formula**:
$$\ln P_{i,t+1} - \ln P_{i,t} = \alpha + \sum_j \beta_j X_{ij} + \gamma \cdot \text{error}_{i,t-1} + \epsilon_i$$

**Key Features**:
- ✅ Directly models price changes
- ✅ Quality adjustment
- ✅ Captures time-series dependencies
- ✅ Avoids error accumulation

**Prediction Range**: From one period before market entry to one period after market exit (up to 2025 Q2 / 2025)

**Output Files**:
- **Traditional and Hedonic Jevons Indices** (see Output Files section below):
  - Quarterly: `quarter/Lasso_Delta_Models_With_Error.xlsx`
  - Annual: `annual/Lasso_Delta_Models_Annual_With_Error.xlsx`

**Files**:
- Quarterly: `quarter/lasso_delta_price_change_with_error.py`
- Annual: `annual/lasso_delta_price_change_annual_with_error.py`

---

### 6. OLS Delta Model

**Method**: Direct modeling of log price changes (differences) between consecutive periods using OLS regression

**Formula**:
$$\ln P_{i,t+1} - \ln P_{i,t} = \alpha + \sum_j \beta_j X_{ij} + \epsilon_i$$

**Key Features**:
- ✅ Directly models price changes (not absolute prices)
- ✅ Quality adjustment through feature control
- ✅ Avoids accumulation of prediction errors
- ✅ Uses **OLS** instead of Lasso (no regularization, no feature selection)
- ✅ All features are included in the model
- ✅ Simpler model with direct coefficient interpretation

**Prediction Range**: From one period before market entry to one period after market exit (up to 2025 Q2 / 2025)

**Output Files**:
- **Traditional and Hedonic Jevons Indices** (see Output Files section below):
  - Quarterly: `quarter/OLS_Delta_Models.xlsx`
  - Annual: `annual/OLS_Delta_Models_Annual.xlsx`

**Files**:
- Quarterly: `quarter/ols_delta_price_change.py`
- Annual: `annual/ols_delta_price_change_annual.py`

**Comparison with Lasso Delta Model**:
- **OLS Delta**: Includes all features, simpler interpretation, no regularization
- **Lasso Delta**: Automatic feature selection, handles multicollinearity, may be more robust with many features

---

### 7. Time Dummy Model

**Method**: Pooled regression across two consecutive periods with a time dummy variable

**Formula**:
$$\ln P_{i,t} = \alpha + \sum_j \beta_j X_{ij} + \delta \cdot D_t + \epsilon_{i,t}$$

where $D_t = 0$ for period $t$ and $D_t = 1$ for period $t+1$

**Key Features**:
- ✅ Quality adjustment
- ✅ Adjacent periods share model parameters
- ✅ Time dummy coefficient directly reflects time effect
- ✅ More efficient (one model predicts two periods)
- ✅ Uses **OLS** (Ordinary Least Squares) instead of Lasso

**Prediction Range**: From one period before market entry to one period after market exit (up to 2025 Q2 / 2025)

**Jevons Index Calculation**:
- **Traditional**: Mean of actual log price differences
- **Hedonic**: Mean of predicted log price differences. Because product features do not change between the two periods, every product's predicted change equals the time-dummy coefficient, so the hedonic index for each period pair is that coefficient. The pair-wise estimates are then chained.

**Output Files**:
- **Traditional and Hedonic Jevons Indices** (see Output Files section below):
  - Quarterly: `quarter/Lasso_Time_Dummy_Models.xlsx`
  - Annual: `annual/Lasso_Time_Dummy_Models_Annual.xlsx`

**Files**:
- Quarterly: `quarter/lasso_time_dummy_model.py`
- Annual: `annual/lasso_time_dummy_model_annual.py`

---

## 📊 Features Used in Models

All hedonic models use **11 features** to control for product quality. Feature names and descriptions are defined once in `FEATURE_DESCRIPTIONS` in `quarter/lasso_price_prediction.py` and shared by the annual scripts. All features are standardized (StandardScaler) before fitting.

| # | Feature Name | Description | Source Column | Preprocessing |
|---|-------------|-------------|---------------|---------------|
| 1 | `is_ios` | Operating system (iOS vs Android) | `Company Name` | Apple = 1, Others = 0 |
| 2 | `mobile_weight_numeric` | Mobile weight (grams) | `Mobile Weight` | Extract numeric, default 200g |
| 3 | `ram_mem_numeric` | RAM memory (GB) | `RAM` or `Ram Mem` | Extract numeric, default 4GB |
| 4 | `front_camera_mp` | Front camera (MP) | `Front Camera` | Extract MP value, default 8MP |
| 5 | `max_mp_numeric` | Rear camera max MP | `Max_MP` | Convert to numeric, default 12MP |
| 6 | `num_cameras_numeric` | Number of cameras | `Num_Cameras` | Convert to numeric, default 2 |
| 7 | `storage_log2_gb` | Storage capacity, log2(GB) | `Model Name` (suffix such as "128GB") | Parse GB (TB × 1024), take log2; each +1 is a doubling of storage |
| 8 | `processor_midrange` | Midrange processor dummy | `Processor Level` | 1 if Midrange, else 0 (Entry Level is the baseline) |
| 9 | `processor_flagship` | Flagship processor dummy | `Processor Level` | 1 if Flagship, else 0 (Entry Level is the baseline) |
| 10 | `battery_capacity_numeric` | Battery capacity (mAh) | `Battery Capacity` | Extract numeric, default 3000mAh |
| 11 | `screen_size_numeric` | Screen size (inches) | `Screen Size` | Extract numeric, default 6.0 inches |

The thesis specification (git tag `thesis-spec-final`) used 9 features: no storage, and processor level as a single ordinal LabelEncoder variable (alphabetical: Entry Level = 0, Flagship = 1, Midrange = 2), which did not respect the natural order.

**Feature Importance (quarterly Basic Hedonic model, mean standardized coefficient across quarters)**:
1. **is_ios** (0.39): iOS vs Android brand premium
2. **ram_mem_numeric** (0.21): RAM capacity
3. **storage_log2_gb** (0.12; about 0.16–0.19 from 2023 on): storage capacity
4. **battery_capacity_numeric** (0.10): Battery capacity
5. **front_camera_mp** (0.09): Front camera
6. Other features: max back camera MP, weight, number of cameras, screen size. The processor dummies are close to zero on average (|coef| < 0.01).

## 📋 Output Files

This section lists output files that contain **Jevons Price Indices** calculations. For predicted prices, model summaries, and regression statistics, see the individual model descriptions above.

### Quarterly Model Outputs (Price Indices)

| Model | Output File | Description |
|-------|------------|-------------|
| Traditional Jevons Index | `quarter/Quarterly_Jevons_Index_Results.xlsx` | Traditional Jevons indices (unadjusted) |
| Basic Hedonic Jevons Index | `quarter/Predicted_Quarterly_Jevons_Index_Results.xlsx` | Hedonic Jevons indices from Basic Lasso model |
| Basic Hedonic + Error | `quarter/Predicted_Jevons_Index_With_Error_Results.xlsx` | Hedonic Jevons indices with error feature |
| Delta Model (Lasso) | `quarter/Lasso_Delta_Models1.xlsx` | Traditional and Hedonic Jevons indices from Lasso Delta model |
| Delta Model + Error | `quarter/Lasso_Delta_Models_With_Error.xlsx` | Traditional and Hedonic Jevons indices from Delta model with error feature |
| OLS Delta Model | `quarter/OLS_Delta_Models.xlsx` | Traditional and Hedonic Jevons indices from OLS Delta model |
| Time Dummy Model | `quarter/Lasso_Time_Dummy_Models.xlsx` | Traditional and Hedonic Jevons indices from Time Dummy model |

### Annual Model Outputs (Price Indices)

| Model | Output File | Description |
|-------|------------|-------------|
| Traditional Jevons Index | `annual/Annual_Jevons_Index_Results.xlsx` | Traditional Jevons indices (unadjusted) |
| Basic Hedonic Jevons Index | `annual/Predicted_Annual_Jevons_Index_Results.xlsx` | Hedonic Jevons indices from Basic Lasso model |
| Basic Hedonic + Error | `annual/Predicted_Annual_Jevons_Index_With_Error_Results.xlsx` | Hedonic Jevons indices with error feature |
| Delta Model (Lasso) | `annual/Lasso_Delta_Models_Annual.xlsx` | Traditional and Hedonic Jevons indices from Lasso Delta model |
| Delta Model + Error | `annual/Lasso_Delta_Models_Annual_With_Error.xlsx` | Traditional and Hedonic Jevons indices from Delta model with error feature |
| OLS Delta Model | `annual/OLS_Delta_Models_Annual.xlsx` | Traditional and Hedonic Jevons indices from OLS Delta model |
| Time Dummy Model | `annual/Lasso_Time_Dummy_Models_Annual.xlsx` | Traditional and Hedonic Jevons indices from Time Dummy model |

### Master Report

Running `run_all_models_and_generate_report.py` generates:
- **`Model_Results_Summary_[timestamp].pdf`**: PDF report with:
  - Quarterly and annual summary tables: final chained Jevons log index, cumulative deflation, and R² (price-change) for each model
  - Bar charts comparing traditional and hedonic cumulative indices
  - Short model descriptions

The quarterly and annual inflation-rate and chained-index figures in the thesis were made separately and are stored in `paper/`.

## 📊 Key Results Summary

These are the results reported in the final thesis (Tables 5 and 6), using the 9-feature thesis specification. For the rerun with storage and one-hot processor level, see the next section. They come from the model outputs of 2026-03-23 (`Model_Results_Summary_20260323_181004.pdf`).

### Quarterly Models (Cumulative from 2020 Q1 to 2025 Q2)

| Model | Final Chained Jevons Log Index | Cumulative Deflation | R² (price-change) |
|-------|-------------------------------|---------------------|-------------------|
| Traditional Jevons | -1.4231 | -75.90% | N/A |
| Levels Hedonic | -0.6759 | -49.13% | 0.1279 |
| Levels Hedonic with Lagged Errors | -0.7226 | -51.45% | 0.0936 |
| Price-Change Hedonic | -1.4110 | -75.61% | 0.2559 |
| Price-Change Hedonic with Lagged Errors | -1.4020 | -75.39% | 0.2772 |
| Price-Change Hedonic with OLS | -1.2952 | -72.62% | 0.4364 |
| Levels Hedonic with Time-Dummy Variables | -1.0399 | -64.65% | 0.0294 (partial R²) |

### Annual Models (Cumulative from 2020 to 2025)

| Model | Final Chained Jevons Log Index | Cumulative Deflation | R² (price-change) |
|-------|-------------------------------|---------------------|-------------------|
| Traditional Jevons | -1.2135 | -70.29% | N/A |
| Levels Hedonic | -0.7387 | -52.22% | 0.1915 |
| Levels Hedonic with Lagged Errors | -0.7325 | -51.93% | 0.1012 |
| Price-Change Hedonic | -1.1970 | -69.79% | 0.2498 |
| Price-Change Hedonic with Lagged Errors | -1.1968 | -69.79% | 0.2623 |
| Price-Change Hedonic with OLS | -1.1371 | -67.92% | 0.4226 |
| Levels Hedonic with Time-Dummy Variables | -0.8412 | -56.88% | 0.0821 (partial R²) |

**Notes**:
- The final chained Jevons log index is the cumulative log price change, summed over adjacent periods. Negative values mean prices fell.
- Cumulative deflation (%) = 100 × (exp(log index) − 1).
- For the time-dummy model, the predicted price change is the same for every product in an interval, so its price-change R² is near zero by construction. The table reports the time dummy's partial R² from the pooled levels regression instead.
- In the model naming used elsewhere in this README, "Levels Hedonic" is the Basic Hedonic model and "Price-Change Hedonic" is the Delta model.

## 📊 Results with Storage and One-Hot Processor Level (current code)

Rerun of all 16 scripts with the 11-feature specification above (`Model_Results_Summary_20261224_011341.pdf`). The thesis values are shown for comparison.

### Quarterly Models (Cumulative from 2020 Q1 to 2025 Q2)

| Model | Final Chained Jevons Log Index | Cumulative Deflation | Thesis Deflation | R² (price-change) |
|-------|-------------------------------|---------------------|------------------|-------------------|
| Traditional Jevons | -1.4231 | -75.90% | -75.90% | N/A |
| Levels Hedonic | -0.6787 | -49.27% | -49.13% | 0.1457 |
| Levels Hedonic with Lagged Errors | -0.7524 | -52.88% | -51.45% | 0.1075 |
| Price-Change Hedonic | -1.4134 | -75.67% | -75.61% | 0.2690 |
| Price-Change Hedonic with Lagged Errors | -1.4037 | -75.43% | -75.39% | 0.2762 |
| Price-Change Hedonic with OLS | -1.3012 | -72.78% | -72.62% | 0.4643 |
| Levels Hedonic with Time-Dummy Variables | -1.0802 | -66.05% | -64.65% | 0.0491 (partial R²) |

### Annual Models (Cumulative from 2020 to 2025)

| Model | Final Chained Jevons Log Index | Cumulative Deflation | Thesis Deflation | R² (price-change) |
|-------|-------------------------------|---------------------|------------------|-------------------|
| Traditional Jevons | -1.2135 | -70.29% | -70.29% | N/A |
| Levels Hedonic | -0.7621 | -53.33% | -52.22% | 0.1993 |
| Levels Hedonic with Lagged Errors | -0.7617 | -53.31% | -51.93% | 0.1050 |
| Price-Change Hedonic | -1.1931 | -69.67% | -69.79% | 0.2547 |
| Price-Change Hedonic with Lagged Errors | -1.1921 | -69.64% | -69.79% | 0.2725 |
| Price-Change Hedonic with OLS | -1.1296 | -67.68% | -67.92% | 0.4338 |
| Levels Hedonic with Time-Dummy Variables | -0.8720 | -58.19% | -56.88% | 0.0995 (partial R²) |

**What changed**:
- The thesis conclusions hold: Levels hedonic indices still show much less deflation than the traditional index, and price-change hedonic indices still track it closely. Levels and time-dummy deflation grows by about 1–1.4 percentage points.
- Fit of the levels models improves: price-level R² of the Basic Hedonic model rises from about 0.575 to 0.630 (quarterly) and from 0.633 to 0.688 (annual); the quarterly time-dummy model rises from about 0.66 to 0.718.
- Storage matters: its standardized coefficient in the annual Basic Hedonic model rises from 0.04 (2020) to about 0.17–0.18 (2023–2025), roughly a 22% higher price per doubling of storage. Part of the iOS and RAM premia in the thesis specification was storage.
- The processor dummies are small and not significant, and turn slightly negative in 2024–2025. Processor tier is largely absorbed by RAM and iOS, so the ordinal-encoding issue in the thesis had little effect.
- Indices move little because product features do not change over a product's life. Quality adjustment only affects the entry/exit extrapolations; for products priced in both periods, the price-change models' mean prediction equals the mean actual change by construction.

## 🔬 Methodology Details

### Data Processing

1. **Feature Preprocessing**:
   - Extract numeric values from text fields (RAM, weight, camera specs, etc.)
   - Handle missing values with reasonable defaults
   - Encode categorical variables: operating system as an iOS dummy, processor level as one-hot dummies (Entry Level baseline)
   - Parse storage capacity from the model name and take log2

2. **Price Transformation**:
   - All models use **log prices**: $\ln(P)$
   - This allows for percentage-based interpretation
   - Makes price changes additive: $\ln(P_{t+1}) - \ln(P_t) = \ln(P_{t+1}/P_t)$

3. **Product Lifecycle**:
   - Entry quarter/year: First period with actual price
   - Exit quarter/year: Last period with actual price
   - Prediction range: One period before entry to one period after exit (up to 2025 Q2 / 2025)

### Regression Methods

#### Lasso Regression (L1 Regularization)

- **Purpose**: Automatic feature selection and regularization
- **Method**: LassoCV with cross-validation to select optimal alpha
- **Advantages**:
  - Handles multicollinearity
  - Performs automatic feature selection
  - Prevents overfitting
- **Parameters**:
  - `random_state=42`: Ensures reproducibility
  - `max_iter=2000`: Maximum iterations
  - `cv=min(5, n_samples//2)`: Cross-validation folds

#### OLS (Ordinary Least Squares)

- **Purpose**: Used in the Time Dummy Model and the OLS Delta Model
- **Method**: Standard OLS regression
- **Advantages**:
  - No regularization needed (pooled data provides sufficient observations)
  - Direct interpretation of coefficients
  - Standard statistical inference

### Statistical Inference

For Basic Hedonic models, bootstrap methods are used to calculate:
- **Coefficients**: Mean coefficients from bootstrap samples
- **Confidence Intervals**: 2.5th and 97.5th percentiles (95% CI)
- **P-values**: Proportion of bootstrap samples with non-zero coefficients
- **Standard Errors**: Standard deviation of bootstrap coefficients

**Post-Selection Inference**: After Lasso selects features, OLS is refit on selected features for more reliable statistical inference.

### Out-of-Fold (OOF) Predictions

The Lasso Delta models also run a nested cross-validation (outer K-fold, inner `LassoCV`) to produce out-of-fold predictions:
- Purpose: in-sample predictions can mechanically match the mean of actual price changes, so OOF predictions give a cleaner check of fit
- Output: `R2_OOF`, `Alpha_OOF_Mean`, and the OOF mean (`Jevons_Predicted`) in the `Model_Summary_Delta` sheet
- Note: the hedonic index (`Comparison` sheet) and the reported `R2_Score` use the model fit on the full training sample, not the OOF predictions

## 📚 Key Concepts

### Jevons Index

The **Jevons Index** (geometric mean index) measures average price change across products:

$$I_{t,t-1}^{Jevons} = \exp\left(\frac{1}{N} \sum_i (\ln P_{i,t} - \ln P_{i,t-1})\right)$$

- **Traditional Jevons**: Uses actual prices (no quality adjustment)
- **Hedonic Jevons**: Uses predicted prices from hedonic regression (quality-adjusted)

### Hedonic Regression

**Hedonic regression** controls for product characteristics to isolate pure price changes:

- **Purpose**: Separate price changes into:
  1. Quality changes (due to changing product characteristics)
  2. Pure price changes (holding quality constant)

- **Method**: Regress prices on product features, then predict prices for all products to calculate quality-adjusted indices

### Quality Adjustment Effect

The difference between Traditional and Hedonic Jevons indices reflects the **quality adjustment effect**:

$$\text{Quality Adjustment} = I_{Traditional} - I_{Hedonic}$$

- Positive difference: Quality improvements are reducing measured price decline
- Negative difference: Quality deterioration is increasing measured price decline

## 🛠️ Technical Implementation

### Core Libraries

- **pandas**: Data manipulation and Excel I/O
- **numpy**: Numerical computations
- **scikit-learn**: Lasso regression, cross-validation, preprocessing
- **statsmodels**: OLS regression and statistical inference
- **matplotlib**: Visualization and PDF generation
- **scipy**: Statistical functions

### Code Architecture

1. **Feature Preprocessing Module** (`preprocess_features()`):
   - Standardized feature extraction across all models
   - Handles missing values and data cleaning

2. **Model Training**:
   - Each model type has its own training function
   - Consistent interface for prediction

3. **Index Calculation**:
   - Standardized Jevons index calculation
   - Handles missing values appropriately

4. **Output Generation**:
   - Excel files for detailed results
   - PDF reports for regression statistics (Basic Hedonic models)
   - Master PDF report for all models (from `run_all_models_and_generate_report.py`)

## 📝 Notes and Considerations

### Model Selection Guidelines

1. **Baseline Comparison**:
   - Use **Traditional Jevons Index** as the unadjusted baseline

2. **Standard Hedonic Analysis**:
   - **Basic Hedonic**: Standard approach, independent period models
   - **Time Dummy**: More efficient, shared parameters across adjacent periods

3. **Time Series Dependencies**:
   - **Basic + Error**: Captures time dependencies through error features
   - **Delta + Error**: Combines change modeling with time dependencies

4. **Most Accurate Quality Adjustment**:
   - **Delta Model**: Direct modeling of changes, avoids error accumulation
   - **Delta + Error**: Adds time dependency to Delta approach

### Limitations and Considerations

1. **Feature Selection**: Only 11 features are used; additional features (e.g., brand effects beyond iOS, release date, etc.) could improve models

2. **Missing Data**: Default values are used for missing features, which may introduce bias

3. **Price Data**: Limited to products with available price data; selection bias may exist

4. **Time Period**: Analysis starts from 2020 Q1 for most models (earlier periods have limited data)

5. **Model Assumptions**: 
   - Linear relationships (log-linear for prices)
   - Stable feature effects over time (may not hold for rapidly changing technology)

## 🤝 Contributing

This project is part of an Economics Honors Thesis research, focusing on price index analysis methods for electronic product markets.

For the full methodology and interpretation, see the final thesis in `paper/`. `RUN_ALL_MODELS_README.md` documents the master script. `Old Stuff/` holds early exploratory code and data that is no longer used.

## 📄 Citation

If using methods or results from this project, please cite:

```
Zhu, Dejia (Edgar). 2026. "Measuring Smartphone Price Decline: How Modeling
and Index Construction Shape Inflation Estimates." Economics Honors Thesis.
```

## 📄 License

This project is for academic research purposes only.

---

**Last Updated**: December 2026

**Project Status**: Completed (thesis submitted April 2026)

**Author**: Dejia (Edgar) Zhu
