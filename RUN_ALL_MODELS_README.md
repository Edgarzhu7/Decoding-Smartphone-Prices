# Run All Models and Generate Report

## Overview

`run_all_models_and_generate_report.py` runs all 16 model scripts: 7 model types at 2 frequencies (quarterly and annual). The Basic Hedonic model uses two scripts per frequency. The script then reads the results from the Excel outputs and writes a summary PDF.

## Usage

```bash
cd "/Users/dejiazhu/Desktop/ECON 495"
source env/bin/activate
python run_all_models_and_generate_report.py
```

Each model script runs from its own folder (`quarter/` or `annual/`) and reads `../Dataset.xlsx`.

### What It Does

1. **Runs all 16 scripts**: 8 quarterly and 8 annual.
2. **Extracts results** from the Excel output files: the cumulative (chained) Jevons log index and R² for each model.
3. **Generates a PDF report** named `Model_Results_Summary_YYYYMMDD_HHMMSS.pdf` in the project root.

## Scripts Run

The same set of 8 scripts runs for each frequency. Quarterly scripts are in `quarter/`; annual scripts are in `annual/` and carry the `_annual` suffix.

| # | Model type (name in report) | Quarterly script | Output file used by the report |
|---|-----------------------------|------------------|--------------------------------|
| 1 | Traditional Jevons | `quarterly_jevons_index_calculator.py` | `Quarterly_Jevons_Index_Results.xlsx` |
| 2 | Basic Lasso Hedonic (all products × all periods; not used in the report tables) | `lasso_price_prediction.py` | `Lasso_Price_Predictions.xlsx`, `Lasso_Regression_Summary.pdf` |
| 3 | Levels Hedonic (Basic Hedonic, lifecycle version) | `predicted_jevons_index_calculator.py` | `Predicted_Quarterly_Jevons_Index_Results.xlsx` |
| 4 | Levels Hedonic with Lagged Errors | `predicted_jevons_index_with_error.py` | `Predicted_Jevons_Index_With_Error_Results.xlsx` |
| 5 | Price-Change Hedonic (Lasso Delta) | `lasso_delta_price_change.py` | `Lasso_Delta_Models1.xlsx` |
| 6 | Price-Change Hedonic with Lagged Errors | `lasso_delta_price_change_with_error.py` | `Lasso_Delta_Models_With_Error.xlsx` |
| 7 | Price-Change Hedonic with OLS | `ols_delta_price_change.py` | `OLS_Delta_Models.xlsx` |
| 8 | Levels Hedonic with Time-Dummy Variables (OLS) | `lasso_time_dummy_model.py` | `Lasso_Time_Dummy_Models.xlsx` |

Annual output files:
- `Annual_Jevons_Index_Results.xlsx`
- `Lasso_Price_Predictions_Annual.xlsx` and `Lasso_Regression_Summary_Annual.pdf`
- `Predicted_Annual_Jevons_Index_Results.xlsx`
- `Predicted_Annual_Jevons_Index_With_Error_Results.xlsx`
- `Lasso_Delta_Models_Annual.xlsx`
- `Lasso_Delta_Models_Annual_With_Error.xlsx`
- `OLS_Delta_Models_Annual.xlsx`
- `Lasso_Time_Dummy_Models_Annual.xlsx`

The time-dummy script is named `lasso_time_dummy_model`, but it estimates OLS, not Lasso.

## Output

### Console Output
- Progress for each script
- Success or failure status, with the error message if a script fails
- Execution summary

### PDF Report
The PDF contains:
- **Title page**
- **Quarterly summary table** (2020 Q1 to 2025 Q2) and **annual summary table** (2020 to 2025). Each table has one row per model with three values:
  - the final chained Jevons log index (sum of the adjacent-period mean log price changes)
  - cumulative deflation = 100 × (exp(log index) − 1)
  - R² (price-change)
- **Bar charts** comparing traditional and hedonic cumulative indices
- **Model descriptions**

How R² (price-change) is defined:
- **Price-change models**: the in-sample R² of the delta regression (`R2_Score` in `Model_Summary_Delta`).
- **Levels models**: the R² from regressing actual log price changes on predicted log price changes (sheet `Price_Change_R2`).
- **Time-dummy model**: the partial R² of the time dummy in the pooled levels regression. The model's predicted price change is the same for every product, so a price-change R² would be near zero by construction.

The traditional index in the report starts at 2020 Q1 / 2020, matching the hedonic models. The traditional Excel output itself starts at 2018 Q4.

### Excel Files
Each model's detailed output stays in its own folder:
- `quarter/*.xlsx`
- `annual/*.xlsx`

The quarterly and annual inflation-rate and chained-index figures in the thesis are not produced by this script. They are stored in `paper/`.

## Requirements

- Python 3 with the packages in `requirement.txt`: pandas, numpy, scikit-learn, statsmodels, matplotlib, scipy, plus openpyxl for Excel I/O
- `Dataset.xlsx` in the project root

## Notes

- Each script has a 10-minute timeout.
- The script keeps going if a script fails. Failed scripts are listed in the execution summary.
- The PDF includes only results whose Excel files can be read. If a script fails, the report falls back to that model's existing Excel file from an earlier run, if there is one.
- The Lasso scripts run bootstrap confidence intervals (500–1000 resamples per period), so a full run takes several minutes.

## Example Output

```
============================================================
Running All Models and Generating Comprehensive Report
============================================================
Start time: 2026-03-23 18:05:12

============================================================
Running: Quarterly Traditional Jevons Index
============================================================
✓ Successfully completed: Quarterly Traditional Jevons Index

...

============================================================
Extracting Results...
============================================================

============================================================
Generating PDF Report...
============================================================

✓ PDF report generated: Model_Results_Summary_20260323_181004.pdf

============================================================
Execution Summary
============================================================
Models run: 16/16
PDF report: Model_Results_Summary_20260323_181004.pdf
End time: 2026-03-23 18:10:04
```

## Troubleshooting

### Scripts Fail to Run
- Check that the virtual environment is active and the required packages are installed.
- Check that `Dataset.xlsx` exists in the project root.
- Run the failing script directly from its folder (for example `cd quarter && python lasso_delta_price_change.py`) to see the full error.

### PDF Generation Fails
- Check that matplotlib is installed.
- Check that the Excel output files exist.
- Check write permissions in the project directory.

### Missing Results in the PDF
- A script may have failed; check the execution summary.
- The Excel file may lack the expected sheet (for example `Comparison`, `Jevons_Indices`, `Model_Summary`, or `Price_Change_R2`). The extraction code in `extract_cumulative_results()` would then need updating.
