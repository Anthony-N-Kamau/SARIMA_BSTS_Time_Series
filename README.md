# Forecasting Supermarket Sales: SARIMA vs BSTS

A beginner-friendly project that predicts daily sales for one supermarket store using two methods, then compares them.

- **SARIMA**: a classic statistical model that learns from past sales and past mistakes.
- **BSTS (Bayesian Structural Time Series)**: a model that splits sales into simple building blocks (a moving "base level" plus a weekly pattern) and gives a range of possible futures.

**Question:** Which model predicts daily sales better, and which gives more useful "plausible range" estimates?

**Short answer:** BSTS had smaller prediction errors, but its ranges were more than 4 times wider than SARIMA's. Neither model wins on everything.

![SARIMA vs BSTS forecasts compared with actual sales](results/18-SARIMA_vs_BSTS_comparisson.png)
*Actual sales (black) with both forecasts over the test period. Both follow the weekly shape, and BSTS stays closer to the actual line.*

---

## 1. Key Ideas in Plain Language

| Term | Simple meaning |
|---|---|
| **Time series** | Numbers recorded in time order (here, sales per day). |
| **Trend** | Slow rise or fall over a long time. |
| **Seasonality** | A pattern that repeats (here, every 7 days). |
| **Stationary** | A series whose average and spread stay roughly the same over time. Many models work best on these. |
| **Differencing** | Replacing each value with "today minus yesterday" to remove the trend. |
| **Autocorrelation** | Today's value being related to earlier values. |
| **Train / Validation / Test** | Train = the model learns. Validation = we compare options. Test = the final exam on data the model never saw. |
| **MAE** | Average size of the error, in units sold. Lower is better. |
| **RMSE** | Like MAE, but punishes big mistakes more. Lower is better. |
| **sMAPE** | Error as a percentage. Lower is better. |
| **Prediction interval** | A range where we expect the real value to fall. A "95% interval" should catch about 95 of 100 real values. |
| **Coverage** | How often real values actually landed inside the interval. |

---

## 2. The Data

- **Source:** Kaggle *Store Item Demand Forecasting Challenge* (`train.csv`), 913,000 rows, 10 stores, 50 items, 2013 to 2017.
- **What we use:** Store 1 only. Sales of all 50 items are added up per day, giving **1,826 daily values** with no missing dates.
- **Why add items together?** One clear series is easier to model. The downside is that we cannot see individual products.

---

## 3. Walk-Through of the Notebook, Cell by Cell

### Part A: Setup and loading data

| Cell | What it does | Why | What the result tells us |
|---|---|---|---|
| Load libraries | Imports pandas, numpy, matplotlib, seaborn and sets plot style and a random seed (42). | Tools needed for the whole notebook. The seed makes results repeatable. | Nothing to interpret. |
| Statistical tools | Imports tests and plots from `statsmodels`. | Needed later for stationarity tests and ACF/PACF plots. | Nothing to interpret. |
| Load the dataset | Reads `data/train.csv`. | Gets the data into Python. | Nothing to interpret. |
| Inspect the dataset | Shows number of rows and columns, first and last rows, data types, missing values, summary stats. | A first health check before any analysis. | 4 columns (`date`, `store`, `item`, `sales`), no missing values. |

### Part B: Cleaning and exploring (EDA)

| Cell | What it does | Why | What the result tells us |
|---|---|---|---|
| Data preparation | Converts `date` to a real date type and sorts by date. | Time series must be in correct order. | Data runs from 1 Jan 2013 to 31 Dec 2017. |
| Missing values and duplicates | Counts missing values, duplicate rows, negative and zero sales. | Bad data gives bad forecasts. | Nothing missing, no duplicates, no negatives, only 1 zero. The data is clean. |
| Sales distribution | Histogram of sales per item per day. | Shows what typical values look like. | Average is about 52 units per item per day. Most values are moderate, with a few high ones. |
| Single store and daily total | Keeps Store 1 and sums all 50 items per date. | Creates the one series we will forecast. | 1,826 days. |
| Missing dates check | Compares our dates with a full daily calendar. | Gaps would break many models. | 0 missing dates. |
| Daily sales plot | Line chart of daily sales. | Look at the data before modelling. | Clear up-and-down weekly waves and a slow upward drift. |
| Rolling averages | Plots 7, 30 and 90-day averages. | Smooths the noise to reveal the trend. | The longer averages rise over the years, so there is an upward trend. |
| Weekly pattern | Average sales per weekday. | Checks for a repeating weekly pattern. | Monday is lowest (about 1,874) and Sunday is highest (about 2,813), roughly 50% higher. **Strong weekly seasonality**, so we use a 7-day period. |
| Monthly pattern | Average sales per month. | Checks for longer seasonal patterns. | January is lowest (about 1,609) and July is highest (about 3,033). There is a yearly pattern too, but our models only model the weekly one. |
| Annual totals | Total sales per year. | Checks long-term growth. | Sales grew every year, about 35% from 2013 to 2017. |
| EDA summary | One table of key numbers. | Quick reference. | Average 2,363 units per day, range 1,012 to 4,199. |

**Key plots from this part**

![Daily sales with 7, 30 and 90-day rolling averages](results/03-Daily_sales_and_rolling_averages.png)
*The longer the average, the smoother the line. The 90-day line climbs over the years, which shows the upward trend.*

![Average sales by day of the week](results/04-Weekly_seasonality.png)
*Sunday sales are about 50% higher than Monday, so both models use a 7-day cycle.*

### Part C: Is the series stationary?

| Cell | What it does | Why | What the result tells us |
|---|---|---|---|
| Modelling series | Saves the daily sales as `ts` with daily frequency. | The clean input for all models. | 1,826 values, no gaps. |
| Rolling mean and std | Plots 30-day average and spread. | If these drift, the series is not stationary. | The average drifts upward, a hint of non-stationarity. |
| ADF test | Tests the idea "the series is **not** stationary". | A formal check. | p = 0.036 (below 0.05), so it leans towards stationary. |
| KPSS test | Tests the opposite idea: "the series **is** stationary". | A second opinion, because the two tests ask opposite questions. | p = 0.01 (very small), so it says not stationary. |
| **Reading ADF + KPSS together** | | | They disagree. So we cannot call the original series stationary. We play safe and difference it. |
| First differencing | Replaces each day with "today minus yesterday" and plots it. | Removes the upward trend. | The differenced series wobbles around a steady level. |
| Tests after differencing | Repeats ADF and KPSS. | Confirms differencing worked. | ADF p is about 0 and KPSS p = 0.10. Both now agree: **stationary**. So we use `d = 1` in SARIMA. |
| Seasonal decomposition | Splits the series into trend, 7-day seasonal part and leftovers. | Shows each piece separately. | Confirms a trend and a clear weekly cycle. |
| ACF plot | Shows how strongly each day links to earlier days. | Helps pick model settings. | Spikes every 7 days show weekly dependence. |
| PACF plot | Like ACF but removes indirect links. | Helps pick AR settings. | Also shows short-lag and weekly links. |
| Ljung-Box test | Tests whether the differenced series still has patterns. | If it does, models still have something to learn. | p is about 0 at lags 7, 14, 21, 28, so there is plenty of structure left to model. |

### Part D: SARIMA

**How to read the name:** `SARIMA(p,d,q)(P,D,Q)7`

- `p`: how many past days are used. `d`: how many times we difference. `q`: how many past errors are used.
- `P, D, Q`: the same ideas for the weekly pattern. `7`: the pattern repeats every 7 days.

![Chronological split into training, validation and test sets](results/12-SARIMA_data_split.png)
*The data is split in time order: train on the past, tune on the middle, test on the final 183 days.*

| Cell | What it does | Why | What the result tells us |
|---|---|---|---|
| Imports | Loads `SARIMAX`, error metrics, `product`. | Tools for SARIMA. | Nothing to interpret. |
| Train / validation / test split | 80% / 10% / 10% in time order. Train: 1,460 days (to 30 Dec 2016). Validation: 183 days (to 1 Jul 2017). Test: 183 days (2 Jul to 31 Dec 2017). | Forecasting must train on the past and test on the future. A random split would leak future information. | Both models use the **same** test days, so the comparison is fair. |
| Candidate settings | Tries every mix of p, q, P, Q in {0, 1}, with d = 1, D = 0, m = 7. | We do not know the best settings in advance. | 16 candidate models. |
| Fit all 16 | Fits each on training data and records AIC, BIC, log-likelihood, convergence. | AIC scores fit versus complexity (lower is better). | All 16 converged. Best AIC: (1,1,1)(1,0,1)7 at 17,302. |
| Validation check | Takes the 5 best-AIC models and forecasts the validation period. | AIC measures fit to old data. We care about forecasting new data. | The best-AIC model forecast badly (RMSE 1,761). A model with a worse AIC did far better (RMSE 651). **A good fit to the past does not guarantee good forecasts.** |
| Selected model | Picks the lowest validation RMSE. | A fair, forecast-based choice. | **SARIMA(1,1,1)(1,0,0)7**, validation MAE 504.9, RMSE 651.5. |
| Refit | Refits it on train + validation (1,643 days). | More data gives a better model before the final test. | Estimates: AR 0.68, MA -0.99, seasonal AR 0.95. The seasonal value near 1 means last week's pattern strongly carries forward. |
| Test forecast | Forecasts the 183 test days with 95% intervals. | The final exam. | Forecast and range for every test day. |
| Plot | Actual vs forecast with shaded range. | Visual check. | Forecast follows the weekly shape. |
| Accuracy metrics | MAE, RMSE, sMAPE on the test set. | Measure error. | **MAE 679, RMSE 812, sMAPE 23.3%.** That is about 679 units off per day, roughly 29% of the average day. |
| Interval coverage | Counts real values inside the 95% range and averages the width. | Checks if the range is trustworthy and useful. | **Coverage 99.45%, average width 2,406.** Above 95%, so a bit cautious, but reasonably tight. |
| Residual plots | Plots the leftover errors, their histogram and ACF. | Good models leave random-looking errors. | Errors are not perfectly random. |
| Ljung-Box on residuals | Tests for leftover patterns in errors. | Checks if anything was missed. | p is about 0 at all lags, so **some pattern is still unexplained.** The model is useful but could be improved. |

![SARIMA actual vs forecast sales](results/13-SARIMA_actual_vs_forecasted_sales.png)
*The red line follows the weekly shape, and the shaded 95% range is fairly narrow.*

### Part E: BSTS

**Idea:** sales on a day = *base level* (which drifts slowly) + *weekly pattern* + *random noise*. Instead of one answer, we get thousands of possible futures.

| Cell | What it does | Why | What the result tells us |
|---|---|---|---|
| Imports | Loads PyMC (Bayesian modelling), ArviZ (summaries), SciPy. | Tools for BSTS. | Nothing to interpret. |
| Standardise | Rescales sales to average 0 and spread 1 using **training data only**. | Helps the model fit more easily. Using only training numbers avoids peeking at the future. | Train mean 2,288.85 and std 556.54. |
| Weekly features | Creates `sin_1, cos_1, sin_2, cos_2` waves with a 7-day cycle. | A smooth way to describe a weekly pattern with 4 numbers. | 4 features. |
| Build the model | Defines three parts: a drifting **level**, **weekly coefficients** (`beta`), and **noise**. | This is the BSTS structure. | Ready to fit. |
| Fit with ADVI | Estimates the model quickly (10,000 steps, 1,000 samples). | Full MCMC is slow. ADVI is a faster approximation. | Done. ADVI is less exact than MCMC. |
| Posterior summary | Shows the learned values with uncertainty ranges. | Shows what the model learned. | `sigma_level` 0.50 (the level moves noticeably), `sigma_obs` 0.82 (day-to-day noise). Two of the four weekly coefficients are clearly non-zero (`beta[1]`, `beta[2]`). **Warning:** R-hat is `NaN` because there is only one chain, so these numbers do not prove the fit is reliable. |
| Fitted components | Plots fitted line, level, and weekly pattern. | Shows how the model "sees" the data. | The level follows the trend and the weekly wave repeats. |
| Forecast function | Builds many future paths: drift the level forward, add the weekly pattern, add noise, then take the average and a 95% range. | Gives forecasts and ranges. | Because the level keeps drifting, uncertainty **grows** the further ahead we look. |
| Validation | Forecasts the validation period. | Checks the model before the final test. | MAE 559, RMSE 670, slightly worse than SARIMA's 651. |
| Refit | Refits on train + validation. | Same fairness step as SARIMA. | Done. |
| Test forecast | Forecasts the same 183 test days. | The final exam. | Forecast and range for every test day. |
| Plot | Actual vs forecast with shaded range. | Visual check. | The forecast tracks sales well and the shaded band is very wide. |
| Accuracy metrics | MAE, RMSE, sMAPE. | Same metrics as SARIMA. | **MAE 425, RMSE 513, sMAPE 15.7%.** About 18% of the average day. |
| Interval coverage | Same coverage and width check. | Same fairness. | **Coverage 100%, average width 10,487.** The range is wider than four times an average day's sales, so it is too wide to be practical. |

![BSTS fitted components: observed vs fitted, level and weekly pattern](results/16-BSTS_fitted_components.png)
*The top panel shows the fit. The middle panel is the slowly drifting level and the bottom panel is the repeating weekly pattern. Added together, they make the forecast.*

![BSTS actual vs forecast sales](results/17-BSTS_actual_vs_forecast_sales.png)
*The forecast tracks sales well, but the shaded 95% range is extremely wide. Compare it with the SARIMA plot above.*

### Part F: Final comparison

| Cell | What it does | Why | What the result tells us |
|---|---|---|---|
| Comparison table | Puts both models' scores side by side and picks the lowest RMSE. | One clear view. | BSTS wins on RMSE. |
| Comparison plot | Plots actual sales with both forecasts. | Visual comparison. | Both follow the weekly shape, and BSTS sits closer to the actual line. |

---

## 4. Final Results (Test Period: 2 Jul to 31 Dec 2017)

| Metric | SARIMA | BSTS | Better |
|---|---|---|---|
| MAE | 679.27 | **425.49** | BSTS (37% lower) |
| RMSE | 812.19 | **513.46** | BSTS (37% lower) |
| sMAPE | 23.30% | **15.74%** | BSTS (32% lower) |
| 95% interval coverage | 99.45% | 100.00% | Both above 95% |
| Average interval width | **2,406** | 10,487 | SARIMA (about 4.4x narrower) |

---

## 5. SARIMA vs BSTS

| | SARIMA | BSTS |
|---|---|---|
| **How it works** | Uses past values and past errors, with a 7-day seasonal part. | Level + weekly pattern + noise. |
| **Estimation** | Maximum likelihood (one best answer). | Variational Bayes / ADVI (a spread of answers). |
| **Output** | A forecast and an interval. | Thousands of simulated futures. |
| **Easy to explain?** | Settings are technical. | Parts are easier to picture. |
| **Point accuracy (test)** | Weaker. | **Stronger.** |
| **Interval usefulness** | **Tighter and more usable.** | Very wide. |
| **Main weakness** | Leftover patterns in the errors. | Approximate fitting (no R-hat) and huge intervals. |
| **Speed and setup** | Fast and simple. | Slower and more complex. |

**Pick BSTS** if you mainly want the most accurate single forecast per day. **Pick SARIMA** if you need a believable "best case to worst case" range, such as planning safety stock.

**Be careful:** on the validation period SARIMA was slightly better (651 vs 670). BSTS only pulled ahead on the test period. With a single test window, we cannot be sure BSTS would win every time.

---

## 6. Limitations and Next Steps

- **One store, all items added together.** Results may differ for other stores or single products.
- **Sales are not the same as demand.** If an item sold out, sales understate demand.
- **No extras.** No prices, promotions, holidays, or weather.
- **Only weekly seasonality is modelled.** The data also shows a yearly pattern.
- **Small search.** Only 16 SARIMA settings and one BSTS design were tried.
- **BSTS uses a Gaussian (bell-curve) noise**, which can predict negative sales.
- **One test window.** Repeating the test over several time periods (rolling backtests) would be more reliable.

**Ideas to improve:** rolling backtests, a yearly seasonal term, holidays and promotions, a tighter BSTS interval (try different priors or MCMC), and more benchmarks (seasonal-naive, ETS).

---

## 7. How to Run

```bash
git clone <your-repository-url>
cd Forecasting_Project
conda create -n retail-forecasting python=3.11
conda activate retail-forecasting
pip install pandas numpy matplotlib seaborn statsmodels scikit-learn pymc arviz scipy jupyter
```

1. Download `train.csv` from the [Kaggle competition page](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data) and place it in `data/train.csv`.
2. Run `jupyter notebook`, open `notebooks/SARIMA_BSTS.ipynb`, and run the cells in order.

```text
Forecasting_Project/
├── data/train.csv
├── notebooks/SARIMA_BSTS.ipynb
├── results/            (plots used in this README)
└── README.md
```

---

## Author

**Anthony Ndekere**, Applied Data Science | Time-Series Forecasting | Bayesian Modelling

- GitHub: [Anthony-N-Kamau](https://github.com/Anthony-N-Kamau)
- LinkedIn: [Anthony Kamau](https://www.linkedin.com/in/anthonykamau/)

Dataset: Kaggle *Store Item Demand Forecasting Challenge*.
