# Retail Demand Forecasting: SARIMA vs Bayesian Structural Time Series (BSTS)

## 1. Project Overview

Retail demand forecasting is an important part of supermarket
operations. Supermarkets need to anticipate how much customers are
likely to buy so that replenishment, inventory, staffing, and other
operational decisions can be planned more effectively. Forecasts that
are consistently too low may contribute to insufficient stock, while
forecasts that are too high may contribute to excess inventory and
waste.

This project applies and compares two time-series forecasting methods:

-   **SARIMA (Seasonal Autoregressive Integrated Moving Average)** --- a
    classical statistical model that represents temporal dependence
    through autoregressive, differencing, moving-average, and seasonal
    terms.
-   **BSTS (Bayesian Structural Time Series)** --- a Bayesian approach
    that represents a time series through interpretable components. The
    implementation in this project contains a stochastic local level, a
    weekly seasonal component, and observation noise.

The models are applied to historical daily sales from the Kaggle *Store
Item Demand Forecasting Challenge*. Sales for all 50 items in Store 1
are aggregated into one daily store-level series. Both models use the
same chronological training, validation, and test periods.

The main research question is:

> **How effectively do SARIMA and BSTS forecast daily supermarket sales,
> and how do their point-forecast accuracy and prediction uncertainty
> compare?**

### Main finding

On the held-out test period, BSTS produced lower point-forecast errors
than SARIMA:

-   BSTS RMSE: **513.46**
-   SARIMA RMSE: **812.19**
-   BSTS RMSE was approximately **36.8% lower** than SARIMA's.

However, BSTS's average 95% prediction-interval width was **10,487.30**,
compared with **2,406.23** for SARIMA. BSTS therefore achieved 100%
empirical test coverage with much wider intervals. This is an important
trade-off: better point forecasts do not automatically mean more useful
uncertainty estimates. BSTS specification used a stochastic local-level component. Over your 183-day forecasting horizon, uncertainty in that component accumulated, contributing to the wide intervals

The findings and their limitations are discussed in detail below.

------------------------------------------------------------------------

## 2. Understanding the Forecasting Models

### 2.1 SARIMA

SARIMA stands for **Seasonal Autoregressive Integrated Moving Average**.
It extends ARIMA by explicitly modelling repeating seasonal patterns.

A SARIMA model is written as:

\[ SARIMA(p,d,q)(P,D,Q)\_m \]

  -----------------------------------------------------------------------
  Parameter                           Meaning
  ----------------------------------- -----------------------------------
  `p`                                 Non-seasonal autoregressive order:
                                      dependence on previous observations

  `d`                                 Number of non-seasonal differences

  `q`                                 Non-seasonal moving-average order:
                                      dependence on previous forecast
                                      errors

  `P`                                 Seasonal autoregressive order

  `D`                                 Seasonal differencing order

  `Q`                                 Seasonal moving-average order

  `m`                                 Seasonal period; `7` represents
                                      weekly seasonality in daily data
  -----------------------------------------------------------------------

In practical terms, SARIMA uses historical observations, differenced
values, and past forecast errors to estimate future values. Seasonal
terms allow the model to represent patterns that repeat at a specified
interval.

In this project, SARIMA is implemented using `SARIMAX` from
`statsmodels`, without external regressors. Sixteen candidate
configurations are evaluated. AIC is used to screen candidate models,
while validation RMSE is used to select the final specification.

**Why SARIMA?**

-   It is an established statistical forecasting method.
-   Its parameters have a recognisable time-series interpretation.
-   It provides point forecasts and model-based prediction intervals.
-   It offers a useful benchmark for evaluating a Bayesian structural
    approach.

### 2.2 Bayesian Structural Time Series (BSTS)

**Bayesian Structural Time Series** models a time series as a
combination of underlying components. Depending on the specification,
these may include a changing level, trend, seasonality, regression
effects, and observation noise.

The BSTS model in this project contains three components:

1.  **Stochastic local level:** the underlying level evolves over time
    as a Gaussian random walk.
2.  **Weekly seasonality:** two Fourier harmonics are used to represent
    a repeating seven-day pattern through sine and cosine features.
3.  **Observation noise:** a Gaussian likelihood represents variation
    around the expected value formed by the local level and seasonal
    component.

The model is estimated in PyMC using **Automatic Differentiation
Variational Inference (ADVI)**. ADVI approximates the posterior
distribution by optimising a variational objective. It is
computationally different from conventional Markov chain Monte Carlo
(MCMC) sampling.

The future forecasts are generated by drawing from the approximate
posterior and simulating future local-level changes and observation
noise.

**Why BSTS?**

-   It represents the time series through explicit components.
-   It provides a probabilistic framework for parameter and predictive
    uncertainty.
-   It allows the underlying level to evolve over time.
-   It can help explain how the estimated level and seasonal
    contribution combine.

**Specification qualification:** This implementation is a local-level
model, not a full local-linear-trend model. It has no separate
stochastic slope. Its weekly seasonal component is represented by fixed
Fourier regressors with Bayesian coefficients; it is not a stochastic
seasonal state.

### 2.3 Conceptual comparison

  -----------------------------------------------------------------------
  Aspect                  SARIMA                  BSTS implementation
  ----------------------- ----------------------- -----------------------
  Modelling approach      ARIMA dynamics with     Structural components
                          seasonal terms          

  Underlying level        Represented through     Explicit stochastic
                          ARIMA dynamics          local level

  Weekly seasonality      Seasonal ARIMA terms    Two Fourier harmonics

  Estimation              Maximum likelihood      Variational Bayesian
                                                  inference (ADVI)

  Forecast uncertainty    Model-based prediction  Posterior predictive
                          intervals               distribution

  Main diagnostic concern Residual dependence and Approximation quality,
                          model specification     prior sensitivity, and
                                                  predictive behaviour
  -----------------------------------------------------------------------

Neither approach is inherently superior. Performance depends on the
data, model specification, forecast horizon, and evaluation criteria.

------------------------------------------------------------------------

## 3. Dataset

The project uses the **Store Item Demand Forecasting Challenge**
dataset.

-   **Source:** [Kaggle -- Store Item Demand Forecasting
    Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data)
-   **File:** `train.csv`
-   **Original observation period:** 1 January 2013 to 31 December 2017
-   **Original number of rows:** 913,000
-   **Stores:** 10
-   **Items:** 50
-   **Frequency:** Daily

The original dataset contains four columns:

  Column    Description
  --------- -------------------------------
  `date`    Date of the sales observation
  `store`   Store identifier
  `item`    Item identifier
  `sales`   Number of units sold

### 3.1 Data quality findings

The initial inspection produced the following results:

  ------------------------------------------------------------------------
  Check                                       Result Interpretation
  --------------------- ---------------------------- ---------------------
  Missing values                                   0 No missing values in
                                                     the original columns

  Duplicate                                        0 No duplicate
  store-item-date                                    observations at the
  records                                            expected key level

  Negative sales                                   0 No negative sales
  observations                                       values

  Zero-sales                                       1 One zero-sales
  observations                                       observation in the
                                                     original dataset
  ------------------------------------------------------------------------

Across all store-item observations, the mean sales value was **52.25
units**, the median was **47 units**, and the standard deviation was
**28.80 units**. The observed minimum was 0 and the maximum was 231.

### 3.2 Store-level aggregation

The analysis selects **Store 1** and sums the sales of its 50 items for
each date. This creates a single daily store-level series.

The resulting series contains:

-   **1,826 daily observations**
-   Start date: **1 January 2013**
-   End date: **31 December 2017**
-   Missing dates: **0**
-   Average daily sales: **2,363.42 units**
-   Median daily sales: **2,339.50 units**
-   Standard deviation: **583.18 units**
-   Minimum daily sales: **1,012 units**
-   Maximum daily sales: **4,199 units**
-   Total sales over the period: **4,315,603 units**

The series has a complete daily date range, so no missing dates needed
to be imputed after aggregation.

**Why aggregate the items?** The objective is to examine store-level
demand rather than forecast each individual product. Aggregation
produces a single forecasting target and makes the project manageable.
It also means that product-specific behaviour is not visible in the
model results.

------------------------------------------------------------------------

## 4. Exploratory Data Analysis: Results and Interpretation

### 4.1 Weekly sales pattern

Average daily sales by day of the week were:

  Day           Average sales (units)
  ----------- -----------------------
  Monday                     1,873.58
  Tuesday                    2,178.00
  Wednesday                  2,191.93
  Thursday                   2,336.56
  Friday                     2,492.07
  Saturday                   2,656.45
  Sunday                     2,813.47

Sales rise through the week, with the lowest average on Monday and the
highest on Sunday. Sunday average sales are approximately 50.2% higher
than Monday average sales.

This is evidence of a pronounced within-week pattern in the aggregated
series. It supports investigating a weekly seasonal period of seven days
in the forecasting models. The pattern is descriptive and does not, by
itself, explain why sales differ by day.

### 4.2 Monthly sales pattern

Average daily sales by month were:

  Month         Average sales (units)
  ----------- -----------------------
  January                    1,608.72
  February                   1,776.55
  March                      2,136.86
  April                      2,495.12
  May                        2,675.18
  June                       2,845.94
  July                       3,032.90
  August                     2,673.95
  September                  2,494.23
  October                    2,318.35
  November                   2,495.61
  December                   1,782.90

July has the highest average daily sales (3,032.90), while January has
the lowest (1,608.72). Sales generally rise from January to July and
then decline through much of the second half of the year, with a
November increase.

This suggests that the series contains variation at a longer timescale
than the weekly cycle. The models in this project explicitly focus on
weekly seasonality; the monthly profile is an exploratory finding and is
not evidence that the models fully capture annual seasonality.

### 4.3 Annual sales pattern

Annual totals for Store 1 were:

  Year     Total sales (units)   Change from previous year
  ------ --------------------- ---------------------------
  2013                 717,840                         ---
  2014                 826,786                     +15.18%
  2015                 861,710                      +4.22%
  2016                 937,493                      +8.79%
  2017                 971,774                      +3.66%

Annual sales increased in every year shown. Total annual sales rose by
approximately **35.4% between 2013 and 2017**.

This indicates a longer-term upward movement in the aggregated sales
series. It is relevant to the stationarity assessment and reinforces the
need to examine whether the series can be modelled directly or requires
differencing or a changing-level component.

Annual totals can also reflect changes in the store, customer base,
product mix, or other factors not included in the dataset. The analysis
does not identify the cause of the increase.

------------------------------------------------------------------------

## 5. Time-Series Diagnostics and Interpretation

### 5.1 ADF test on the original series

The Augmented Dickey-Fuller test returned:

  Statistic           Result
  --------------- ----------
  ADF statistic      -2.9841
  p-value           0.036408
  Lags used               22
  Observations         1,803

The ADF null hypothesis is that the series has a unit root
(non-stationarity). At the 5% significance level, the p-value is below
0.05, so the null hypothesis is rejected. On its own, the ADF test
provides evidence against a unit root.

### 5.2 KPSS test on the original series

The KPSS test returned:

  Statistic              Result
  ------------------ ----------
  KPSS statistic         2.0140
  Reported p-value     0.010000
  Lags used                  25

The KPSS null hypothesis is stationarity around a constant level. The
reported p-value is at the lower limit of the test's lookup table, and
the output includes an interpolation warning indicating that the actual
p-value is smaller than the reported value. The null hypothesis is
rejected.

The two original-series tests therefore give mixed evidence: ADF rejects
a unit-root null, while KPSS rejects a stationarity null. These tests
have different null hypotheses, and the combination should not be
reduced to a simple claim that the original series is stationary. The
upward annual pattern and changing level are additional reasons to
proceed cautiously.

### 5.3 First differencing

The series is first-differenced:

\[ `\Delta `{=tex}y_t = y_t-y\_{t-1} \]

After differencing, the tests returned:

-   ADF p-value: **0.000000** (rounded in the notebook output)
-   KPSS p-value: **0.100000** (the reported upper lookup-table value)

The ADF result provides strong evidence against a unit root in the
differenced series. The KPSS null of stationarity is not rejected at
conventional significance levels based on the reported result. The
notebook also reports a KPSS interpolation warning: the actual p-value
is greater than the value displayed.

Taken together, the results support using first differencing as a
reasonable modelling choice for the SARIMA candidates. They do not prove
that every form of non-stationarity or seasonality has been removed.

### 5.4 ACF, PACF, and Ljung-Box test

The ACF and PACF plots were examined for dependence across lags in the
original and differenced series. They are exploratory tools for
understanding temporal dependence and informing candidate AR and MA
orders; they should not be interpreted as a complete automatic
model-selection procedure.

The Ljung-Box test on the differenced series returned p-values displayed
as **0.00** at lags 7, 14, 21, and 28:

    Lag   Ljung-Box statistic   p-value (displayed)
  ----- --------------------- ---------------------
      7              2,104.80                  0.00
     14              4,200.82                  0.00
     21              6,281.22                  0.00
     28              8,345.01                  0.00

The null hypothesis of no autocorrelation up to the tested lag is
rejected at each lag. This indicates substantial remaining serial
dependence in the differenced series. Differencing alone has not removed
the temporal structure, which supports fitting models that account for
autoregressive, moving-average, and seasonal dependence.

------------------------------------------------------------------------

## 6. Modelling Design and Data Split

The 1,826 observations are divided chronologically:

  ------------------------------------------------------------------------
  Partition                 Observations Date range       Purpose
  ---------------- --------------------- ---------------- ----------------
  Training                         1,460 2013-01-01 to    Fit model
                                         2016-12-30       parameters

  Validation                         183 2016-12-31 to    Select/assess
                                         2017-07-01       model
                                                          specifications

  Test                               183 2017-07-02 to    Final
                                         2017-12-31       out-of-sample
                                                          evaluation
  ------------------------------------------------------------------------

The same periods are used for both methods. This is important because it
ensures that the test metrics refer to the same actual observations.

A chronological split is preferable to random splitting for this task: a
forecasting model should be trained on the past and evaluated on later
observations, rather than having future observations randomly mixed into
training data.

------------------------------------------------------------------------

## 7. SARIMA Modelling: Results and Interpretation

### 7.1 Candidate model search

Sixteen candidate configurations were evaluated. The search used:

-   Non-seasonal orders with `p` and `q` in `{0, 1}` and `d = 1`.
-   Seasonal orders with `P` and `Q` in `{0, 1}`, `D = 0`, and seasonal
    period `m = 7`.

All 16 candidates in the notebook's comparison table report successful
convergence.

The lowest AIC was **17,302.14**, for:

\[ SARIMA(1,1,1)(1,0,1)\_7 \]

However, AIC was used only to screen candidates. The five leading AIC
candidates were then evaluated on the validation period. This matters
because the candidate with the lowest AIC was not the candidate with the
best validation forecast accuracy.

### 7.2 Validation results and selected specification

  -----------------------------------------------------------------------
  SARIMA      Seasonal                AIC  Validation MAE Validation RMSE
  order       order                                       
  ----------- ----------- --------------- --------------- ---------------
  (1,1,1)     (1,0,0,7)         17,891.17          504.86      **651.47**

  (1,1,0)     (1,0,1,7)         17,344.68        1,395.72        1,688.00

  (0,1,1)     (1,0,1,7)         17,306.04        1,428.15        1,724.42

  (0,1,0)     (1,0,1,7)         17,469.17        1,449.64        1,748.14

  (1,1,1)     (1,0,1,7)         17,302.14        1,460.95        1,761.00
  -----------------------------------------------------------------------

The selected model was:

\[ `\boxed{SARIMA(1,1,1)(1,0,0)_7}`{=tex} \]

It achieved the lowest validation MAE (504.86) and RMSE (651.47) among
the five candidates tested.

An important observation is that the lowest-AIC candidate did not
produce the best validation forecast. The selected model had a higher
AIC but substantially lower validation error. This illustrates why
in-sample information criteria and out-of-sample forecast performance
answer different questions.

### 7.3 Refit model estimates

The selected specification was refitted on the combined training and
validation observations (1,643 observations).

The estimated coefficients were:

  ------------------------------------------------------------------------
  Parameter                                 Estimate Interpretation
  --------------------- ---------------------------- ---------------------
  `ar.L1`                                     0.6771 Positive first-order
                                                     autoregressive
                                                     dependence

  `ma.L1`                                    -0.9886 Strong negative
                                                     first-order
                                                     moving-average
                                                     coefficient

  `ar.S.L7`                                   0.9527 Strong seasonal
                                                     autoregressive
                                                     dependence at lag 7

  `sigma2`                      approximately 12,960 Estimated innovation
                                                     variance
  ------------------------------------------------------------------------

The coefficient estimates are statistically significant in the reported
model summary. However, coefficient significance does not establish that
the model is an adequate forecasting model. Forecast performance and
residual diagnostics must also be considered.

### 7.4 SARIMA test performance

On the held-out test period, SARIMA achieved:

  Metric                                          Result
  --------------------------------- --------------------
  MAE                                         **679.27**
  RMSE                                        **812.19**
  sMAPE                                       **23.30%**
  Empirical 95% interval coverage             **99.45%**
  Average 95% interval width          **2,406.23 units**

**Interpretation**

-   MAE of 679.27 means that the average absolute forecast error was
    approximately 679 sales units per day.
-   RMSE of 812.19 is higher than MAE because RMSE penalises larger
    errors more heavily. This indicates that some forecast errors were
    considerably larger than the typical absolute error.
-   sMAPE of 23.30% provides a scale-relative view of forecast error.
-   The nominal 95% prediction intervals covered 99.45% of actual test
    observations. On this test period, the intervals were conservative
    in the sense that they covered more observations than the nominal
    level.
-   The average interval width was 2,406.23 units. This is the average
    distance between the lower and upper forecast bounds, not an error
    metric.

Coverage above 95% is not automatically evidence of superior uncertainty
estimation. It may indicate that the intervals are wider than needed for
the observed test period. Coverage and width should be assessed
together.

### 7.5 SARIMA residual diagnostics

The Ljung-Box test on the fitted SARIMA residuals returned:

    Lag   Ljung-Box statistic   p-value (displayed)
  ----- --------------------- ---------------------
      7                292.53                  0.00
     14                321.78                  0.00
     21                330.50                  0.00
     28                344.68                  0.00

The null hypothesis of no residual autocorrelation is rejected at every
tested lag. This means the fitted SARIMA model has not captured all of
the serial dependence in the data. Its forecasts may still be useful,
but the residuals are not behaving like independent white noise.

The SARIMAX summary also reports:

-   Jarque-Bera statistic: 1,190.55, p-value displayed as 0.00.
-   Residual skew: -0.35.
-   Residual kurtosis: 7.12.
-   Heteroskedasticity statistic: 1.37, p-value displayed as 0.00.

These results indicate departures from normally distributed residuals
and evidence of non-constant residual variance under the reported
diagnostic. The residual distribution has negative skew and heavier
tails than a normal distribution would typically have.

**SARIMA assessment:** The model achieved a clear validation and test
forecast, but the residual diagnostics indicate that its specification
does not capture all temporal dependence and residual behaviour. The
small candidate grid and focus on weekly seasonality also leave room for
further model development.

------------------------------------------------------------------------

## 8. BSTS Modelling: Results and Interpretation

### 8.1 Standardisation and seasonal features

The BSTS target was standardised using training-period statistics:

-   Training mean: **2,288.85**
-   Training standard deviation: **556.54**
-   Scaled training mean: approximately **0**
-   Scaled training standard deviation: **1**

The same training mean and standard deviation were used to transform
validation and test data. This avoids using information from later
periods to define the scaling transformation.

Four weekly seasonal features were created:

-   `sin_1`
-   `cos_1`
-   `sin_2`
-   `cos_2`

These correspond to two Fourier harmonics for a period of seven days.
The features provide a smooth representation of a repeating weekly
pattern.

### 8.2 Model estimation and posterior summaries

The BSTS model was fitted using ADVI with 10,000 optimisation
iterations, followed by 1,000 approximate posterior draws.

The first fit reported an average loss of **2,372**. The refitted model
reported an average loss of **2,706.8**. These are optimisation outputs;
their absolute values should not be treated as measures of forecast
accuracy or compared directly across the two fits.

The first fitted model's posterior summary was:

  Parameter          Mean     SD   3% HDI   97% HDI
  --------------- ------- ------ -------- ---------
  `sigma_level`      0.50   0.09     0.33      0.68
  `sigma_obs`        0.82   0.12     0.60      1.03
  `beta[0]`         -0.14   0.14    -0.39      0.13
  `beta[1]`         -0.52   0.15    -0.77     -0.22
  `beta[2]`          0.31   0.15     0.04      0.59
  `beta[3]`         -0.07   0.14    -0.35      0.18

The `sigma_level` estimate represents the scale of changes in the latent
local level. The `sigma_obs` estimate represents observation noise
around the model's expected value. Both are on the standardised scale.

The beta coefficients describe the contribution of the Fourier seasonal
features. In this parameterisation, the second coefficient (`beta[1]`,
corresponding to `cos_1`) has a negative posterior mean, while `beta[2]`
(corresponding to `sin_2`) has a positive posterior mean. Their reported
3%--97% highest-density intervals do not include zero. The intervals for
`beta[0]` and `beta[3]` do include zero, so the notebook's posterior
summary gives less clear evidence for those coefficients being different
from zero.

**Inference qualification:** ArviZ emitted a shape-validation warning
because the approximate posterior output contains one chain. The
reported R-hat values are `NaN`. R-hat is not available here as a
conventional multi-chain MCMC convergence diagnostic, and the reported
effective sample sizes should not be treated as proof that ADVI has
converged. The posterior summary is descriptive of the variational
approximation. ELBO behaviour, sensitivity to fitting settings, and
predictive checks would be needed for stronger validation.

### 8.3 BSTS validation performance

The BSTS validation results were:

  Metric         Result
  -------- ------------
  MAE        **559.31**
  RMSE       **670.14**

The selected SARIMA model's validation RMSE was 651.47, approximately
2.9% lower than BSTS's validation RMSE. Thus, SARIMA performed slightly
better on the validation period under RMSE.

This is an important part of the comparison: the eventual test-period
result differs from the validation-period result. BSTS was not selected
or tuned through an extensive search of alternative BSTS specifications
in this notebook, so its validation result represents the one
implemented specification.

### 8.4 BSTS test performance

On the same held-out test period, BSTS achieved:

  Metric                                           Result
  --------------------------------- ---------------------
  MAE                                          **425.49**
  RMSE                                         **513.46**
  sMAPE                                        **15.74%**
  Empirical 95% interval coverage             **100.00%**
  Average 95% interval width          **10,487.30 units**

**Interpretation**

-   MAE of 425.49 means the average absolute error was approximately 425
    sales units per day.
-   RMSE of 513.46 indicates lower squared-error loss than SARIMA on
    this test period.
-   sMAPE of 15.74% is also lower than SARIMA's 23.30%.
-   All actual test observations fell within the reported 95% posterior
    predictive intervals.
-   However, the average interval width was 10,487.30 units, which is
    extremely broad relative to the observed daily sales range and
    substantially wider than SARIMA's intervals.

The 100% coverage result should therefore be interpreted carefully. Very
wide intervals can achieve high coverage simply because they encompass a
large range of possible outcomes. For a useful operational forecast,
uncertainty intervals should ideally achieve reasonable calibration
without being unnecessarily broad.

The large interval width may reflect uncertainty accumulating through
the stochastic local-level simulation over the multi-step forecast
horizon, alongside observation and posterior uncertainty. The notebook's
results show the broad intervals, but do not isolate the exact
contribution of each source. Further investigation is needed before
treating these intervals as decision-ready.

**BSTS assessment:** The model achieved the best point-forecast metrics
on the held-out test period, but its predictive intervals were much less
sharp than SARIMA's. Its ADVI approximation and interval behaviour also
warrant further validation.

------------------------------------------------------------------------

## 9. Final SARIMA vs BSTS Comparison

Both models were evaluated on the same 183-day test period, from 2 July
2017 to 31 December 2017.

  -------------------------------------------------------------------------
  Metric                        SARIMA                 BSTS Better observed
                                                            result
  --------------- -------------------- -------------------- ---------------
  MAE                           679.27           **425.49** BSTS

  RMSE                          812.19           **513.46** BSTS

  sMAPE                         23.30%           **15.74%** BSTS

  95% interval                  99.45%              100.00% Both above
  coverage                                                  nominal 95%;
                                                            BSTS higher

  Average                 **2,406.23**            10,487.30 SARIMA narrower
  interval width                                            
  -------------------------------------------------------------------------

### 9.1 Point-forecast accuracy

BSTS achieved lower error on all three point-forecast metrics.

Relative to SARIMA:

-   BSTS MAE was approximately **37.4% lower**.
-   BSTS RMSE was approximately **36.8% lower**.
-   BSTS sMAPE was approximately **32.4% lower**.

This indicates that BSTS tracked the realised test-period sales more
closely under the three reported error measures. RMSE gives particular
weight to larger errors, so its improvement suggests that BSTS also
reduced the squared-error contribution of larger misses over this test
period.

These are results for this store, dataset, model specification, and test
window. They do not establish that BSTS will outperform SARIMA for other
stores, products, or forecasting horizons.

### 9.2 Prediction-interval comparison

The interval results reveal a different trade-off:

-   SARIMA coverage: **99.45%**, average width: **2,406.23**.
-   BSTS coverage: **100.00%**, average width: **10,487.30**.

BSTS's average interval was approximately **4.36 times as wide** as
SARIMA's (about 335.8% wider).

Both models exceeded the nominal 95% coverage on this particular test
period. BSTS covered every actual observation, but did so with much
broader intervals. SARIMA's intervals were substantially narrower while
still covering 99.45% of actual test observations.

For this test period, SARIMA therefore provided a more compact
uncertainty range. BSTS provided the lower point-forecast errors, but
its very broad intervals limit their practical precision.

A single test period cannot establish long-run interval calibration.
Repeated rolling-origin backtests would provide a stronger assessment.

### 9.3 Overall interpretation

The results do not produce a single unqualified winner across every
aspect of forecasting:

-   **For point forecasts:** BSTS is the stronger model in this
    experiment because it has lower MAE, RMSE, and sMAPE on the test
    set.
-   **For interval sharpness:** SARIMA is stronger because its average
    prediction interval is much narrower.
-   **For empirical coverage:** both models exceed the nominal 95% level
    on the test period; BSTS reaches 100%, but its intervals are very
    broad.
-   **For model diagnostics:** SARIMA residuals retain significant
    autocorrelation, while the BSTS variational approximation requires
    additional convergence and sensitivity checks.

If the primary objective is to minimise point-forecast errors on a
comparable test period, BSTS is the observed winner. If a compact
uncertainty range is important, SARIMA's intervals are more useful in
their current form, although its residual diagnostics indicate that the
SARIMA specification could be improved.

The project therefore demonstrates why forecast evaluation should
consider both point accuracy and uncertainty rather than relying on one
metric.

------------------------------------------------------------------------

## 10. Business Interpretation for Supermarket Operations

The results have several potential implications for retail planning.

### Demand anticipation

BSTS's lower test MAE and RMSE suggest that, for this particular Store 1
series and test period, its point forecasts were closer to actual daily
sales. More accurate daily estimates can support demand anticipation and
inform replenishment planning.

### Replenishment and inventory decisions

A store could use demand forecasts as one input into estimating future
stock requirements. However, a sales forecast alone is not an order
quantity. A replenishment decision also requires information such as
current inventory, supplier lead times, safety-stock policy, delivery
schedules, product shelf life, and minimum order quantities.

### Planning for weekly patterns

The observed rise in average sales from Monday to Sunday suggests that a
store may need to account for different demand levels across the week.
This can be relevant to replenishment timing and operational planning.

### Communicating uncertainty

A point forecast gives one expected value, while an interval
communicates a range of plausible outcomes. The BSTS intervals in this
experiment are so wide that they may be less useful for operational
decisions without further refinement. SARIMA's intervals are narrower,
but residual autocorrelation and other diagnostic concerns should be
addressed.

### Important business limitation

The dataset records sales, not inventory availability or unconstrained
customer demand. If products were unavailable, recorded sales may be
lower than the demand customers would otherwise have generated. This
project therefore does **not** measure or prove reductions in stockouts,
food waste, inventory holding costs, or improvements in service level.
Those outcomes would require inventory and operational data.

------------------------------------------------------------------------

## 11. Limitations

1.  **Single store:** Only Store 1 is modelled. Results may not
    generalise to the other nine stores.
2.  **Aggregated products:** Aggregating all 50 items hides
    product-level demand patterns and differences in volatility.
3.  **Limited explanatory variables:** The dataset does not provide
    prices, promotions, weather, local events, explicit holiday
    indicators, supplier lead times, or inventory levels.
4.  **Sales are not necessarily unconstrained demand:** Stockouts can
    cause observed sales to understate customer demand.
5.  **Weekly focus:** The SARIMA and BSTS specifications focus on weekly
    seasonality. The EDA shows monthly and annual variation that is not
    explicitly modelled as a separate annual seasonal component.
6.  **Small SARIMA search:** Only 16 candidate configurations were
    tested, with a restricted set of AR and MA orders.
7.  **One BSTS specification:** The notebook does not compare
    alternative BSTS structures, prior settings, or numbers of Fourier
    harmonics.
8.  **Simplified BSTS structure:** There is a stochastic local level but
    no separate stochastic slope or stochastic seasonal state.
9.  **ADVI approximation:** ADVI is not MCMC. The single-chain ArviZ
    warning and `NaN` R-hat values mean conventional multi-chain
    convergence diagnostics are unavailable in the reported output.
10. **Gaussian likelihood:** The BSTS model uses a Gaussian observation
    model for non-negative integer sales. Gaussian forecasts can produce
    negative values and do not explicitly model count-data
    characteristics.
11. **Wide BSTS intervals:** The average BSTS interval width is
    10,487.30 units. This is a material limitation for operational use
    and should be investigated.
12. **Residual autocorrelation:** The SARIMA residual Ljung-Box tests
    reject the null of no autocorrelation at all reported lags.
13. **One test window:** A single 183-day test period provides a useful
    comparison but does not show how performance varies across different
    forecast origins and seasons.
14. **Different uncertainty constructions:** SARIMA prediction intervals
    and BSTS posterior predictive intervals arise from different
    modelling assumptions. Their empirical coverage and width can be
    compared, but their uncertainty calculations are not identical.

------------------------------------------------------------------------

## 12. Potential Improvements

Further work could strengthen both the statistical analysis and its
operational relevance:

-   Conduct rolling-origin or expanding-window backtesting across
    multiple forecast periods.
-   Test additional SARIMA orders and compare models using validation
    performance.
-   Investigate residual autocorrelation and heteroskedasticity in the
    SARIMA model.
-   Test alternative BSTS prior scales and ADVI iteration counts.
-   Compare ADVI against MCMC on a smaller or reduced model to assess
    approximation sensitivity.
-   Investigate why BSTS prediction intervals are so wide, including the
    contribution of local-level innovations over the forecast horizon.
-   Examine negative predictive draws and consider an appropriate
    transformation or likelihood for non-negative sales.
-   Add a local-linear trend or other structural components to BSTS
    where justified.
-   Include annual calendar effects, holidays, promotions, and price
    information where available.
-   Forecast individual products or product categories as well as total
    store sales.
-   Compare against seasonal-naïve, ETS, and other forecasting
    benchmarks.
-   Evaluate 7-, 14-, and 28-day horizons separately.
-   Connect forecasts to inventory data and evaluate stockout frequency,
    waste, service levels, and inventory costs.

------------------------------------------------------------------------

## 13. Tools and Technologies

  -----------------------------------------------------------------------
  Tool / library                      Purpose
  ----------------------------------- -----------------------------------
  Python                              Main programming language

  Jupyter Notebook                    Reproducible analysis and modelling
                                      workflow

  pandas                              Data loading, cleaning,
                                      aggregation, and time-series
                                      handling

  NumPy                               Numerical operations

  Matplotlib                          Visualisation

  Seaborn                             Exploratory visualisation

  statsmodels                         SARIMA, stationarity tests,
                                      decomposition, ACF/PACF, and
                                      residual diagnostics

  scikit-learn                        Forecast evaluation metrics

  PyMC                                Bayesian structural model and ADVI
                                      estimation

  ArviZ                               Posterior summaries and
                                      visualisation

  SciPy                               Supporting statistical and
                                      numerical functions
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 14. Project Structure

The following is a suggested repository structure. Update the notebook
filename if it differs in your repository.

``` text
Forecasting_Project/
│
├── data/
│   └── train.csv
│
├── notebooks/
│   └── SARIMA_BSTS.ipynb
│
├── README.md
└── requirements.txt
```

The Kaggle dataset is not included in this repository by default.
Download `train.csv` from the source linked above and place it in the
`data/` directory.

------------------------------------------------------------------------

## 15. How to Run the Project

### Step 1 --- Clone the repository

``` bash
git clone <your-repository-url>
cd Forecasting_Project
```

### Step 2 --- Create and activate a Python environment

Using conda:

``` bash
conda create -n retail-forecasting python=3.11
conda activate retail-forecasting
```

### Step 3 --- Install dependencies

``` bash
pip install pandas numpy matplotlib seaborn statsmodels scikit-learn pymc arviz scipy jupyter
```

For reproducibility, record the exact package versions used in the
environment in a `requirements.txt` file. Package compatibility may vary
by Python version and operating system.

### Step 4 --- Download the dataset

Download `train.csv` from the [Kaggle competition data
page](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data)
and save it at:

``` text
Forecasting_Project/data/train.csv
```

### Step 5 --- Launch Jupyter

``` bash
jupyter notebook
```

Open the notebook and execute the cells in order.

------------------------------------------------------------------------

## 16. Conclusion

This project compares a classical seasonal statistical model with a
Bayesian structural forecasting approach using five years of daily sales
data from one supermarket store.

The exploratory analysis identified a strong weekly sales pattern,
differences across months, and increasing annual sales totals.
Stationarity tests on the original series produced mixed evidence, while
first differencing provided more consistent evidence of stationarity.
The differenced series and fitted SARIMA residuals nevertheless retained
significant autocorrelation.

On the held-out test period, BSTS achieved the lower point-forecast
errors: its RMSE was 513.46 compared with 812.19 for SARIMA. Its MAE and
sMAPE were also lower. However, BSTS's average prediction interval was
more than four times as wide as SARIMA's. Its 100% empirical coverage
therefore came with a substantial loss of interval sharpness.

The most defensible conclusion is that **BSTS was the stronger point
forecaster in this particular test, while SARIMA produced much narrower
prediction intervals**. Neither result should be treated as universal.
SARIMA's residual diagnostics and BSTS's approximate inference and broad
predictive intervals identify clear areas for further work.

The project demonstrates an applied forecasting workflow: data
validation, exploratory analysis, stationarity diagnostics, model
development, chronological validation, held-out testing, uncertainty
assessment, and business interpretation. It also illustrates why a
forecasting model should be evaluated on more than one performance
metric.

------------------------------------------------------------------------

## Author

**Anthony Ndekere**

Applied Data Science \| Time-Series Forecasting \| Statistical Modelling
\| Bayesian Modelling

-   GitHub: [Anthony-N-Kamau](https://github.com/Anthony-N-Kamau)
-   LinkedIn: [Anthony Kamau](https://www.linkedin.com/in/anthonykamau/)

## Acknowledgements

Dataset provided through the Kaggle *Store Item Demand Forecasting
Challenge*.
