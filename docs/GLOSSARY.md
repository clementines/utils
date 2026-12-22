# Glossary

## Data and cleaning

- **Business day**: Monday to Friday. Exchange holidays are not removed, so they show up as short filled gaps.
- **Forward fill**: replacing a missing price with the last known price. Limited to a few days so long gaps stay visible.
- **Price spike**: a one-day price that jumps far from its neighbors and immediately reverses, almost always a data error. Measured against the ticker's typical daily move over the previous 21 days.
- **Log return** (`log_ret`): the natural log of today's price divided by yesterday's. Close to the percentage change for small moves, and adds up neatly over time.
- **Simple return** (`ret`): today's price divided by yesterday's, minus one.

## Features (model inputs)

All features for a day use only information available at that day's close.

| Feature | Meaning |
| --- | --- |
| `log_ret` | Today's log return |
| `log_ret_lag1`, `lag2`, `lag5` | Log return 1, 2, and 5 days earlier |
| `ret_mean_5d` | Average log return over the last 5 days |
| `vol_5d`, `vol_21d` | Volatility: standard deviation of daily log returns over the last 5 or 21 days |
| `log_vol_5d`, `log_vol_21d` | Natural log of those volatilities (better behaved inputs for volatility models) |
| `abs_log_ret` | Size of today's move, ignoring direction |
| `momentum_21d`, `momentum_63d` | Log price change over the last 21 or 63 days (about one and three months) |
| `volume_z_21d` | How unusual today's volume is versus the last 21 days, in standard deviations |

## Targets (what the models predict)

| Target | Meaning | Model |
| --- | --- | --- |
| `target_next_ret` | Tomorrow's log return | Linear regression |
| `target_up` | 1 if tomorrow's return is positive, else 0 | Logistic regression, binomial GLM |
| `target_fwd_vol_5d` | Volatility over the next 5 trading days | Gamma or Gaussian GLM |
| `target_big_moves_5d` | Number of the next 5 days with a move larger than 1.5 times recent volatility | Poisson GLM |

## Models

- **Linear regression**: predicts a number as a weighted sum of the inputs.
- **Logistic regression**: predicts the probability of a yes/no outcome.
- **Generalized linear model (GLM)**: a family of regressions where you choose a distribution that matches the target: Gaussian (any number), Gamma (positive and skewed), Poisson (counts), binomial (yes/no).
- **Regularization**: a penalty that keeps a model simple so it is less likely to fit noise.
- **Standardized coefficient**: the effect of a one standard deviation change in an input, which lets inputs with different units be compared.

## Testing and scores

- **Baseline**: the simplest sensible forecast (zero return, the historical up-rate, or the historical average). A model is only useful if it beats its baseline out of sample.
- **Walk-forward test**: train on dates up to a point, test on the following block of dates, then move forward and repeat. Mirrors how a model would actually be used.
- **Gap**: days skipped between training and test windows so that targets looking several days ahead never overlap the test period.
- **Look-ahead leakage**: accidentally letting a model see information from the future. It makes backtests look far better than reality.
- **RMSE / MAE**: average size of prediction errors (root mean squared / mean absolute). Lower is better.
- **R squared (r2)**: share of variation explained. 1 is perfect, 0 matches predicting the test-period average, negative is worse than that.
- **Accuracy**: share of correct up/down calls. Easily flattered by luck.
- **ROC AUC**: how well probabilities rank up days above down days. 0.5 is a coin flip, 1.0 is perfect.
- **Brier score / log loss**: quality of predicted probabilities. Lower is better. Log loss punishes confident wrong predictions heavily.
- **Calibration**: whether a predicted 60% chance comes true about 60% of the time.
- **Confusion matrix**: counts of correct and wrong up/down calls.
- **Deviance**: the GLM's measure of fit for its chosen distribution. Lower is better.

## Statistics

- **p-value**: how surprising the estimated effect would be if the true effect were zero. Below 0.05 is conventionally called statistically significant.
- **Confidence interval**: the range of effects consistent with the data (95% by default). If it crosses zero, there is no reliable evidence of an effect.
- **Newey-West (HAC) standard errors**: standard errors that stay valid when errors are correlated over time or change in size, both common in market data.
- **Stationarity**: a series with no persistent trend, whose average and variability are stable over time. Regression assumes it. Prices usually are not stationary; returns usually are.
- **Augmented Dickey-Fuller (ADF) test**: a test for stationarity. p-value below 0.05 suggests the series is stationary.
- **Variance inflation factor (VIF)**: how much an input overlaps with the others. Above 5 means its individual coefficient is unreliable.
- **Max drawdown**: the largest fall from a previous peak price.
- **Annualized volatility**: daily volatility scaled to a year (times the square root of 252 trading days).

## Run records

- **Run ID**: date, time, and model name identifying one run, used as the output folder name.
- **Manifest**: `manifest.json`, recording the input file fingerprint (SHA-256), settings, library versions, and git commit.
- **Model card**: `model_card.md`, a one-page summary of purpose, data, method, results versus baseline, and limitations.
