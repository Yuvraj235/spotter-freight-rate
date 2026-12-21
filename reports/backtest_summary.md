# Backtest summary

Corrupted rates flagged: 677 (1.4% of training rows).

Average over forward folds Jul, Aug, Sep, Oct (each trained only on earlier months):

| model                                        |    MAE |   RMSE |   MAPE_% |   MedianAPE_% |   bias_% |   Aug MAE |   Aug MAPE_% |
|:---------------------------------------------|-------:|-------:|---------:|--------------:|---------:|----------:|-------------:|
| Baseline: median $/mile by equipment         | 175.22 | 258.24 |     8.04 |          6.64 |    -0.42 |    193.38 |         8.2  |
| LightGBM + quote_signal + market/calendar    |  72.81 |  98.51 |     3.22 |          2.86 |    -2.46 |     76.26 |         3.75 |
| LightGBM + market/calendar (no quote_signal) |  84.6  | 111.62 |     3.57 |          3.41 |    -3.17 |     67.86 |         2.95 |
| Final: structural features only              |  51.91 |  75.19 |     2.21 |          1.9  |    -0.7  |     45.19 |         1.97 |

Daily market_index vs model residual: rho=0.91 in Jan-Jul, 0.28 in Aug-Oct.
