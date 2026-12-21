# Data-quality findings

- Train: 48,000 loads, 2025-01-01 to 2025-10-31
- Validation: 12,000 loads, 2025-11-01 to 2025-12-31 (entirely after the training period, so validation must be time-based)
- Missing values in train: weight=300, market_index=374
- Negative weights in train: 292 (|weight| range of those rows: 5,000-47,500 lb, same as normal rows, so treated as sign errors)
- Missing values in validation: weight=165, market_index=249
- Negative weights in validation: 145 (|weight| range of those rows: 8,229-47,500 lb, same as normal rows, so treated as sign errors)
- Cities in validation but never in training: Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego (12.1% of validation loads). City IDs cannot be used; coordinates can.

## quote_signal by month

|   month | set        |   rho(quote_signal, $/mile) |   rho(quote_signal, log distance) |
|--------:|:-----------|----------------------------:|----------------------------------:|
|       1 | train      |                       0.963 |                            -0.788 |
|       2 | train      |                       0.965 |                            -0.777 |
|       3 | train      |                       0.97  |                            -0.758 |
|       4 | train      |                      -0.963 |                             0.773 |
|       5 | train      |                      -0.968 |                             0.789 |
|       6 | train      |                       0.968 |                            -0.759 |
|       7 | train      |                      -0.965 |                             0.776 |
|       8 | train      |                      -0.022 |                             0.018 |
|       9 | train      |                       0.967 |                            -0.767 |
|      10 | train      |                      -0.959 |                             0.788 |
|      11 | validation |                     nan     |                             0.018 |
|      12 | validation |                     nan     |                             0.011 |

In Jan-Mar, Jun and Sep quote_signal is almost exactly the posted $/mile (leaked target). In Apr, May, Jul and Oct it is inverted. In August, and in both validation months, it is unrelated to distance or equipment: noise. A model that relies on it will look excellent on a random split and fail on validation.
