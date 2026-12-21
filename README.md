# Freight Rate Prediction (Spotter ML assessment)

Predicts `posted_rate` for 12,000 freight loads (Nov–Dec 2025) from 48,000 labelled loads (Jan–Oct 2025).

**Result:** about **2.2% MAPE** (1.9% median error, MAE about $52) averaged over Jul–Oct forward-chaining folds, and **2.0% on August**, the month that behaves most like the validation set. A median $/mile baseline scores 8.0%.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put Spotter's files in `data/` with these names:

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

Then run the whole pipeline (about 2 minutes on a laptop):

```bash
bash run_all.sh
```

Or step by step:

| Step | Command | Output |
|---|---|---|
| 1. Explore data quality | `python analysis.py` | `reports/data_quality.md`, `reports/fig_quote_signal_regimes.png` |
| 2. Time-based backtest | `python evaluate.py` | `reports/backtest_summary.md`, `reports/backtest_results.csv`, figures |
| 3. Train + predict | `python train_and_predict.py` | `validation_predictions.csv`, filled `data/december_chart_inputs.csv` |
| 4. Spotter scorer | `python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv` | `scorer_results/candidate_december.png` |

## What I found in the data

1. **`quote_signal` changes meaning by month.** In Jan–Mar, Jun and Sep it is almost exactly the posted $/mile (Spearman 0.97, effectively a leaked target). In Apr, May, Jul and Oct it is inverted (−0.96). In August and in both validation months it is unrelated to distance or equipment. A model that uses it looks great on a random split and degrades on validation, so it is **excluded**.
2. **`market_index` drifted.** Its link to rates was strong in Jan–Jul (daily correlation with model residuals 0.91) and weak after (0.28). Adding it, or day-of-week, made every forward fold worse, so it is excluded too.
3. **677 corrupted rates (1.4%)** sit at 0.2–0.5× or 2.2–5.8× the expected rate with nothing in between. The model trains on log(rate) with a Huber loss so they have little pull. They are excluded when scoring backtest folds.
4. **Negative weights** (292 train, 145 validation) have the same magnitude range as normal weights, so they are treated as sign errors (`abs`). Missing weights get the training median for that equipment type.
5. **8 cities appear only in validation** (12% of validation loads), so the model uses coordinates and distances, not city IDs.
6. **The validation period is entirely after the training period**, so all validation is time-based: train on earlier months, test on a later one.

## Model

LightGBM regressor on `log(posted_rate)`, Huber loss, 1,500 trees. Features: `distance`, `log(distance)`, straight-line miles between the cities, pickup and delivery coordinates, equipment type, weight. The final model is trained on all of Jan–Oct.

## December chart

Every December row has the same lane, distance, equipment and weight; only the date changes. The final model has no date or market features, because every date-linked signal I tested failed out of time, so it predicts the same **$829.17** every day. That matches the history of this lane: Dry Van loads from Lexington to Fort Wayne paid $760–$880, and similar 330–390 mile Dry Van loads had a median of $836 in Aug–Oct. Learning holiday seasonality would need December data from a previous year.

## Repository layout

```
freight/data.py         loading, coordinate lookup, weight cleaning, outlier flag
freight/features.py     feature building (final + ablation feature sets)
freight/model.py        LightGBM wrapper (log target, Huber loss)
analysis.py             data-quality checks and quote_signal regime test
evaluate.py             forward-chaining backtest, ablations, market drift check
train_and_predict.py    final fit and both prediction files
score.py                Spotter's scorer (unchanged)
reports/                findings, backtest tables and figures
```
