# Bike-share demand planner with explainable forecasts

Forecasts rentals for each hour of tomorrow, shows predicted vs actual for the last
28 days of the UCI Bike Sharing data, and explains every forecast in plain language.

**Demo video:** `<paste your Loom / YouTube unlisted link here>`

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download `hour.csv` from the UCI Bike Sharing Dataset
(https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) and save it as `data/hour.csv`.

## 2. Run (three commands, in this order)

```bash
python -m src.backtest      # tuning + rolling forecasts + comparison (a few minutes)
python -m src.validate      # checks that the explanations are trustworthy (seconds)
streamlit run app.py        # opens the dashboard in your browser
```

**Lower the loss automatically:** `python -m src.backtest --auto --trials 30` lets the data pick the settings
(loss function, tree size, learning rate, history length, inputs, recency weighting). It tries settings on the 56 days
before the test period and prints "validation MAE: default -> tuned". Add `--minutes 10` to cap the time.

**Watch the loss while training, and keep learning day by day:** `python -m src.train_loop`
prints the loss (pred vs actual) after every few trees, stops when the validation loss stops improving, predicts the last
28 days, and continues training after each finished day. Results go to `outputs/train_loop_*.csv`.

`python -m src.backtest --fast` runs a smaller version (about 30 seconds) for a quick check.
The full 28-day LightGBM rolling forecast is printed at the end with its run time
(the limit is 10 minutes on a CPU; it normally takes about a minute or two).

## 3. What each file does

| File | Job |
|---|---|
| `src/features.py` | Loads data, makes the 28-day split, builds leakage-safe inputs |
| `src/models.py` | Baseline (same hour last week), LightGBM, Holt-Winters |
| `src/backtest.py` | Tuning on a validation block, rolling 24h forecasts, comparison tables, saves one model per test day |
| `src/explain.py` | The plain-language explanation layer and the confidence check |
| `src/validate.py` | Five tests that the explanations are honest |
| `app.py` | The Streamlit dashboard |
| `outputs/` | Created by the scripts: predictions, tables, validation report, saved models |
| `WRITEUP.md` | One-page description of the explanation method, limits and validation |

## 4. Leakage statement (what counts as known at forecast time)

A forecast is made at **midnight before** the day. Allowed inputs:

- Calendar: hour, weekday, month, public holiday / working day (known in advance).
- Past rentals only, always lagged 24 hours or more (same hour yesterday, last week, 2, 3, 4 weeks ago; yesterday's average).
- Weather: the dataset has no weather forecast, so the real weather of the forecast day is **never** used.
  The model only sees **yesterday's weather at the same hour** (an honest "assume it stays similar" guess) and a table of
  **typical temperature by month and hour** built from data before the test period.

Never used: `casual` and `registered` (they add up to the answer), `instant`, and the target day's own weather.
`python -m src.validate` proves it: it blanks every number from the forecast day onward, rebuilds the inputs and the
explanation text, and checks they are identical for all 28 test days.

Training and tuning use only data before the test period. Tuning happens on the 28 days **before** the test block, and the
model is chosen on that validation block, never on the test days. Each test day is forecast by a model trained only on earlier data.

## 5. How the explanations work (short version)

For the chosen day the tool builds a "typical comparable day" (same weekday, median of the last 52 weeks), then asks the
**selected model** what each of four reasons is worth: day type, time of year, recent demand, expected weather.
Forecast = typical day + the four reasons, exactly. Numbers, signs and ranking come from the model; only the sentence
templates are written by hand. Switching to the baseline changes the explanation, because the baseline reacts only to
last week's rentals. See `WRITEUP.md`.

## 6. Picking days for the demo video

```bash
# bad-weather days (rain/snow) inside the test period
python -c "import src.features as F; d=F.load(); t=F.test_start_of(d); x=d[d.index>=t]; w=x.groupby(x.index.date)['weathersit'].max(); print(w[w>=3])"
```

Good picks: a plain Tuesday or Wednesday (normal day), 25 December 2012 (holiday), 24 and 31 December (holiday period),
and a day right after a rainy day. Note: the app flags weather using yesterday's conditions, because that is all an operator
would know at midnight.

## 7. Adding another model

Any class with `fit(X, y)` and `predict(X)` in `src/models.py` can be added to `run_all` in `src/backtest.py`
(for example Prophet or Chronos). It will appear in the comparison table automatically.
