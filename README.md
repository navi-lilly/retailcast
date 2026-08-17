# RetailCast India — Forecasting Pipeline

Reproducible entry for the RetailCast India challenge (28-day daily forecast, 60
product×store series, scored on `mean_rmsse`). The modelling choices here follow
`technical_decision_log.md` — see that file for the audit evidence behind each
decision; this README covers only how to run the code.

## Setup

```bash
cd /Users/L110528/Documents/Work/Test/retailcast
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**macOS only:** LightGBM needs the OpenMP runtime, which isn't bundled. If
`import lightgbm` fails with `Library not loaded: @rpath/libomp.dylib`, install
it once via Homebrew:

```bash
brew install libomp
```

Data is read from `../starter_kit/data/` (sibling directory) — nothing here needs
copying; `retailcast_config.json` points at it by relative path.

## Run

```bash
python pipeline.py --config retailcast_config.json
```

This writes `submission.csv` (id, F1..F28) and `diagnostics.json` (CV scores,
chosen hyperparameters, regime detection results, ensemble weights, the event/SNAP
lift check) in the current directory.

For a faster dev-iteration run (coarser sampling, fewer trees, single
hyperparameter — not the setting used for the real submission), pass `--quick`.

Useful overrides: `--data-dir`, `--out`.

## What it does

1. **Loads** `sales_train.csv`, `calendar.csv`, `sell_prices.csv`, `vendor_signal.csv`.
   `market_signal.csv` is never loaded — I1 in the decision log found it to be
   target leakage (exact zero-alignment with same-day sales, ~10.4× same-day
   scaling, no horizon coverage).
2. **Builds a per-(series, day) feature table** with lag_28 / lag_35 and rolling
   means anchored on lag_28, so every feature is computable for all 28 horizon
   days from data ending at the forecast origin (a direct, non-recursive setup).
3. **Detects regimes generically** — pre-launch dead zones (I3) via a rolling-mean
   onset threshold, and internal stockout holes (I2) via long internal zero-runs —
   rather than hardcoding the specific series/dates the manual audit found. Masked
   days are excluded from training targets only, never from validation.
4. **Selects LightGBM hyperparameters** (Tweedie vs L2, `tweedie_variance_power`)
   on the most recent fold, then runs a full 3-fold expanding-window CV with the
   winner, scored by per-series RMSSE (scale from each series' own first observed
   sale, training data only) against `naive`, `seasonal_naive`, and
   `vendor_alone` baselines.
5. **Chooses a per-regime LightGBM/vendor_signal ensemble weight** by CV grid
   search (`launch`, `stockout`, `stable` buckets).
6. **Runs the event/SNAP historical-lift diagnostic** against full history (no CV
   fold contains Ram Navami or Eid al-Fitr, since both fall only in the true
   horizon — this is the decision log's flagged blind spot, checked here rather
   than assumed).
7. **Refits on full history and predicts** `d_1914`–`d_1941`, blends with
   `vendor_signal` per series' regime weight, clips to non-negative, and writes
   `submission.csv` in the exact `sample_submission.csv` id order.

## Validate before submitting

```bash
python3 ../starter_kit/validate_format.py --submission submission.csv \
    --sample ../starter_kit/data/sample_submission.csv
```

`pipeline.py` also runs an equivalent structural self-check inline and reports
PASS/FAIL in its log output.

## Runtime

A few minutes on a laptop CPU with default settings (`origin_stride=1`, full
hyperparameter grid, 3 CV folds + final fit). `--quick` cuts this to well under a
minute for iterating on the code itself.
