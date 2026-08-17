#!/usr/bin/env python3
"""
RetailCast India -- forecasting pipeline.

Reads ../starter_kit/data/, builds a direct multi-horizon global LightGBM model,
backtests it against naive/seasonal-naive/vendor-alone baselines via expanding-window
CV, blends with vendor_signal per regime, and writes submission.csv.

Design decisions here mirror technical_decision_log.md section 4. Every numbered
finding (I1-I6) referenced in comments corresponds to that log.

Run:
    python pipeline.py --config retailcast_config.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

FCOLS = [f"F{i}" for i in range(1, 29)]
CAT_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id", "event_type_1"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------

def load_raw(data_dir):
    data_dir = Path(data_dir)
    sales_wide = pd.read_csv(data_dir / "sales_train.csv")
    calendar = pd.read_csv(data_dir / "calendar.csv")
    prices = pd.read_csv(data_dir / "sell_prices.csv")
    vendor = pd.read_csv(data_dir / "vendor_signal.csv")
    # market_signal.csv is deliberately never loaded: I1, target leakage (exact
    # zero-alignment with same-day sales, ~10.4x same-day scaling, no horizon coverage).
    return sales_wide, calendar, prices, vendor


def melt_sales(sales_wide):
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    d_cols = [c for c in sales_wide.columns if c.startswith("d_")]
    long = sales_wide.melt(id_vars=id_cols, value_vars=d_cols, var_name="d", value_name="sales")
    long["day_num"] = long["d"].str.slice(2).astype(int)
    long["sales"] = long["sales"].astype(float)
    return long


def prep_calendar(calendar):
    cal = calendar.copy()
    cal["day_num"] = cal["d"].str.slice(2).astype(int)
    cal["date"] = pd.to_datetime(cal["date"])
    cal["weekofyear"] = cal["date"].dt.isocalendar().week.astype(int)
    cal["has_event"] = cal["event_name_1"].notna() & (cal["event_name_1"].astype(str).str.strip() != "")
    # I6: event_name_2 / event_type_2 are 100% null -- drop.
    cal = cal.drop(columns=[c for c in ["event_name_2", "event_type_2"] if c in cal.columns])
    return cal


def build_feature_table(sales_wide, calendar, prices, vendor):
    """One row per (id, day_num), day_num spanning history + horizon (1..1941).
    Every column here is either a raw join or a *backward-looking* lag/rolling
    stat, so it never leaks information from beyond day_num itself."""
    long = melt_sales(sales_wide)
    cal = prep_calendar(calendar)

    ids = sales_wide[["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]].drop_duplicates()
    max_day = int(cal["day_num"].max())
    full_index = pd.MultiIndex.from_product(
        [ids["id"], range(1, max_day + 1)], names=["id", "day_num"]
    ).to_frame(index=False)
    feat = full_index.merge(ids, on="id", how="left")
    feat = feat.merge(long[["id", "day_num", "sales"]], on=["id", "day_num"], how="left")

    cal_cols = ["day_num", "wm_yr_wk", "wday", "month", "year", "weekofyear",
                "event_name_1", "event_type_1", "has_event", "snap_MH", "snap_KA", "snap_TN"]
    feat = feat.merge(cal[cal_cols], on="day_num", how="left")

    feat["snap_own"] = np.select(
        [feat["state_id"] == "MH", feat["state_id"] == "KA", feat["state_id"] == "TN"],
        [feat["snap_MH"], feat["snap_KA"], feat["snap_TN"]],
        default=0,
    )

    feat = feat.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    feat = feat.sort_values(["id", "day_num"]).reset_index(drop=True)
    feat["sell_price"] = feat.groupby("id")["sell_price"].transform(lambda s: s.ffill().bfill())

    # vendor_signal is a validated ex-ante forecast, safe for every day (not
    # just the horizon -- see decision log), so it merges directly on (id, day)
    # rather than needing a lag anchor. NB: it is also blended into the final
    # forecast in search_ensemble_alpha/main -- using it here as an LGBM input
    # too is a deliberate deviation from the decision log's "avoid double-
    # counting" stance, requested explicitly rather than inferred.
    vendor_long = vendor.copy()
    vendor_long["day_num"] = vendor_long["d"].str.slice(2).astype(int)
    feat = feat.merge(vendor_long[["id", "day_num", "vendor_forecast"]], on=["id", "day_num"], how="left")
    feat["vendor_forecast"] = feat["vendor_forecast"].fillna(0.0)

    # sell_price is a published schedule known ahead of time (I4), so its
    # trailing rolling mean can use the raw (unlagged) day_num order.
    price_roll_mean_28 = feat.groupby("id")["sell_price"].transform(lambda s: s.rolling(28, min_periods=1).mean())
    feat["price_change_vs_4wk_mean"] = feat["sell_price"] / price_roll_mean_28.replace(0, np.nan) - 1

    # Backward-looking lag/rolling features anchored *on the target day*, using
    # lag>=28 so that for any horizon h in 1..28 from an origin o, target=o+h,
    # (target-28) = o+(h-28) <= o -- always known at the forecast origin. This
    # is what lets one feature set serve every horizon of a direct (non-recursive)
    # model, per the decision log's modelling plan.
    g = feat.groupby("id")["sales"]
    feat["lag_28"] = g.shift(28)
    feat["lag_35"] = g.shift(35)
    shifted = feat.groupby("id")["lag_28"]
    feat["roll_mean_7_lag28"] = shifted.transform(lambda s: s.rolling(7, min_periods=1).mean())
    feat["roll_mean_28_lag28"] = shifted.transform(lambda s: s.rolling(28, min_periods=1).mean())
    feat["roll_mean_90_lag28"] = shifted.transform(lambda s: s.rolling(90, min_periods=1).mean())
    feat["roll_std_7_lag28"] = shifted.transform(lambda s: s.rolling(7, min_periods=1).std())

    # Same trick as lag_28/lag_35: shifting by 28 + 7*k lands on the same
    # weekday as the target (28 is a multiple of 7) while staying >=28 days
    # back, so this is safe for every horizon 1..28 too.
    dow_terms = [g.shift(28 + 7 * k) for k in range(8)]
    feat["dow_mean_8wks"] = pd.concat(dow_terms, axis=1).mean(axis=1)

    return feat


# --------------------------------------------------------------------------
# Regime detection (I2 stockout holes, I3 pre-launch dead zones) -- generic,
# not hardcoded to specific series/dates, so it re-derives the same findings
# the audit made by hand.
# --------------------------------------------------------------------------

def detect_regimes(feat, cfg):
    rc = cfg["regime_detection"]
    onset, holes, regime = {}, {}, {}
    hist = feat[feat["sales"].notna()].sort_values(["id", "day_num"])
    for sid, grp in hist.groupby("id", sort=False):
        s = grp["sales"].to_numpy()
        days = grp["day_num"].to_numpy()
        n = len(s)

        mature_mean = s[-90:].mean() if n >= 90 else s.mean()
        onset_day = int(days[0])
        if mature_mean > 0:
            thresh = rc["launch_frac_threshold"] * mature_mean
            trailing = pd.Series(s).rolling(28, min_periods=1).mean().to_numpy()
            limit = min(rc["launch_search_window_days"], n)
            candidate = next((i for i in range(limit) if trailing[i] >= thresh), None)
            if candidate is not None and candidate >= rc["launch_min_run_days"]:
                onset_day = int(days[candidate])
        onset[sid] = onset_day

        hole_list = []
        i = 0
        while i < n:
            if s[i] == 0:
                j = i
                while j < n and s[j] == 0:
                    j += 1
                run_len = j - i
                touches_edge = (i == 0) or (j == n)
                if run_len >= rc["stockout_min_run_days"] and not touches_edge:
                    hole_list.append((int(days[i]), int(days[j - 1])))
                i = j
            else:
                i += 1
        holes[sid] = hole_list

        if onset_day > days[0]:
            regime[sid] = "launch"
        elif hole_list:
            regime[sid] = "stockout"
        else:
            regime[sid] = "stable"
    return onset, holes, regime


def build_mask(feat, onset, holes):
    """masked[i] True => this (id, day_num) target should be excluded from
    training (I2/I3: not representative demand). Never applied to validation."""
    df = feat[["id", "day_num"]].drop_duplicates().reset_index(drop=True)
    onset_arr = df["id"].map(onset).to_numpy()
    masked = df["day_num"].to_numpy() < onset_arr
    ids = df["id"].to_numpy()
    days = df["day_num"].to_numpy()
    for sid, hole_list in holes.items():
        if not hole_list:
            continue
        sel = ids == sid
        for a, b in hole_list:
            masked[sel] |= (days[sel] >= a) & (days[sel] <= b)
    df["masked"] = masked
    return df


def add_maturity(feat, onset):
    onset_arr = feat["id"].map(onset).to_numpy()
    maturity = feat["day_num"].to_numpy() - onset_arr
    feat["maturity"] = np.clip(maturity, 0, None)
    feat["is_mature"] = (maturity >= 0).astype(int)
    return feat


def build_vendor_lookup(vendor):
    v = vendor.copy()
    v["day_num"] = v["d"].str.slice(2).astype(int)
    return v.set_index(["id", "day_num"])["vendor_forecast"]


# --------------------------------------------------------------------------
# Direct multi-horizon sample construction
# --------------------------------------------------------------------------

FEATURE_COLS = [
    "item_id", "dept_id", "cat_id", "store_id", "state_id",
    "lag_28", "lag_35", "roll_mean_7_lag28", "roll_mean_28_lag28", "roll_mean_90_lag28",
    "roll_std_7_lag28", "dow_mean_8wks",
    "wday", "month", "weekofyear", "snap_own", "has_event", "event_type_1",
    "sell_price", "price_change_vs_4wk_mean", "maturity", "is_mature", "horizon",
    "vendor_forecast",
]


def expand_horizons(feat_slice, max_h=28, min_origin=1):
    """For each row (a target day), emit one training/eval row per valid
    horizon h such that origin = target_day - h >= min_origin. Features never
    depend on h except the explicit 'horizon' column -- see build_feature_table
    for why lag_28/lag_35 are safe for every h in 1..max_h."""
    parts = []
    day_num = feat_slice["day_num"].to_numpy()
    for h in range(1, max_h + 1):
        sel = (day_num - h) >= min_origin
        if not sel.any():
            continue
        sub = feat_slice.loc[sel].copy()
        sub["horizon"] = h
        parts.append(sub)
    if not parts:
        return feat_slice.iloc[0:0].assign(horizon=[])
    return pd.concat(parts, ignore_index=True)


def to_lgb_frame(df):
    X = df[FEATURE_COLS].copy()
    for c in CAT_COLS:
        X[c] = X[c].astype("category")
    return X


# --------------------------------------------------------------------------
# RMSSE
# --------------------------------------------------------------------------

def rmsse_scale(sales_by_id, cutoff_day):
    """Per-series scale = RMS of the one-step naive (day-over-day) diff, from
    that series' first observed sale through cutoff_day, training data only."""
    scales = {}
    for sid, s in sales_by_id.items():
        s = s[s["day_num"] <= cutoff_day].sort_values("day_num")
        nz = s.loc[s["sales"] > 0, "day_num"]
        if nz.empty:
            scales[sid] = np.nan
            continue
        first_obs = nz.iloc[0]
        tail = s.loc[s["day_num"] >= first_obs, "sales"].to_numpy()
        if len(tail) < 2:
            scales[sid] = np.nan
            continue
        diffs = np.diff(tail)
        scale = np.sqrt(np.mean(diffs ** 2))
        scales[sid] = scale if scale > 0 else np.nan
    return scales


def per_series_rmsse(preds_by_id, actuals_by_id, scales):
    """id -> RMSSE, skipping series with no valid (nonzero, non-NaN) scale."""
    out = {}
    for sid in actuals_by_id:
        scale = scales.get(sid, np.nan)
        if not scale or np.isnan(scale):
            continue
        err = np.sqrt(np.mean((actuals_by_id[sid] - preds_by_id[sid]) ** 2))
        out[sid] = err / scale
    return out


def mean_rmsse(preds_by_id, actuals_by_id, scales):
    """preds_by_id / actuals_by_id: id -> length-28 array. Equal-weighted mean
    across series, matching olympics.json's metric = 'mean_rmsse' (unweighted,
    resolving the decision log's open WRMSSE-vs-RMSSE question)."""
    vals = list(per_series_rmsse(preds_by_id, actuals_by_id, scales).values())
    return float(np.mean(vals)) if vals else np.nan


def worst_series_report(cv_result, method="lgbm", n=10):
    """Per-series RMSSE for `method`, averaged across CV folds, worst n first."""
    by_series = {}
    for fold in cv_result["folds"]:
        preds = fold["lgbm_preds"] if method == "lgbm" else fold["vendor_preds"]
        for sid, v in per_series_rmsse(preds, fold["actuals"], fold["scales"]).items():
            by_series.setdefault(sid, []).append(v)
    avg = {sid: float(np.mean(vs)) for sid, vs in by_series.items()}
    return sorted(avg.items(), key=lambda kv: kv[1], reverse=True)[:n]


# --------------------------------------------------------------------------
# Baselines (each computable from data ending at `cutoff` only)
# --------------------------------------------------------------------------

def naive_baseline(sales_by_id, cutoff):
    out = {}
    for sid, s in sales_by_id.items():
        last = s.loc[s["day_num"] == cutoff, "sales"]
        val = float(last.iloc[0]) if not last.empty else 0.0
        out[sid] = np.full(28, val)
    return out


def seasonal_naive_baseline(sales_by_id, cutoff):
    out = {}
    for sid, s in sales_by_id.items():
        s = s.set_index("day_num")["sales"]
        last7 = np.array([s.get(cutoff - 6 + k, 0.0) for k in range(7)])
        out[sid] = np.array([last7[(h - 1) % 7] for h in range(1, 29)])
    return out


def vendor_baseline(vendor_lookup, ids, cutoff):
    out = {}
    for sid in ids:
        out[sid] = np.array([vendor_lookup.get((sid, cutoff + h), 0.0) for h in range(1, 29)])
    return out


# --------------------------------------------------------------------------
# LightGBM: one fold's train/predict
# --------------------------------------------------------------------------

def make_lgb_params(objective, tweedie_power, cfg):
    mc = cfg["model"]
    params = {
        "objective": objective,
        "learning_rate": mc["learning_rate"],
        "num_leaves": mc["num_leaves"],
        "min_data_in_leaf": mc["min_data_in_leaf"],
        "verbosity": -1,
        "seed": cfg["random_seed"],
    }
    if objective == "tweedie":
        params["tweedie_variance_power"] = tweedie_power
    return params


def fit_lgbm(train_df, params, n_estimators, cat_cols=CAT_COLS, weight=None):
    X = to_lgb_frame(train_df)
    y = train_df["sales"].to_numpy()
    ds = lgb.Dataset(X, label=y, weight=weight, categorical_feature=cat_cols, free_raw_data=False)
    return lgb.train(params, ds, num_boost_round=n_estimators)


def predict_lgbm(model, pred_df):
    X = to_lgb_frame(pred_df)
    return model.predict(X)


def training_rows(feat, mask_df, max_day, stride=1, recency_halflife_days=None):
    """All (target_day, horizon) samples for target_day <= max_day, with
    launch/stockout targets (I2/I3) excluded, at the given origin_stride.
    Adds a recency sample_weight (I5: 'prefer smooth recency sample-weighting
    over fixed hard windows, so old data still contributes at low weight'),
    an exponential half-life decay measured back from max_day."""
    hist = feat[feat["day_num"] <= max_day].merge(mask_df, on=["id", "day_num"], how="left")
    hist = hist[(hist["sales"].notna()) & (~hist["masked"])]
    if stride > 1:
        hist = hist[hist["day_num"] % stride == 0]
    out = expand_horizons(hist, max_h=28, min_origin=1)
    if recency_halflife_days:
        age = max_day - out["day_num"].to_numpy()
        out["sample_weight"] = 0.5 ** (age / recency_halflife_days)
    else:
        out["sample_weight"] = 1.0
    return out


def fold_eval_rows(feat, cutoff, ids):
    """Exactly one row per (id, h) for h=1..28, origin fixed at cutoff."""
    sub = feat[(feat["day_num"] > cutoff) & (feat["day_num"] <= cutoff + 28) & (feat["id"].isin(ids))].copy()
    sub["horizon"] = sub["day_num"] - cutoff
    return sub.sort_values(["id", "horizon"])


def run_one_fold(feat, mask_df, sales_by_id, vendor_lookup, cutoff, params, n_estimators, stride, ids,
                  recency_halflife_days=None):
    train_df = training_rows(feat, mask_df, cutoff, stride=stride, recency_halflife_days=recency_halflife_days)
    model = fit_lgbm(train_df, params, n_estimators, weight=train_df["sample_weight"].to_numpy())

    eval_df = fold_eval_rows(feat, cutoff, ids)
    eval_df["pred_lgbm"] = predict_lgbm(model, eval_df)

    actuals, lgbm_preds = {}, {}
    for sid, g in eval_df.groupby("id"):
        g = g.sort_values("horizon")
        actuals[sid] = g["sales"].to_numpy()
        lgbm_preds[sid] = np.clip(g["pred_lgbm"].to_numpy(), 0, None)

    naive_preds = naive_baseline(sales_by_id, cutoff)
    seasonal_preds = seasonal_naive_baseline(sales_by_id, cutoff)
    vendor_preds = vendor_baseline(vendor_lookup, ids, cutoff)
    scales = rmsse_scale(sales_by_id, cutoff)

    scores = {
        "lgbm": mean_rmsse(lgbm_preds, actuals, scales),
        "naive": mean_rmsse(naive_preds, actuals, scales),
        "seasonal_naive": mean_rmsse(seasonal_preds, actuals, scales),
        "vendor_alone": mean_rmsse(vendor_preds, actuals, scales),
    }
    return {
        "scores": scores,
        "lgbm_preds": lgbm_preds,
        "vendor_preds": vendor_preds,
        "actuals": actuals,
        "scales": scales,
    }


def search_hyperparams(feat, mask_df, sales_by_id, vendor_lookup, ids, cfg, stride, n_estimators,
                        recency_halflife_days=None):
    """Cheap single-fold (most recent cutoff) search over objective /
    tweedie_variance_power, per decision log section 4 ('tune
    tweedie_variance_power on CV and also try L2, letting CV decide')."""
    mc = cfg["model"]
    # Most recent cutoff with a real held-out horizon (max_day itself has no
    # ground truth beyond it -- that's the actual forecast target, not a fold).
    cutoff = int(feat.loc[feat["sales"].notna(), "day_num"].max()) - cfg["cv"]["fold_horizon_days"]
    candidates = []
    for obj in mc["objective_grid"]:
        powers = mc["tweedie_variance_power_grid"] if obj == "tweedie" else [None]
        for p in powers:
            candidates.append((obj, p))

    results = []
    for obj, p in candidates:
        params = make_lgb_params(obj, p, cfg)
        fold = run_one_fold(feat, mask_df, sales_by_id, vendor_lookup, cutoff, params, n_estimators, stride, ids,
                             recency_halflife_days=recency_halflife_days)
        score = fold["scores"]["lgbm"]
        log(f"  search: objective={obj} tweedie_power={p} -> mean_rmsse={score:.4f}")
        results.append({"objective": obj, "tweedie_variance_power": p, "mean_rmsse": score, "params": params})

    best = min(results, key=lambda r: r["mean_rmsse"])
    return best, results


def run_cv(feat, mask_df, sales_by_id, vendor_lookup, ids, cfg, params, stride, n_estimators,
           recency_halflife_days=None):
    """Full expanding-window CV with the chosen hyperparams. Cutoffs are all
    <= d_1885 or later but *never* land inside the horizon, so -- as the
    decision log notes -- no fold ever contains Ram Navami / Eid al-Fitr;
    that blind spot is real and is reported in diagnostics, not hidden."""
    cc = cfg["cv"]
    max_day = int(feat.loc[feat["sales"].notna(), "day_num"].max())
    # cutoffs are all strictly before max_day, so every fold has a real held-out
    # horizon; max_day itself is reserved for the actual submission forecast.
    cutoffs = [max_day - (k + 1) * cc["fold_horizon_days"] for k in range(cc["n_folds"])]

    folds = []
    for cutoff in cutoffs:
        log(f"  CV fold cutoff=d_{cutoff}")
        fold = run_one_fold(feat, mask_df, sales_by_id, vendor_lookup, cutoff, params, n_estimators, stride, ids,
                             recency_halflife_days=recency_halflife_days)
        fold["cutoff"] = cutoff
        folds.append(fold)
        log(f"    scores: {fold['scores']}")

    avg_scores = {}
    for method in ["lgbm", "naive", "seasonal_naive", "vendor_alone"]:
        avg_scores[method] = float(np.mean([f["scores"][method] for f in folds]))
    return {"folds": folds, "avg_scores": avg_scores, "cutoffs": cutoffs}


# --------------------------------------------------------------------------
# Ensemble: per-regime LightGBM/vendor blend weight, chosen by CV
# --------------------------------------------------------------------------

def rmsse_single(pred, actual, scale):
    if not scale or np.isnan(scale):
        return np.nan
    return float(np.sqrt(np.mean((actual - pred) ** 2)) / scale)


def search_ensemble_alpha(cv_result, regime, cfg):
    """Per decision log section 4: 'a CV-chosen, per-regime weight (lean on
    vendor for sparse and launch series, on the model for high-volume stable
    series)'. Grid search alpha in blended = alpha*vendor + (1-alpha)*lgbm,
    pooling every (fold, series) observation within each regime bucket."""
    alphas = cfg["ensemble"]["alpha_grid"]
    by_regime = {}
    for fold in cv_result["folds"]:
        for sid in fold["actuals"]:
            r = regime.get(sid, "stable")
            by_regime.setdefault(r, []).append({
                "lgbm": fold["lgbm_preds"][sid],
                "vendor": fold["vendor_preds"][sid],
                "actual": fold["actuals"][sid],
                "scale": fold["scales"].get(sid, np.nan),
            })

    chosen, detail = {}, {}
    for r, entries in by_regime.items():
        scores_by_alpha = {}
        for a in alphas:
            vals = [rmsse_single(a * e["vendor"] + (1 - a) * e["lgbm"], e["actual"], e["scale"]) for e in entries]
            vals = [v for v in vals if not np.isnan(v)]
            scores_by_alpha[a] = float(np.mean(vals)) if vals else np.nan
        valid = {a: s for a, s in scores_by_alpha.items() if not np.isnan(s)}
        chosen[r] = min(valid, key=valid.get) if valid else 0.0
        detail[r] = scores_by_alpha
    return chosen, detail


# --------------------------------------------------------------------------
# Event / SNAP historical-lift diagnostic (I-log's stated remaining TODO:
# "the event/SNAP historical-lift check" -- validated here against the full
# history rather than assumed, since no CV fold contains Ram Navami / Eid).
# --------------------------------------------------------------------------

def event_snap_diagnostics(feat):
    hist = feat[feat["sales"].notna()].sort_values(["id", "day_num"]).copy()
    baseline = hist.groupby("id")["sales"].transform(
        lambda s: s.shift(1).rolling(28, min_periods=7).mean()
    )
    hist["ratio"] = hist["sales"] / baseline.replace(0, np.nan)
    hist = hist[hist["ratio"].notna() & np.isfinite(hist["ratio"])]

    baseline_mean = float(hist.loc[~hist["has_event"], "ratio"].mean())
    snap_lift = {str(k): float(v) for k, v in hist.groupby("snap_own")["ratio"].mean().to_dict().items()}

    event_rows = hist[hist["has_event"]]
    counts = event_rows["event_name_1"].value_counts()
    event_lift = {}
    for name, lift in event_rows.groupby("event_name_1")["ratio"].mean().to_dict().items():
        event_lift[name] = {"mean_ratio": float(lift), "historical_occurrences": int(counts.get(name, 0))}

    return {
        "baseline_non_event_ratio": baseline_mean,
        "snap_lift_ratio_by_flag": snap_lift,
        "event_lift_ratio": event_lift,
    }


# --------------------------------------------------------------------------
# Submission self-check (mirrors starter_kit/validate_format.py's rules)
# --------------------------------------------------------------------------

def self_check_submission(sub_df, sample_ids):
    problems = []
    if len(sub_df) != len(sample_ids):
        problems.append(f"expected {len(sample_ids)} rows, found {len(sub_df)}")
    if set(sub_df["id"]) != set(sample_ids):
        problems.append("id set does not match sample_submission")
    vals = sub_df[FCOLS].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        problems.append("inf/NaN present")
    elif (vals < 0).any():
        problems.append(f"{int((vals < 0).sum())} negative forecast value(s)")
    return problems


# --------------------------------------------------------------------------
# CLI / orchestration
# --------------------------------------------------------------------------

def load_config(config_path, quick):
    with open(config_path) as f:
        cfg = json.load(f)
    if quick:
        cfg["features"]["origin_stride"] = max(cfg["features"]["origin_stride"], 7)
        cfg["model"]["n_estimators"] = min(cfg["model"]["n_estimators"], 120)
        cfg["model"]["tweedie_variance_power_grid"] = cfg["model"]["tweedie_variance_power_grid"][:1]
        cfg["model"]["objective_grid"] = ["tweedie"]
    return cfg


def resolve_path(base_dir, path_str):
    p = Path(path_str)
    return p if p.is_absolute() else (base_dir / p)


def main():
    ap = argparse.ArgumentParser(description="RetailCast India forecasting pipeline")
    ap.add_argument("--config", default="retailcast_config.json")
    ap.add_argument("--data-dir", default=None, help="override paths.data_dir from config")
    ap.add_argument("--out", default=None, help="override paths.output_file from config")
    ap.add_argument("--quick", action="store_true",
                     help="coarser stride / fewer trees / single hyperparameter, for fast dev iteration")
    args = ap.parse_args()

    config_path = Path(args.config)
    base_dir = config_path.resolve().parent
    cfg = load_config(config_path, args.quick)

    data_dir = Path(args.data_dir) if args.data_dir else resolve_path(base_dir, cfg["paths"]["data_dir"])
    out_path = Path(args.out) if args.out else resolve_path(base_dir, cfg["paths"]["output_file"])
    diag_path = resolve_path(base_dir, cfg["paths"].get("diagnostics_file", "diagnostics.json"))
    sample_path = resolve_path(base_dir, cfg["paths"]["sample_submission"])

    t0 = time.time()
    log(f"Loading data from {data_dir}")
    sales_wide, calendar, prices, vendor = load_raw(data_dir)
    ids = sales_wide["id"].tolist()

    log("Building feature table")
    feat = build_feature_table(sales_wide, calendar, prices, vendor)

    log("Detecting regimes (I2 stockout holes, I3 pre-launch dead zones)")
    onset, holes, regime = detect_regimes(feat, cfg)
    n_launch = sum(1 for r in regime.values() if r == "launch")
    n_stockout = sum(1 for r in regime.values() if r == "stockout")
    n_stable = len(regime) - n_launch - n_stockout
    log(f"  regimes: launch={n_launch} stockout={n_stockout} stable={n_stable}")

    feat = add_maturity(feat, onset)
    mask_df = build_mask(feat, onset, holes)
    vendor_lookup = build_vendor_lookup(vendor)
    sales_by_id = {sid: g[["day_num", "sales"]] for sid, g in feat[feat["sales"].notna()].groupby("id")}

    stride = cfg["features"]["origin_stride"]
    n_estimators = cfg["model"]["n_estimators"]
    halflife = cfg["features"].get("recency_halflife_days")

    log("Searching objective / tweedie_variance_power on the most recent fold")
    best, search_results = search_hyperparams(feat, mask_df, sales_by_id, vendor_lookup, ids, cfg, stride,
                                               n_estimators, recency_halflife_days=halflife)
    log(f"  chosen: objective={best['objective']} tweedie_power={best['tweedie_variance_power']}")

    log("Running full expanding-window CV with the chosen hyperparameters")
    cv_result = run_cv(feat, mask_df, sales_by_id, vendor_lookup, ids, cfg, best["params"], stride, n_estimators,
                        recency_halflife_days=halflife)
    log(f"  CV mean_rmsse by method: {cv_result['avg_scores']}")

    worst = worst_series_report(cv_result, method="lgbm", n=10)
    log("  worst 10 series by mean CV RMSSE (lgbm):")
    for sid, v in worst:
        log(f"    {sid}: {v:.4f}")

    log("Searching per-regime ensemble alpha (LightGBM vs vendor_signal)")
    alpha, alpha_detail = search_ensemble_alpha(cv_result, regime, cfg)
    log(f"  chosen alphas: {alpha}")

    log("Event / SNAP historical-lift diagnostic")
    lift_report = event_snap_diagnostics(feat)

    log("Fitting final model on full history")
    max_day = int(feat.loc[feat["sales"].notna(), "day_num"].max())
    final_train = training_rows(feat, mask_df, max_day, stride=stride, recency_halflife_days=halflife)
    final_model = fit_lgbm(final_train, best["params"], n_estimators, weight=final_train["sample_weight"].to_numpy())

    log(f"Predicting horizon d_{max_day + 1}..d_{max_day + 28}")
    pred_df = fold_eval_rows(feat, max_day, ids)
    pred_df["pred_lgbm"] = np.clip(predict_lgbm(final_model, pred_df), 0, None)

    rows = []
    for sid, g in pred_df.groupby("id"):
        g = g.sort_values("horizon")
        a = alpha.get(regime.get(sid, "stable"), 0.0)
        vendor_vals = np.array([vendor_lookup.get((sid, max_day + h), 0.0) for h in range(1, 29)])
        blended = np.clip(a * vendor_vals + (1 - a) * g["pred_lgbm"].to_numpy(), 0, None)
        rows.append([sid] + blended.tolist())
    sub_df = pd.DataFrame(rows, columns=["id"] + FCOLS)

    sample_ids = pd.read_csv(sample_path, dtype=str)["id"].str.strip().tolist()
    sub_df = sub_df.set_index("id").loc[sample_ids].reset_index()

    problems = self_check_submission(sub_df, sample_ids)
    for p in problems:
        log(f"SELF-CHECK FAIL: {p}")
    if not problems:
        log("SELF-CHECK PASS: submission is structurally valid (60 rows, id + F1..F28, numeric, non-negative)")

    sub_df.to_csv(out_path, index=False)
    log(f"Wrote {out_path}")

    diagnostics = {
        "hyperparameter_search": search_results,
        "chosen_hyperparameters": {"objective": best["objective"], "tweedie_variance_power": best["tweedie_variance_power"]},
        "cv_mean_rmsse_by_method": cv_result["avg_scores"],
        "cv_fold_cutoffs": cv_result["cutoffs"],
        "worst_10_series_rmsse_lgbm": worst,
        "regime_counts": {"launch": n_launch, "stockout": n_stockout, "stable": n_stable},
        "regime_by_series": regime,
        "onset_day_by_series": onset,
        "stockout_holes_by_series": holes,
        "ensemble_alpha_by_regime": alpha,
        "ensemble_alpha_search_detail": alpha_detail,
        "event_snap_lift": lift_report,
        "self_check_problems": problems,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(diag_path, "w") as f:
        json.dump(diagnostics, f, indent=2, default=str)
    log(f"Wrote {diag_path}")
    log(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
