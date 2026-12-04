"""Agent 2 – Prévisionniste-Demande : features, modèle XGBoost global, prévisions."""
import numpy as np
import pandas as pd
import joblib
from xgboost import XGBRegressor
from .config import *

EVENT_TYPES = {"Sporting": 1, "Cultural": 2, "National": 3, "Religious": 4}
LAGS = (28, 35, 42, 56)          # tous >= HORIZON : prévision directe sans récursion
ROLLS = (7, 14, 28)
HIST_COLS = ["item_id", "date", "sales", "sell_price", "wday", "month", "year",
             "event_name_1", "event_type_1", "snap"]
FEATURES = (["item_code", "sell_price", "price_ratio", "price_change_7",
             "dow", "dom", "month", "weekofyear", "is_weekend", "snap", "is_event", "event_type"]
            + [f"lag_{l}" for l in LAGS] + [f"rmean_{w}" for w in ROLLS] + ["rstd_28"])


# ------------------------------------------------------------------ chargement
def load_history():
    return pd.read_parquet(PROCESSED / "m5_subset.parquet")


def load_calendar():
    return pd.read_parquet(PROCESSED / "m5_calendar.parquet")


def load_prices():
    return pd.read_parquet(PROCESSED / "m5_prices.parquet")


# ------------------------------------------------------------------ features
def make_features(df, items):
    """Features sans fuite : tous les retards / moyennes mobiles sont décalés d'au moins 28 jours."""
    df = df.sort_values(["item_id", "date"]).reset_index(drop=True).copy()
    g = df.groupby("item_id")["sales"]
    for lag in LAGS:
        df[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(28)
    for w in ROLLS:
        df[f"rmean_{w}"] = shifted.groupby(df["item_id"]).transform(lambda s: s.rolling(w, min_periods=1).mean())
    df["rstd_28"] = shifted.groupby(df["item_id"]).transform(lambda s: s.rolling(28, min_periods=2).std())

    df["dow"] = df["date"].dt.dayofweek
    df["dom"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["is_event"] = df["event_name_1"].notna().astype(int)
    df["event_type"] = df["event_type_1"].map(EVENT_TYPES).fillna(0).astype(int)
    df["price_ratio"] = df["sell_price"] / df.groupby("item_id")["sell_price"].transform("median")
    df["price_change_7"] = df["sell_price"] / df.groupby("item_id")["sell_price"].shift(7) - 1
    df["item_code"] = df["item_id"].map({it: i for i, it in enumerate(items)}).fillna(-1).astype(int)
    return df


# ------------------------------------------------------------------ métriques
def evaluate(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    return {"RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAE": float(np.mean(np.abs(err))),
            "WAPE": float(np.abs(err).sum() / max(y_true.sum(), 1e-9)),
            "Biais": float(err.sum() / max(y_true.sum(), 1e-9))}


# ------------------------------------------------------------------ modèle
XGB_PARAMS = dict(objective="count:poisson", learning_rate=0.05, max_depth=6,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                  random_state=SEED, n_jobs=-1)


def train_xgb(train, valid=None, n_estimators=800, early_stopping=50):
    """Entraîne le modèle global. Avec `valid`, utilise l'arrêt précoce."""
    train = train.dropna(subset=["lag_56"])
    if valid is not None:
        model = XGBRegressor(n_estimators=n_estimators, early_stopping_rounds=early_stopping, **XGB_PARAMS)
        model.fit(train[FEATURES], train["sales"], eval_set=[(valid[FEATURES], valid["sales"])], verbose=False)
    else:
        model = XGBRegressor(n_estimators=n_estimators, **XGB_PARAMS)
        model.fit(train[FEATURES], train["sales"], verbose=False)
    return model


def predict(model, df):
    return np.clip(model.predict(df[FEATURES]), 0, None)


def save_model(model, items, sigma):
    joblib.dump({"model": model, "items": list(items), "sigma": dict(sigma)}, MODELS / "xgb_demand.joblib")


def load_model():
    return joblib.load(MODELS / "xgb_demand.joblib")


# ------------------------------------------------------------------ prévision future
def forecast_future(model, items, hist=None, calendar=None, prices=None, horizon=HORIZON):
    """Prévision directe des `horizon` prochains jours (horizon <= 28)."""
    assert horizon <= 28, "horizon > 28 nécessiterait une prévision récursive"
    hist = load_history() if hist is None else hist
    calendar = load_calendar() if calendar is None else calendar
    prices = load_prices() if prices is None else prices
    last_date = hist["date"].max()
    fut_cal = calendar[calendar["date"] > last_date].sort_values("date").head(horizon)
    assert len(fut_cal) == horizon, "Le calendrier ne couvre pas l'horizon demandé"
    fut = pd.concat([fut_cal.assign(item_id=it) for it in items], ignore_index=True)
    fut = fut.merge(prices, on=["item_id", "wm_yr_wk"], how="left")
    last_price = hist.sort_values("date").groupby("item_id")["sell_price"].last()
    fut["sell_price"] = fut["sell_price"].fillna(fut["item_id"].map(last_price))
    fut["sales"] = np.nan
    full = pd.concat([hist[HIST_COLS], fut[HIST_COLS]], ignore_index=True)
    feat = make_features(full, items)
    out = feat[feat["date"] > last_date].copy()
    out["yhat"] = predict(model, out)
    return out[["item_id", "date", "yhat", "sell_price"]].reset_index(drop=True)
