import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")


def fetch_data(ticker: str) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(ticker, period="3y", interval="1d", progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data returned for '{ticker}'. Check the symbol.")
    df.dropna(inplace=True)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Features:
      daily_return  - % change in today vs yesterday close
      ma5           - 5-day moving average of close
      ma10          - 10-day moving average of close
      vol_change    - % change in volume
    Target:
      1 = UP   (tomorrow close > today close)
      0 = DOWN (tomorrow close <= today close)
    """
    data = df.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    close  = data["Close"].squeeze()
    volume = data["Volume"].squeeze()

    data["daily_return"] = close.pct_change()
    data["ma5"]          = close.rolling(5).mean()
    data["ma10"]         = close.rolling(10).mean()
    data["vol_change"]   = volume.pct_change()
    data["Target"]       = (close.shift(-1) > close).astype(int)

    data.dropna(inplace=True)
    return data


def train_models(data: pd.DataFrame):
    """Time-based 80/20 split. No shuffling."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    from sklearn.preprocessing import StandardScaler

    FEATURES = ["daily_return", "ma5", "ma10", "vol_change"]
    X = data[FEATURES].values
    y = data["Target"].values

    split = int(len(X) * 0.80)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    scaler = StandardScaler()
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(scaler.fit_transform(X_train), y_train)
    lr_acc = accuracy_score(y_test, lr.predict(scaler.transform(X_test)))

    rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
    rf.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test))

    importances = dict(zip(FEATURES, rf.feature_importances_))
    return lr, rf, scaler, lr_acc, rf_acc, importances


def predict_next_day(data, rf, scaler, lr):
    FEATURES = ["daily_return", "ma5", "ma10", "vol_change"]
    latest   = data[FEATURES].iloc[[-1]].values
    rf_pred  = rf.predict(latest)[0]
    rf_proba = rf.predict_proba(latest)[0]
    lr_pred  = lr.predict(scaler.transform(latest))[0]
    return rf_pred, rf_proba, lr_pred


def get_close_series(data):
    c = data["Close"]
    return c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c


def estimate_next_close(today_close, data, direction):
    pct = get_close_series(data).pct_change().dropna().tail(60).abs().mean()
    return today_close * (1 + pct if direction == 1 else 1 - pct)


def run_pipeline(ticker: str) -> dict:
    """
    Runs the full ML pipeline for a given ticker.
    Returns a dict of all values app.py needs for display.
    """
    raw_df       = fetch_data(ticker)
    data         = build_features(raw_df)
    lr, rf, scaler, lr_acc, rf_acc, importances = train_models(data)
    rf_pred, rf_proba, lr_pred = predict_next_day(data, rf, scaler, lr)
    close_series = get_close_series(data)
    today_close  = float(close_series.iloc[-1])
    next_close   = estimate_next_close(today_close, data, rf_pred)

    return {
        "rf_pred":      rf_pred,
        "rf_proba":     rf_proba,
        "lr_pred":      lr_pred,
        "lr_acc":       lr_acc,
        "rf_acc":       rf_acc,
        "importances":  importances,
        "close_series": close_series,
        "today_close":  today_close,
        "next_close":   next_close,
        "direction":    "UP ▲" if rf_pred == 1 else "DOWN ▼",
        "price_sym":    "₹" if ".NS" in ticker else "$",
        "models_agree": lr_pred == rf_pred,
    }