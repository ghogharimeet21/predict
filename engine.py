"""Each 40-token input depends on exactly 60 raw minutes (20 warm-up)."""
import numpy as np
import pandas as pd
from utils import add_candlestick_features

FEATURES = ["close_return_pct", "body_pct", "range_pct", "upper_wick_ratio",
            "lower_wick_ratio", "volume_vs_recent", "volatility", "slope", "r2"]
OHLCV = ["open", "high", "low", "close", "volume"]


def segments(raw):
    if raw.symbol.nunique() != 1:
        raise ValueError("Choose one symbol")
    rows = raw.sort_values(["date", "time"]).reset_index(drop=True)
    stamp = pd.to_datetime(rows.date.astype(str), utc=True) + pd.to_timedelta(rows.time, unit="s")
    if stamp.duplicated().any() or (rows.time % 60 != 0).any():
        raise ValueError("Duplicate or unaligned candle")
    valid = (np.isfinite(rows[OHLCV]).all(axis=1) & (rows.low > 0) &
             (rows.volume >= 0) & (rows.high >= rows[["open","close"]].max(axis=1)) &
             (rows.low <= rows[["open","close"]].min(axis=1)) &
             (stamp + pd.Timedelta(minutes=1) <= pd.Timestamp.now(tz="UTC")))
    rows = rows[valid]
    for _, group in rows.groupby(stamp[valid].diff().ne(pd.Timedelta(minutes=1)).cumsum()):
        yield group.reset_index(drop=True)


def features(rows):
    f = add_candlestick_features(rows)
    f["volatility"] = f.close_return_pct.rolling(20).std()
    prices = np.lib.stride_tricks.sliding_window_view(f.close.to_numpy(), 20)
    centered = prices - prices.mean(axis=1, keepdims=True)
    x = np.arange(20) - 9.5
    cross = centered @ x
    f["slope"] = np.r_[np.full(19,np.nan), cross / (x @ x) / prices.mean(axis=1)]
    denominator = (centered**2).sum(axis=1) * (x @ x)
    f["r2"] = np.r_[np.full(19,np.nan), np.divide(cross**2, denominator,
                         out=np.zeros_like(cross), where=denominator>0)]
    return f[FEATURES].to_numpy(dtype="float32")


def excursions(reference, high, low):
    return 100 * np.maximum(0, np.stack([high/reference-1, 1-low/reference], axis=-1))


def samples(raw):
    inputs, labels = [], []
    for rows in segments(raw):
        if len(rows)<70:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(features(rows)[20:-10],40,axis=0).transpose(0,2,1)
        high = rows.high.rolling(10).max().to_numpy()[69:]
        low = rows.low.rolling(10).min().to_numpy()[69:]
        y = excursions(rows.close.to_numpy()[59:-10], high, low)
        valid = np.isfinite(windows).all(axis=(1,2))
        inputs.append(windows[valid])
        labels.append(y[valid])
    if not labels or not sum(map(len,labels)):
        raise ValueError("Split has no valid 70-minute windows")
    return np.concatenate(inputs), np.concatenate(labels)


def metrics(y, p, threshold):
    result = {}
    for i, direction in enumerate(["Up","Down"]):
        a,b = y[:,i],p[:,i]
        error = a-b
        tp = np.sum((a>=threshold)&(b>=threshold))
        actual, predicted = sum(a>=threshold),sum(b>=threshold)
        mse = np.mean(error**2)
        result[direction] = dict(MAE=float(np.abs(error).mean()), MSE=float(mse),
            RMSE=float(np.sqrt(mse)), R2=float(1-mse/a.var()) if a.var()>0 else None,
            precision=float(tp/max(1,predicted)), recall=float(tp/max(1,actual)),
            F1=float(2*tp/max(1,actual+predicted)))
    return result
