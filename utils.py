from logging import getLogger
from datetime import datetime, timedelta, timezone, date
from typing import List
import pandas as pd
import numpy as np

logger = getLogger(__name__)


def make_date_obj(date, date_format="%Y%m%d") -> datetime:
    return datetime.strptime(str(date), date_format)


def date_to_ms(date_str: str) -> int:
    dt = datetime.strptime(str(date_str), "%Y%m%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def split_datetime(ms: int):
    dt = datetime.fromtimestamp(
        ms / 1000, tz=timezone.utc
    )  # ← correct UTC, not deprecated

    date_int = int(dt.strftime("%Y%m%d"))
    seconds = dt.hour * 3600 + dt.minute * 60 + dt.second

    return date_int, seconds


def add_candlestick_features(
    df: pd.DataFrame, lookback: int = 20
) -> pd.DataFrame:
    """Add candle shape and past-only context features to a copy of ``df``.

    ``date`` is YYYYMMDD and ``time`` is seconds after midnight UTC, as
    returned by ``feed.get_data``. Rows must be chronological within each
    symbol. Shape ratios for a zero-range candle are 0. Context features
    are NaN until enough earlier candles exist.
    """
    if not isinstance(lookback, int) or lookback < 1:
        raise ValueError("lookback must be a positive integer")

    required = {"date", "time", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing candle columns: {', '.join(sorted(missing))}")

    result = df.copy()
    seconds = pd.to_numeric(result["time"], errors="raise")
    if seconds.isna().any() or not seconds.between(0, 86399).all() or not (seconds % 1 == 0).all():
        raise ValueError("time must contain whole seconds from 0 to 86399")

    dates = pd.to_datetime(result["date"].astype(str), format="%Y%m%d", utc=True)
    result["timestamp_utc"] = dates + pd.to_timedelta(seconds, unit="s")

    groups = result["symbol"] if "symbol" in result else pd.Series(0, index=result.index)
    if not result["timestamp_utc"].groupby(groups, sort=False).transform(
        lambda times: times.is_monotonic_increasing
    ).all():
        raise ValueError("candles must be chronological within each symbol")

    open_ = result["open"]
    high = result["high"]
    low = result["low"]
    close = result["close"]
    body_top = pd.concat([open_, close], axis=1).max(axis=1)
    body_bottom = pd.concat([open_, close], axis=1).min(axis=1)

    result["candle_range"] = high - low
    result["body"] = close - open_
    result["body_size"] = result["body"].abs()
    result["upper_wick"] = high - body_top
    result["lower_wick"] = body_bottom - low
    result["direction"] = (close > open_).astype(int) - (close < open_).astype(int)

    nonzero_range = result["candle_range"].replace(0, np.nan)
    result["body_ratio"] = (result["body_size"] / nonzero_range).fillna(0)
    result["upper_wick_ratio"] = (result["upper_wick"] / nonzero_range).fillna(0)
    result["lower_wick_ratio"] = (result["lower_wick"] / nonzero_range).fillna(0)
    result["close_position"] = ((close - low) / nonzero_range).fillna(0)
    result["open_position"] = ((open_ - low) / nonzero_range).fillna(0)
    result["wick_imbalance"] = (
        (result["lower_wick"] - result["upper_wick"]) / nonzero_range
    ).fillna(0)

    # Percent features make candle sizes comparable as the price level changes.
    result["body_pct"] = result["body"] / open_.replace(0, np.nan)
    result["range_pct"] = result["candle_range"] / open_.replace(0, np.nan)

    previous_close = close.groupby(groups, sort=False).shift(1)
    result["close_return_pct"] = close / previous_close.replace(0, np.nan) - 1
    result["open_gap_pct"] = open_ / previous_close.replace(0, np.nan) - 1
    result["true_range"] = pd.concat(
        [
            result["candle_range"],
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Shift before rolling so the reference averages never contain this candle.
    prior_range_mean = result["true_range"].groupby(groups, sort=False).transform(
        lambda values: values.shift(1).rolling(lookback, min_periods=lookback).mean()
    )
    prior_volume_mean = result["volume"].groupby(groups, sort=False).transform(
        lambda values: values.shift(1).rolling(lookback, min_periods=lookback).mean()
    )
    result["range_vs_recent"] = result["true_range"] / prior_range_mean.replace(0, np.nan)
    result["volume_vs_recent"] = result["volume"] / prior_volume_mean.replace(0, np.nan)

    result["mid_price"] = (high + low) / 2
    result["typical_price"] = (high + low + close) / 3
    result["weighted_close"] = (high + low + 2 * close) / 4
    return result


def shift_date(date: str | int, shift: int, date_format: str = "%Y%m%d") -> int:
    return int(
        (datetime.strptime(str(date), date_format) + timedelta(days=shift)).strftime(
            date_format
        )
    )


def hms_to_seconds(time_str: str) -> int:
    hours, minutes, seconds = map(int, time_str.split(":"))
    if hours > 23:
        raise ValueError(
            f"in {time_str} hour={hours} is not valid please enter less then 24"
        )
    if minutes > 59:
        raise ValueError(
            f"in {time_str} minute={minutes} is not valid please enter less then 60"
        )
    if seconds > 59:
        raise ValueError(
            f"in {time_str} seconds={seconds} is not valid please enter less then 60"
        )
    return (hours * 3600) + minutes * 60 + seconds


def seconds_to_hms(seconds: int) -> str:
    if seconds > 86399:
        raise ValueError(f"{seconds} is not valid please enter less then 86399")
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"

def get_dates(number_of_days: int = 1):

    end_date = date.today()
    start_date = end_date - timedelta(days=number_of_days)

    return int(start_date.strftime("%Y%m%d")), int(end_date.strftime("%Y%m%d"))


def get_atm(spot, strike_gap):
    return round(spot / strike_gap) * strike_gap


def get_date_span(
    start_date: int, end_date: int, date_format: str = "%Y%m%d"
) -> List[int]:

    start = make_date_obj(start_date, date_format)
    end = make_date_obj(end_date, date_format)

    dates: List[int] = []

    while start <= end:
        dates.append(int(start.strftime("%Y%m%d")))
        start += timedelta(days=1)

    return dates


def calc_position_size(
    account_equity: float,
    risk_per_trade: float,
    stop_distance: float,
    min_qty: float = 0.0,
    qty_step: float = 0.0,
    min_notional: float = 0.0,
    entry_price: float | None = None,
    max_notional: float | None = None,
) -> float:
    """
    Risk-based position sizing, generalized for ANY strategy that risks a
    fixed fraction of account equity per trade rather than a fixed dollar
    amount — not specific to any one strategy's indicators or entry logic.

    Core formula (see any volatility-stop trend/breakout strategy spec):
        risk_amount     = account_equity * risk_per_trade
        position_qty    = risk_amount / stop_distance

    Then the raw quantity is clamped against exchange-style constraints,
    since a mathematically "correct" size is useless if the exchange
    rejects the order:
      - min_qty     -> quantity below this is not tradeable; returns 0.0
                       (skip the trade) rather than silently rounding up
                       into a bigger-than-intended risk.
      - qty_step    -> quantity is floored to the nearest step (never
                       rounded up — rounding up would silently increase
                       risk beyond risk_per_trade).
      - min_notional / max_notional -> require entry_price to check
                       quantity * entry_price against exchange notional
                       floors/ceilings. Skipped (not enforced) if
                       entry_price is not supplied, since notional can't
                       be evaluated without it.

    Returns 0.0 (never raises) when the resulting size fails a constraint
    — the caller (strategy execute()) should treat 0.0 as "do not place
    this trade" and move on, consistent with the spec's fail-closed
    principle: an unsizeable trade is skipped, never guessed at.

    Parameters
    ----------
    account_equity : float
        Current account equity (or a fixed backtest starting balance) to
        risk a fraction of. Must be > 0.
    risk_per_trade : float
        Fraction of account_equity to risk if the stop is hit, e.g. 0.01
        for 1%. Must be > 0 and <= 1.
    stop_distance : float
        Absolute price distance between entry and stop-loss (already
        computed by the caller, e.g. via ATR * multiplier). Must be > 0.
    min_qty, qty_step, min_notional, max_notional : float, optional
        Exchange-style constraints. Each defaults to 0.0 / None, meaning
        "not enforced" — callers backtesting without exchange filters can
        omit them entirely and get the raw risk-based quantity.
    entry_price : float, optional
        Required only if min_notional or max_notional is provided.

    Returns
    -------
    float
        The position quantity to trade, already step-rounded and
        constraint-checked, or 0.0 if the trade should be skipped.
    """
    if account_equity <= 0:
        raise ValueError("account_equity must be positive")
    if not (0 < risk_per_trade <= 1):
        raise ValueError("risk_per_trade must be in (0, 1]")
    if stop_distance <= 0:
        raise ValueError("stop_distance must be positive")

    risk_amount = account_equity * risk_per_trade
    quantity = risk_amount / stop_distance

    if qty_step and qty_step > 0:
        # Floor to the step — never round up, that would exceed the
        # intended risk_per_trade.
        steps = quantity // qty_step
        quantity = steps * qty_step

    if min_qty and quantity < min_qty:
        return 0.0

    if (min_notional or max_notional) and entry_price is not None:
        notional = quantity * entry_price
        if min_notional and notional < min_notional:
            return 0.0
        if max_notional and notional > max_notional:
            return 0.0

    return quantity


class regression:
    def __init__(self, m, b, r_squared):
        self.m = m
        self.b = b
        self.r_squared = r_squared


def regression_line(y: list[float], x: list[int]) -> regression:
    x_mean = sum(x) / len(x)
    y_mean = sum(y) / len(y)

    numerator = sum((x[i] - x_mean) * (y[i] - y_mean) for i in range(len(y)))

    denominator = sum((x[i] - x_mean) ** 2 for i in range(len(x)))

    m = numerator / denominator
    b = y_mean - m * x_mean

    # Predicted y values
    predicted = [m * x[i] + b for i in range(len(x))]

    # Residual sum of squares
    ss_res = sum((y[i] - predicted[i]) ** 2 for i in range(len(y)))

    # Total sum of squares
    ss_tot = sum((value - y_mean) ** 2 for value in y)

    # R²
    r_squared = 1 - (ss_res / ss_tot)

    return regression(m, b, r_squared)

def add_regression_lines(
    df: pd.DataFrame,
    window: int = 10,
    source: str = "close"
):
    for i in range(window - 1, len(df)):

        prices = df[source].iloc[i-window+1:i+1].tolist()
        times = list(range(window))

        result = regression_line(prices, times)

        df.loc[i, "regression_m"] = result.m
        df.loc[i, "regression_b"] = result.b
        df.loc[i, "r_squared"] = result.r_squared

    return df.dropna(
        subset=["regression_m", "regression_b", "r_squared"]
    )


def resample_df(df: pd.DataFrame, interval: int) -> pd.DataFrame:
    resampled = []

    interval //= 60

    columns = ["date", "time", "open", "high", "low", "close", "volume"]

    for i in range(0, len(df), interval):
        d = df.iloc[i:i + interval][columns]

        if d.empty:
            continue

        new = d.aggregate({
            "date": lambda x: x.iloc[0],
            "time": lambda x: x.iloc[0],
            "open": lambda x: x.iloc[0],
            "high": "max",
            "low": "min",
            "close": lambda x: x.iloc[-1],
            "volume": "sum",
        })

        resampled.append(new)

    return (
        pd.DataFrame(resampled)
        .sort_values(["date", "time"])
        .reset_index(drop=True)
    ).astype(
        {"date": int, "time": int}
    )


def compute_rsi(prices: List[float]):
    changes = [prices[i] - prices[i -1] for i in range(1, len(prices))]

    gaines = [c if c > 0 else 0 for c in changes]
    losses = [-c if c < 0 else 0 for c in changes]

    avrage_gain = sum(gaines) / len(gaines)
    avrage_loss = sum(losses) / len(losses)

    rs = avrage_gain / avrage_loss

    return 100 - (100 / (1 + rs))

def add_rsi_to_df(df: pd.DataFrame, source = "close", length = 14):

    prices = df[source]

    for i in range(0, len(prices), length):

        chunk = prices.iloc[i: i + length]
        ...

