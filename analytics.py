"""The math from the Colab notebook: measures, the screen, the portfolio tracker and risk checks.

Nothing here talks to the internet or to Streamlit, so it can be tested on its own.
"""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252

# NYSE holidays between the start and end of the game.
MARKET_HOLIDAYS = ["2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26"]

DEFAULT_WEIGHTS = {
    "ret_3m": 0.35,           # momentum
    "return_per_risk": 0.35,  # steady gains
    "ret_1m": 0.10,           # very recent momentum
    "low_volatility": 0.10,   # calmer stocks rank higher
    "trend": 0.10,            # above the 200-day average
}
DEFAULT_OVERBOUGHT_PENALTY = 1.0

# Risk level cut-offs, by yearly volatility.
LOWER_RISK_BELOW = 0.20
HIGHER_RISK_ABOVE = 0.35
BIG_POSITION = 0.20  # one stock above 20% of the portfolio gets flagged


# ---------- measures ----------

def rsi(close, period=14):
    """Wilder's RSI: average gain vs average loss over `period` days."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    out = 100 - 100 / (1 + rs)
    return out.where(avg_loss != 0, 100.0)


def pct_change_over(close, days):
    close = close.dropna()
    if len(close) <= days:
        return np.nan
    return close.iloc[-1] / close.iloc[-1 - days] - 1


def max_drawdown(close):
    close = close.dropna()
    if close.empty:
        return np.nan
    return (close / close.cummax() - 1).min()


def compute_stats(closes):
    """One row of measures per ticker (the notebook's `stats` table)."""
    returns = closes.pct_change(fill_method=None)
    rows = []
    for t in closes.columns:
        c = closes[t].dropna()
        if c.empty:
            continue
        vol = returns[t].std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        ret_6m = pct_change_over(c, 126)
        has_200 = len(c) >= 200
        sma200 = c.rolling(200).mean().iloc[-1] if has_200 else np.nan
        sma50 = c.rolling(50).mean().iloc[-1] if len(c) >= 50 else np.nan
        rows.append(
            {
                "ticker": t,
                "last_close": c.iloc[-1],
                "ret_1m": pct_change_over(c, 21),
                "ret_3m": pct_change_over(c, 63),
                "ret_6m": ret_6m,
                "volatility": vol,
                "return_per_risk": ret_6m / vol if vol else np.nan,
                "above_sma200": bool(c.iloc[-1] > sma200) if has_200 else None,
                "sma50_over_200": bool(sma50 > sma200) if has_200 else None,
                "rsi14": rsi(c).iloc[-1],
                "max_drawdown": max_drawdown(c),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("ticker")


def rank_watchlist(stats, benchmark, weights=None, overbought_penalty=DEFAULT_OVERBOUGHT_PENALTY):
    """The screen: a weighted average of ranks, so a lower score is better."""
    weights = weights or DEFAULT_WEIGHTS
    cands = stats.drop(index=[benchmark], errors="ignore").copy()
    if cands.empty:
        return cands
    n = len(cands)
    ranks = pd.DataFrame(index=cands.index)
    ranks["ret_3m"] = cands["ret_3m"].rank(ascending=False)
    ranks["return_per_risk"] = cands["return_per_risk"].rank(ascending=False)
    ranks["ret_1m"] = cands["ret_1m"].rank(ascending=False)
    ranks["low_volatility"] = cands["volatility"].rank(ascending=True)
    ranks["trend"] = cands["above_sma200"].map({True: 1.0, False: float(n)}).astype(float)
    # A measure that can't be computed yet (too little history) counts as middle of the pack.
    ranks = ranks.fillna((n + 1) / 2)

    total_weight = sum(weights.values()) or 1.0
    cands["score"] = sum(ranks[k] * w for k, w in weights.items()) / total_weight
    cands.loc[cands["rsi14"] > 70, "score"] += overbought_penalty
    return cands.sort_values("score")


# ---------- holdings ----------

def _to_float(value):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f


def _to_date(value):
    if value is None or value == "":
        return None
    ts = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(ts) else ts.normalize()


def clean_holdings(rows):
    """Tidy raw rows (from the file or the editor). Returns (holdings, problems)."""
    holdings, problems = [], []
    for i, r in enumerate(rows, 1):
        ticker = str(r.get("ticker") or "").strip().upper()
        if not ticker or ticker in ("NONE", "NAN"):
            continue  # blank row
        shares = _to_float(r.get("shares"))
        buy_price = _to_float(r.get("buy_price"))
        buy_date = _to_date(r.get("buy_date"))
        sell_price = _to_float(r.get("sell_price"))
        sell_date = _to_date(r.get("sell_date"))
        watch_price = _to_float(r.get("watch_price"))

        if shares is None or shares <= 0:
            problems.append(f"Row {i} ({ticker}): shares must be more than 0.")
            continue
        if buy_price is None or buy_price <= 0:
            problems.append(f"Row {i} ({ticker}): buy price must be more than 0.")
            continue
        if buy_date is None:
            problems.append(f"Row {i} ({ticker}): add the date you bought it.")
            continue
        if (sell_price is None) != (sell_date is None):
            problems.append(f"Row {i} ({ticker}): a sale needs both a sell price and a sell date.")
            continue
        if sell_date is not None and sell_date < buy_date:
            problems.append(f"Row {i} ({ticker}): the sell date is before the buy date.")
            continue

        holdings.append(
            {
                "ticker": ticker,
                "shares": shares,
                "buy_price": buy_price,
                "buy_date": buy_date.strftime("%Y-%m-%d"),
                "sell_price": sell_price,
                "sell_date": sell_date.strftime("%Y-%m-%d") if sell_date is not None else None,
                "watch_price": watch_price if watch_price and watch_price > 0 else None,
            }
        )
    return holdings, problems


def trading_days_left(today, game_end):
    today, game_end = pd.Timestamp(today).normalize(), pd.Timestamp(game_end).normalize()
    if today >= game_end:
        return 0
    return len(pd.bdate_range(today + pd.Timedelta(days=1), game_end, freq="C", holidays=MARKET_HOLIDAYS))


def track_portfolio(closes, holdings, starting_cash, game_start, benchmark, fee_per_trade=0.0, today=None):
    """Value the portfolio for every trading day since the game started.

    For each day: stocks you held (shares x that day's close) plus leftover cash.
    Cash goes down when you buy (price x shares + fee) and up when you sell.
    The benchmark line is the same starting cash put into the benchmark on day one.
    """
    game_start = pd.Timestamp(game_start).normalize()
    today = pd.Timestamp(today).normalize() if today is not None else pd.Timestamp.today().normalize()

    px = closes.loc[closes.index >= game_start].ffill()
    game_started = not px.empty
    if not game_started:
        px = closes.tail(1).ffill()
    last_price_date = px.index.max()

    # A trade made after the newest price (for example, today before the close is
    # published) still counts: add a row for today that reuses the newest prices.
    trade_dates = []
    for h in holdings:
        trade_dates.append(pd.Timestamp(h["buy_date"]))
        if h.get("sell_date"):
            trade_dates.append(pd.Timestamp(h["sell_date"]))
    if game_started and any(last_price_date < d <= today for d in trade_dates):
        px.loc[today] = px.iloc[-1]

    idx = px.index
    stock_value = pd.Series(0.0, index=idx)
    cash = pd.Series(float(starting_cash), index=idx)
    rows, missing = [], []

    for h in holdings:
        t, shares, buy_price = h["ticker"], h["shares"], h["buy_price"]
        bought = idx >= pd.Timestamp(h["buy_date"])
        sold = idx >= pd.Timestamp(h["sell_date"]) if h.get("sell_date") else np.zeros(len(idx), dtype=bool)
        held = bought & ~sold

        if t in px and px[t].notna().any():
            price = px[t].fillna(buy_price)
        else:
            price = pd.Series(buy_price, index=idx)  # no price data: carry it at cost
            if t not in missing:
                missing.append(t)

        stock_value += (price * shares).where(held, 0.0)
        cash -= pd.Series(np.where(bought, shares * buy_price + fee_per_trade, 0.0), index=idx)
        if h.get("sell_date"):
            cash += pd.Series(np.where(sold, shares * h["sell_price"] - fee_per_trade, 0.0), index=idx)

        is_closed = bool(h.get("sell_date")) and pd.Timestamp(h["sell_date"]) <= today
        is_open = pd.Timestamp(h["buy_date"]) <= today and not is_closed
        last = float(price.iloc[-1])
        end_price = h["sell_price"] if is_closed else last
        rows.append(
            {
                "ticker": t,
                "status": "Sold" if is_closed else ("Open" if is_open else "Planned"),
                "shares": shares,
                "buy_price": buy_price,
                "buy_date": h["buy_date"],
                "last_close": last,
                "sell_price": h.get("sell_price"),
                "sell_date": h.get("sell_date"),
                "market_value": last * shares if is_open else 0.0,
                "gain": (end_price - buy_price) * shares if (is_open or is_closed) else 0.0,
                "gain_pct": end_price / buy_price - 1 if (is_open or is_closed) else 0.0,
                "watch_price": h.get("watch_price"),
            }
        )

    total = stock_value + cash
    summary = pd.DataFrame(rows)
    total_now = float(total.iloc[-1])
    if not summary.empty:
        summary["weight"] = summary["market_value"] / total_now if total_now else 0.0

    bench = None
    bench_ret = None
    if benchmark in px and px[benchmark].notna().any():
        b = px[benchmark].dropna()
        bench = starting_cash * px[benchmark] / b.iloc[0]
        bench_ret = float(bench.iloc[-1] / starting_cash - 1)

    return {
        "total": total,
        "stock_value": stock_value,
        "cash": cash,
        "bench": bench,
        "summary": summary,
        "total_now": total_now,
        "cash_now": float(cash.iloc[-1]),
        "stocks_now": float(stock_value.iloc[-1]),
        "my_ret": total_now / starting_cash - 1 if starting_cash else 0.0,
        "bench_ret": bench_ret,
        "last_price_date": last_price_date,
        "game_started": game_started,
        "missing": missing,
    }


def positions_by_ticker(summary):
    """Open holdings added up per ticker (two purchases of one stock become one line)."""
    if summary is None or summary.empty:
        return pd.DataFrame()
    open_rows = summary[summary["status"] == "Open"]
    if open_rows.empty:
        return pd.DataFrame()
    g = open_rows.groupby("ticker", sort=False)
    out = pd.DataFrame(
        {
            "shares": g["shares"].sum(),
            "cost": g.apply(lambda d: float((d["shares"] * d["buy_price"]).sum()), include_groups=False),
            "market_value": g["market_value"].sum(),
            "gain": g["gain"].sum(),
            "weight": g["weight"].sum(),
            "last_close": g["last_close"].last(),
            "watch_price": g["watch_price"].max(),
        }
    )
    out["gain_pct"] = out["gain"] / out["cost"]
    return out


# ---------- risk ----------

def risk_level(volatility):
    if volatility is None or np.isnan(volatility):
        return "Unknown"
    if volatility < LOWER_RISK_BELOW:
        return "Lower"
    if volatility <= HIGHER_RISK_ABOVE:
        return "Medium"
    return "Higher"


def risk_table(closes, positions, stats, benchmark):
    """Risk measures and plain-language flags for each stock you hold."""
    if positions is None or positions.empty:
        return pd.DataFrame()
    returns = closes.pct_change(fill_method=None)
    bench_r = returns[benchmark] if benchmark in returns else None
    rows = []
    for t, p in positions.iterrows():
        s = stats.loc[t] if t in stats.index else None
        vol = float(s["volatility"]) if s is not None else np.nan
        beta = np.nan
        if bench_r is not None and t in returns and t != benchmark:
            pair = pd.concat([returns[t], bench_r], axis=1).dropna()
            if len(pair) > 30 and pair.iloc[:, 1].var() > 0:
                beta = pair.iloc[:, 0].cov(pair.iloc[:, 1]) / pair.iloc[:, 1].var()
        elif t == benchmark:
            beta = 1.0

        flags = []
        watch = p.get("watch_price")
        room = np.nan
        if watch is not None and not pd.isna(watch):
            room = p["last_close"] / watch - 1
            if room < 0:
                flags.append("Below your sell-check price")
            elif room < 0.03:
                flags.append("Close to your sell-check price")
        if p["weight"] > BIG_POSITION and t != benchmark:  # the benchmark is a whole-market fund
            flags.append(f"Big position (over {BIG_POSITION:.0%} of the portfolio)")
        if s is not None:
            if s["above_sma200"] is not None and not bool(s["above_sma200"]):
                flags.append("Below its 200-day average (downtrend)")
            if s["rsi14"] > 70:
                flags.append("RSI above 70 (overbought)")
            elif s["rsi14"] < 30:
                flags.append("RSI below 30 (oversold)")
            if s["max_drawdown"] < -0.30:
                flags.append("Has dropped over 30% from a peak this past year")
        if s is None:
            flags.append("No price data")

        rows.append(
            {
                "ticker": t,
                "risk_level": risk_level(vol),
                "weight": p["weight"],
                "volatility": vol,
                "beta": beta,
                "max_drawdown": float(s["max_drawdown"]) if s is not None else np.nan,
                "rsi14": float(s["rsi14"]) if s is not None else np.nan,
                "above_sma200": s["above_sma200"] if s is not None else None,
                "watch_price": watch,
                "room_to_watch": room,
                "flags": "; ".join(flags) if flags else "None",
            }
        )
    return pd.DataFrame(rows).set_index("ticker")


def portfolio_volatility(closes, positions):
    """Yearly volatility of the whole portfolio at today's weights (cash counts as zero risk)."""
    if positions is None or positions.empty:
        return np.nan
    tickers = [t for t in positions.index if t in closes.columns]
    if not tickers:
        return np.nan
    returns = closes[tickers].pct_change(fill_method=None).dropna(how="any")
    if len(returns) < 20:
        return np.nan
    weights = positions.loc[tickers, "weight"]
    daily = (returns * weights).sum(axis=1)
    return float(daily.std() * np.sqrt(TRADING_DAYS_PER_YEAR))


def correlation(closes, tickers):
    tickers = [t for t in dict.fromkeys(tickers) if t in closes.columns]
    if len(tickers) < 2:
        return pd.DataFrame()
    return closes[tickers].pct_change(fill_method=None).corr()


# ---------- checking a stock you don't own ----------

def assess_stock(closes, ticker, benchmark):
    """Risk measures and plain-language flags for any one stock, owned or not."""
    if ticker not in closes.columns or closes[ticker].dropna().empty:
        return None
    stats = compute_stats(closes[[c for c in dict.fromkeys([ticker, benchmark]) if c in closes.columns]])
    s = stats.loc[ticker]
    returns = closes.pct_change(fill_method=None)
    beta = np.nan
    if ticker == benchmark:
        beta = 1.0
    elif benchmark in returns:
        pair = pd.concat([returns[ticker], returns[benchmark]], axis=1).dropna()
        if len(pair) > 30 and pair.iloc[:, 1].var() > 0:
            beta = pair.iloc[:, 0].cov(pair.iloc[:, 1]) / pair.iloc[:, 1].var()

    flags = []
    if s["above_sma200"] is not None and not bool(s["above_sma200"]):
        flags.append("Below its 200-day average (downtrend)")
    if s["rsi14"] > 70:
        flags.append("RSI above 70 (overbought, may be due for a pause)")
    elif s["rsi14"] < 30:
        flags.append("RSI below 30 (oversold, has fallen a lot lately)")
    if s["max_drawdown"] < -0.30:
        flags.append("Has dropped over 30% from a peak this past year")
    if s["volatility"] > HIGHER_RISK_ABOVE:
        flags.append("Very bumpy: big daily price swings")
    if not np.isnan(beta) and beta > 1.3:
        flags.append(f"Swings more than the market (beta {beta:.2f})")
    if len(closes[ticker].dropna()) < 200:
        flags.append("Less than a year of price history, so some measures are missing")

    out = s.to_dict()
    out.update(
        {
            "ticker": ticker,
            "risk_level": risk_level(s["volatility"]),
            "beta": beta,
            "bench_volatility": float(stats.loc[benchmark, "volatility"]) if benchmark in stats.index else np.nan,
            "flags": flags,
        }
    )
    return out


def what_if_buy(closes, positions, total_now, cash_now, ticker, shares, price, fee_per_trade=0.0):
    """What the portfolio would look like after buying `shares` of `ticker` at `price`."""
    cost = shares * price + fee_per_trade
    new_total = total_now - fee_per_trade
    before = positions[["weight"]].copy() if positions is not None and not positions.empty else pd.DataFrame(columns=["weight"])
    after = before.copy()
    add = shares * price / new_total if new_total else 0.0
    if ticker in after.index:
        after.loc[ticker, "weight"] = after.loc[ticker, "weight"] * total_now / new_total + add
    else:
        after.loc[ticker, "weight"] = add
    return {
        "cost": cost,
        "cash_after": cash_now - cost,
        "weight_after": float(after.loc[ticker, "weight"]),
        "vol_before": portfolio_volatility(closes, before) if not before.empty else 0.0,
        "vol_after": portfolio_volatility(closes, after),
    }
