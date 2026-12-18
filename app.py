"""Investment Game Tracker: the Colab notebook as a website.

Pages: Portfolio, Holdings (add and edit), Screener, Charts, Risk, News.
Prices and news come from Massive. The API key is read from Streamlit Secrets
(MASSIVE_API_KEY) and is never shown on the page.
"""

import base64
import hmac
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

import analytics as an
import massive

PORTFOLIO_FILE = Path(__file__).parent / "portfolio.json"
GITHUB_API = os.environ.get("GITHUB_API_URL", "https://api.github.com")
PAGES = ["Portfolio", "Holdings", "Screener", "Charts", "Risk", "Check a stock", "News"]

st.set_page_config(page_title="Investment Game Tracker", page_icon="📈", layout="wide")


# ---------------------------------------------------------------- settings and secrets

def secret(name, default=None):
    """Read a value from Streamlit Secrets, or an environment variable with the same name."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.environ.get(name, default)


def today_ny():
    return pd.Timestamp(datetime.now(ZoneInfo("America/New_York")).date())


def load_portfolio_file():
    data = json.loads(PORTFOLIO_FILE.read_text())
    holdings, _ = an.clean_holdings(data.get("holdings", []))
    s = data.get("settings", {})
    return {
        "settings": {
            "starting_cash": float(s.get("starting_cash", 100000)),
            "game_start": str(s.get("game_start", "2026-12-16")),
            "game_end": str(s.get("game_end", "2027-04-09")),
            "benchmark": str(s.get("benchmark", "SPY")).upper(),
            "fee_per_trade": float(s.get("fee_per_trade", 5)),
            "lookback_days": int(s.get("lookback_days", 400)),
        },
        "watchlist": list(dict.fromkeys(str(t).upper() for t in data.get("watchlist", []))),
        "holdings": holdings,
    }


def portfolio_json(pf):
    return json.dumps(pf, indent=2) + "\n"


if "pf" not in st.session_state:
    st.session_state.pf = load_portfolio_file()
    st.session_state.saved_json = portfolio_json(st.session_state.pf)
    st.session_state.editor_version = 0

pf = st.session_state.pf
settings = pf["settings"]
BENCHMARK = settings["benchmark"]
TODAY = today_ny()

API_KEY = secret("MASSIVE_API_KEY")
massive.set_requests_per_minute(int(secret("REQUESTS_PER_MINUTE", 5)))


# ---------------------------------------------------------------- look and feel

def is_dark():
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


DARK = is_dark()
C = {
    "blue": "#338ced" if DARK else "#257de0",
    "orange": "#e76624" if DARK else "#f47230",
    "aqua": "#00a888" if DARK else "#00b894",
    "red": "#eb6263" if DARK else "#ec4647",
    "neutral": "#6b6b6b" if DARK else "#b5b5b5",
    "ink": "#efefef" if DARK else "#191919",
    "ink2": "#9c9c9c" if DARK else "#666666",
    "grid": "#303030" if DARK else "#e7e7e7",
    "axis": "#474747" if DARK else "#c2c2c2",
    "surface": "#0e1117" if DARK else "#ffffff",
    "mid": "#383838" if DARK else "#efefef",
}
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def style(fig, height=380, unified=True):
    fig.update_layout(
        height=height,
        margin=dict(l=64, r=24, t=36, b=44),
        font=dict(family=FONT, color=C["ink2"], size=13),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=C["ink2"]), traceorder="normal"),
        hovermode="x unified" if unified else "closest",
        hoverlabel=dict(font=dict(family=FONT)),
        bargap=0.35,
    )
    fig.update_xaxes(showgrid=False, linecolor=C["axis"], zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=C["grid"], linecolor="rgba(0,0,0,0)", zeroline=False, automargin=True)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def money(x, cents=True):
    if x is None or pd.isna(x):
        return "n/a"
    return f"${x:,.2f}" if cents else f"${x:,.0f}"


def signed_money(x):
    return f"{'+' if x >= 0 else '-'}${abs(x):,.2f}"


def pct(x, signed=False, digits=1):
    if x is None or pd.isna(x):
        return "n/a"
    return f"{x:+.{digits}%}" if signed else f"{x:.{digits}%}"


# ---------------------------------------------------------------- data loading

@st.cache_resource
def _already_loaded():
    return set()


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def cached_bars(ticker, start, end):
    return massive.get_daily_bars(API_KEY, ticker, start, end)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_news(ticker, limit):
    return massive.get_news(API_KEY, ticker, limit)


def date_range():
    end = TODAY.date()
    start = end - timedelta(days=settings["lookback_days"])
    return str(start), str(end)


def load_closes(tickers):
    """Closing prices, one column per ticker. Returns (closes, list of problems)."""
    tickers = list(dict.fromkeys(tickers))
    start, end = date_range()
    loaded = _already_loaded()
    todo = [t for t in tickers if (t, start, end) not in loaded]
    bar = st.progress(0.0, text="Loading prices...") if todo else None
    cols, problems = {}, []
    for t in tickers:
        if bar is not None and (t, start, end) not in loaded:
            done = len(todo) - len([x for x in todo if (x, start, end) not in loaded])
            wait = massive.limiter.seconds_until_free()
            note = (
                f" The free plan allows 5 downloads a minute, so there's a pause of about {wait:.0f} seconds."
                if wait > 1
                else ""
            )
            bar.progress(done / len(todo), text=f"Loading {t} ({done + 1} of {len(todo)}).{note}")
        try:
            df = cached_bars(t, start, end)
            loaded.add((t, start, end))
            if len(df):
                cols[t] = df["close"]
            else:
                problems.append(f"No prices found for {t}. Check the ticker symbol.")
        except massive.MassiveError as e:
            problems.append(f"{t}: {e}")
            if e.status in (401, 429):
                break  # the same error would repeat for every ticker
    if bar is not None:
        bar.empty()
    closes = pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()
    return closes, list(dict.fromkeys(problems))


def holding_tickers():
    return list(dict.fromkeys(h["ticker"] for h in pf["holdings"]))


def open_tickers():
    out = []
    for h in pf["holdings"]:
        sold = h.get("sell_date") and pd.Timestamp(h["sell_date"]) <= TODAY
        if not sold and h["ticker"] not in out:
            out.append(h["ticker"])
    return out


def show_problems(problems):
    for p in problems:
        st.warning(p)


def tracked(closes):
    return an.track_portfolio(
        closes,
        pf["holdings"],
        settings["starting_cash"],
        settings["game_start"],
        BENCHMARK,
        settings["fee_per_trade"],
        TODAY,
    )


def prices_note(closes):
    if closes.empty:
        return
    last = closes.index.max()
    st.caption(
        f"Prices are end-of-day closes from Massive, latest {last:%b %d, %Y}. "
        "The free plan has no live prices, so numbers change once a day after the market closes."
    )


# ---------------------------------------------------------------- saving

def github_ready():
    return bool(secret("GITHUB_TOKEN") and secret("GITHUB_REPO") and secret("EDIT_PASSWORD"))


def save_to_github(content):
    """Write portfolio.json to the GitHub repo. Returns an error message, or None if it worked."""
    repo, branch = secret("GITHUB_REPO"), secret("GITHUB_BRANCH", "main")
    url = f"{GITHUB_API}/repos/{repo}/contents/portfolio.json"
    headers = {"Authorization": f"Bearer {secret('GITHUB_TOKEN')}", "Accept": "application/vnd.github+json"}
    try:
        current = requests.get(url, headers=headers, params={"ref": branch}, timeout=20)
        body = {
            "message": "Update portfolio from the tracker app",
            "content": base64.b64encode(content.encode()).decode(),
            "branch": branch,
        }
        if current.status_code == 200:
            body["sha"] = current.json()["sha"]
        elif current.status_code != 404:
            return f"GitHub said no when reading the file (code {current.status_code}). Check GITHUB_TOKEN and GITHUB_REPO."
        resp = requests.put(url, headers=headers, json=body, timeout=20)
        if resp.status_code not in (200, 201):
            return f"GitHub didn't save the file (code {resp.status_code}). The token needs 'Contents: read and write' on the repo."
    except requests.RequestException:
        return "Couldn't reach GitHub. Try again in a minute."
    return None


def update_portfolio(new_pf):
    st.session_state.pf = new_pf
    st.session_state.editor_version += 1


def has_unsaved_changes():
    return portfolio_json(pf) != st.session_state.saved_json


def save_panel():
    """Shown when the holdings or settings differ from the saved file."""
    if not has_unsaved_changes():
        return
    content = portfolio_json(pf)
    with st.container(border=True):
        st.markdown("**You have changes that aren't saved yet.** They'll be lost when you close this tab.")
        c1, c2 = st.columns([1, 1])
        with c1:
            if github_ready():
                with st.form("save_form", border=False):
                    pw = st.text_input("Edit password", type="password")
                    if st.form_submit_button("Save for everyone", type="primary"):
                        if not hmac.compare_digest(str(pw), str(secret("EDIT_PASSWORD"))):
                            st.error("That password isn't right.")
                        else:
                            err = save_to_github(content)
                            if err:
                                st.error(err)
                            else:
                                try:
                                    PORTFOLIO_FILE.write_text(content)
                                except OSError:
                                    pass
                                st.session_state.saved_json = content
                                st.success("Saved. Everyone will see the update in about a minute.")
            else:
                st.caption(
                    "To keep them: download the file, then upload it to your GitHub repo, "
                    "replacing the old portfolio.json. (The README shows how to turn on a Save button instead.)"
                )
        with c2:
            st.download_button("Download portfolio.json", content, "portfolio.json", "application/json")
            if st.button("Undo my changes"):
                update_portfolio(json.loads(st.session_state.saved_json))
                st.rerun()


# ---------------------------------------------------------------- page: Portfolio

def page_portfolio():
    if not pf["holdings"]:
        st.info("No holdings yet. Open the Holdings page to add your first trade.")
        return
    closes, problems = load_closes(holding_tickers() + [BENCHMARK])
    show_problems(problems)
    if closes.empty:
        return
    r = tracked(closes)

    left = an.trading_days_left(TODAY, settings["game_end"])
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Portfolio value",
        money(r["total_now"]),
        f"{pct(r['my_ret'], signed=True, digits=2)} since the start",
        help="Your stocks at their latest closing prices, plus leftover cash.",
    )
    if r["bench_ret"] is not None:
        diff = r["my_ret"] - r["bench_ret"]
        k2.metric(
            f"Compared with {BENCHMARK}",
            f"{'Ahead' if diff >= 0 else 'Behind'} by {abs(diff):.2%}",
            f"{BENCHMARK} is {pct(r['bench_ret'], signed=True, digits=2)}",
            delta_color="off", delta_arrow="off",
            help=f"What the same starting cash would have made if it all went into {BENCHMARK} on day one.",
        )
    k3.metric(
        "Cash left",
        money(r["cash_now"]),
        f"{r['cash_now'] / r['total_now']:.0%} of the portfolio",
        delta_color="off", delta_arrow="off",
        help=f"Starting cash minus what you've spent, including {money(settings['fee_per_trade'])} per trade.",
    )
    k4.metric(
        "Trading days left",
        f"{left}",
        f"ends {pd.Timestamp(settings['game_end']):%b %d, %Y}",
        delta_color="off", delta_arrow="off",
    )
    prices_note(closes)
    if r["missing"]:
        st.warning(f"No price data for {', '.join(r['missing'])}, so it's counted at the price you paid.")

    st.subheader(f"Portfolio vs {BENCHMARK}")
    few = len(r["total"]) < 15
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=r["total"].index, y=r["total"], name="My portfolio", mode="lines+markers" if few else "lines",
            line=dict(color=C["blue"], width=2), marker=dict(size=8),
            hovertemplate="$%{y:,.0f}<extra>My portfolio</extra>",
        )
    )
    if r["bench"] is not None:
        fig.add_trace(
            go.Scatter(
                x=r["bench"].index, y=r["bench"], name=f"{BENCHMARK} (same starting cash)",
                mode="lines+markers" if few else "lines",
                line=dict(color=C["orange"], width=2), marker=dict(size=8),
                hovertemplate="$%{y:,.0f}<extra>" + BENCHMARK + "</extra>",
            )
        )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_xaxes(tickformat="%b %d", dtick=86400000 if few else None)
    show(style(fig, 360))
    if few:
        st.caption("This chart gets one new point per trading day, so it fills in as the game goes on.")

    st.subheader("Holdings")
    s = r["summary"].copy()
    table = pd.DataFrame(
        {
            "Stock": s["ticker"],
            "Status": s["status"],
            "Shares": s["shares"],
            "Buy price": s["buy_price"],
            "Bought": pd.to_datetime(s["buy_date"]).dt.date,
            "Latest close": s["last_close"],
            "Value": s["market_value"],
            "Gain or loss": s["gain"],
            "Gain %": s["gain_pct"] * 100,
            "% of portfolio": s["weight"] * 100,
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Shares": st.column_config.NumberColumn(format="%g"),
            "Buy price": st.column_config.NumberColumn(format="dollar"),
            "Latest close": st.column_config.NumberColumn(format="dollar"),
            "Value": st.column_config.NumberColumn(format="dollar"),
            "Gain or loss": st.column_config.NumberColumn(format="dollar"),
            "Gain %": st.column_config.NumberColumn(format="%+.2f%%"),
            "% of portfolio": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
        },
    )

    pos = an.positions_by_ticker(s)
    if pos.empty:
        return
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Where the money is")
        alloc = pd.concat([pos["weight"], pd.Series({"Cash": r["cash_now"] / r["total_now"]})]).sort_values()
        fig = go.Figure(
            go.Bar(
                x=alloc.values, y=alloc.index, orientation="h",
                marker=dict(color=[C["neutral"] if n == "Cash" else C["blue"] for n in alloc.index], cornerradius=4),
                text=[f"{v:.0%}" for v in alloc.values], textposition="outside", textfont=dict(color=C["ink"]),
                cliponaxis=False,
                hovertemplate="%{y}: %{x:.1%} of the portfolio<extra></extra>",
            )
        )
        fig.update_xaxes(tickformat=".0%", range=[0, max(alloc.max() * 1.18, 0.1)], showgrid=True, gridcolor=C["grid"])
        fig.update_yaxes(showgrid=False, tickfont=dict(color=C["ink"]))
        show(style(fig, 60 + 38 * len(alloc), unified=False))
    with c2:
        st.subheader("Gain or loss by stock")
        g = pos["gain"].sort_values()
        fig = go.Figure(
            go.Bar(
                x=g.values, y=g.index, orientation="h",
                marker=dict(color=[C["blue"] if v >= 0 else C["red"] for v in g.values], cornerradius=4),
                text=[signed_money(v) for v in g.values], textposition="outside", textfont=dict(color=C["ink"]),
                cliponaxis=False,
                customdata=pos.loc[g.index, "gain_pct"],
                hovertemplate="%{y}: %{text} (%{customdata:+.2%})<extra></extra>",
            )
        )
        span = max(abs(g.min()), abs(g.max()), 1) * 1.45
        fig.update_xaxes(tickprefix="$", tickformat=",.0f", range=[-span, span], showgrid=True, gridcolor=C["grid"],
                         zeroline=True, zerolinecolor=C["axis"], zerolinewidth=1)
        fig.update_yaxes(showgrid=False, tickfont=dict(color=C["ink"]))
        show(style(fig, 60 + 38 * max(len(g), 2), unified=False))
        st.caption("Blue bars are gains and red bars are losses, measured from the price you paid.")


# ---------------------------------------------------------------- page: Holdings

EDITOR_COLUMNS = ["ticker", "shares", "buy_price", "buy_date", "sell_price", "sell_date", "watch_price"]


def holdings_frame():
    df = pd.DataFrame(pf["holdings"], columns=EDITOR_COLUMNS)
    df["ticker"] = df["ticker"].astype("object")
    for col in ("shares", "buy_price", "sell_price", "watch_price"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col in ("buy_date", "sell_date"):
        df[col] = pd.to_datetime(df[col], errors="coerce").dt.date
    return df


def page_holdings():
    st.subheader("Add a holding")
    st.caption("Enter a trade the same way it appears in the game. The game needs at least 10 shares per buy.")
    with st.form("add_holding", clear_on_submit=True):
        c1, c2, c3, c4, c5 = st.columns(5)
        ticker = c1.text_input("Ticker", placeholder="MSFT")
        shares = c2.number_input("Shares", min_value=0.0, step=1.0, value=None, placeholder="17")
        price = c3.number_input("Price paid per share", min_value=0.0, step=0.01, value=None, placeholder="435.00")
        bought = c4.date_input("Date bought", value=TODAY.date(), format="MM/DD/YYYY")
        watch = c5.number_input(
            "Sell-check price (optional)", min_value=0.0, step=0.01, value=None,
            help="A price where you'd stop and reconsider the stock. The Risk page warns you when it gets close.",
        )
        if st.form_submit_button("Add holding", type="primary"):
            new, problems = an.clean_holdings(
                [{"ticker": ticker, "shares": shares, "buy_price": price, "buy_date": bought, "watch_price": watch}]
            )
            if not str(ticker or "").strip():
                st.error("Type a ticker symbol, like MSFT.")
            elif problems:
                st.error(problems[0].split(": ", 1)[-1].capitalize())
            else:
                update_portfolio({**pf, "holdings": pf["holdings"] + new})
                st.rerun()

    st.subheader("Your holdings")
    st.caption(
        "Click a cell to fix it. To record a sale, fill in the sell price and sell date on that row. "
        "To delete a row, tick its box on the left and press the trash icon. Then press Apply changes."
    )
    with st.form("edit_holdings"):
        edited = st.data_editor(
            holdings_frame(),
            key=f"editor_{st.session_state.editor_version}",
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            column_config={
                "ticker": st.column_config.TextColumn("Ticker", required=True),
                "shares": st.column_config.NumberColumn("Shares", min_value=0.0, format="%g", required=True),
                "buy_price": st.column_config.NumberColumn("Buy price", min_value=0.0, format="dollar", required=True),
                "buy_date": st.column_config.DateColumn("Date bought", format="MM/DD/YYYY", required=True),
                "sell_price": st.column_config.NumberColumn("Sell price", min_value=0.0, format="dollar"),
                "sell_date": st.column_config.DateColumn("Date sold", format="MM/DD/YYYY"),
                "watch_price": st.column_config.NumberColumn("Sell-check price", min_value=0.0, format="dollar"),
            },
        )
        if st.form_submit_button("Apply changes"):
            new, problems = an.clean_holdings(edited.to_dict("records"))
            if problems:
                for p in problems:
                    st.error(p)
            else:
                update_portfolio({**pf, "holdings": new})
                st.rerun()

    with st.expander("Game settings and watchlist"):
        with st.form("settings_form"):
            c1, c2, c3 = st.columns(3)
            cash = c1.number_input("Starting cash", min_value=0.0, value=float(settings["starting_cash"]), step=1000.0)
            fee = c2.number_input(
                "Fee per trade", min_value=0.0, value=float(settings["fee_per_trade"]), step=1.0,
                help="The Stock Market Game charges about $5 for each buy or sell. Set to 0 to ignore fees.",
            )
            bench = c3.text_input("Benchmark", value=BENCHMARK, help="SPY tracks the S&P 500.")
            c4, c5 = st.columns(2)
            g_start = c4.date_input("First day of trading", value=pd.Timestamp(settings["game_start"]).date(), format="MM/DD/YYYY")
            g_end = c5.date_input("Last day of the game", value=pd.Timestamp(settings["game_end"]).date(), format="MM/DD/YYYY")
            watch_text = st.text_area(
                "Watchlist (tickers separated by commas)", value=", ".join(pf["watchlist"]),
                help="The stocks the Screener ranks. Each new ticker is one more download.",
            )
            if st.form_submit_button("Apply settings"):
                wl = [t.strip().upper() for t in watch_text.replace("\n", ",").split(",") if t.strip()]
                if g_end <= g_start:
                    st.error("The last day has to be after the first day.")
                elif not bench.strip():
                    st.error("Add a benchmark ticker, like SPY.")
                else:
                    update_portfolio(
                        {
                            "settings": {
                                **settings,
                                "starting_cash": float(cash),
                                "fee_per_trade": float(fee),
                                "benchmark": bench.strip().upper(),
                                "game_start": str(g_start),
                                "game_end": str(g_end),
                            },
                            "watchlist": list(dict.fromkeys(wl)),
                            "holdings": pf["holdings"],
                        }
                    )
                    st.rerun()


# ---------------------------------------------------------------- page: Screener

WEIGHT_LABELS = {
    "ret_3m": "3-month return (momentum)",
    "return_per_risk": "Return per unit of risk (steady gains)",
    "ret_1m": "1-month return (very recent momentum)",
    "low_volatility": "Low volatility (calmer stocks)",
    "trend": "Above its 200-day average (uptrend)",
}


def stats_table(df, with_score):
    out = pd.DataFrame(index=df.index)
    if with_score:
        out["Rank"] = range(1, len(df) + 1)
    out["Stock"] = df.index
    if with_score:
        out["Score"] = df["score"]
        out["Owned"] = ["Yes" if t in open_tickers() else "" for t in df.index]
    out["Latest close"] = df["last_close"]
    out["1 month"] = df["ret_1m"] * 100
    out["3 months"] = df["ret_3m"] * 100
    out["6 months"] = df["ret_6m"] * 100
    out["Volatility"] = df["volatility"] * 100
    out["Return per risk"] = df["return_per_risk"]
    out["Above 200-day avg"] = df["above_sma200"].map({True: "Yes", False: "No"}).fillna("n/a")
    out["RSI"] = df["rsi14"]
    out["Worst drop"] = df["max_drawdown"] * 100
    config = {
        "Score": st.column_config.NumberColumn(format="%.2f", help="Lower is better."),
        "Latest close": st.column_config.NumberColumn(format="dollar"),
        "1 month": st.column_config.NumberColumn(format="%+.1f%%"),
        "3 months": st.column_config.NumberColumn(format="%+.1f%%"),
        "6 months": st.column_config.NumberColumn(format="%+.1f%%"),
        "Volatility": st.column_config.NumberColumn(format="%.1f%%", help="How much the price jumps around, per year."),
        "Return per risk": st.column_config.NumberColumn(format="%.2f"),
        "RSI": st.column_config.NumberColumn(format="%.0f", help="Above 70 is 'overbought', below 30 is 'oversold'."),
        "Worst drop": st.column_config.NumberColumn(format="%.1f%%", help="Biggest fall from a peak in the period."),
    }
    st.dataframe(out, hide_index=True, width="stretch", column_config=config)


def page_screener():
    if not pf["watchlist"]:
        st.info("Your watchlist is empty. Add tickers under Holdings > Game settings and watchlist.")
        return
    closes, problems = load_closes(pf["watchlist"] + [BENCHMARK])
    show_problems(problems)
    if closes.empty:
        return
    stats = an.compute_stats(closes)

    st.subheader("Ranked watchlist")
    st.caption(
        "Each stock is ranked on five measures, and the score is a weighted average of those ranks. "
        "**A lower score is stronger.** This is a starting point for research, not a buy list."
    )
    with st.expander("Change what the score cares about"):
        weights = {}
        cols = st.columns(2)
        for i, (k, label) in enumerate(WEIGHT_LABELS.items()):
            weights[k] = cols[i % 2].slider(label, 0.0, 1.0, float(an.DEFAULT_WEIGHTS[k]), 0.05, key=f"w_{k}")
        penalty = cols[1].slider("Penalty when RSI is above 70 (overbought)", 0.0, 3.0, an.DEFAULT_OVERBOUGHT_PENALTY, 0.5)
        if sum(weights.values()) == 0:
            st.warning("All the weights are 0, so every stock ties. Raise at least one.")
    ranked = an.rank_watchlist(stats, BENCHMARK, weights, penalty)
    stats_table(ranked, with_score=True)
    if BENCHMARK in stats.index:
        st.markdown(f"**{BENCHMARK} for comparison**")
        stats_table(stats.loc[[BENCHMARK]], with_score=False)
    prices_note(closes)

    st.subheader("Risk vs 3-month return")
    plot = stats.dropna(subset=["volatility", "ret_3m"])
    fig = go.Figure(
        go.Scatter(
            x=plot["volatility"], y=plot["ret_3m"], mode="markers+text", text=plot.index,
            textposition="top center", textfont=dict(color=C["ink"], size=12),
            marker=dict(size=11, color=C["blue"], line=dict(color=C["surface"], width=2)),
            hovertemplate="%{text}<br>Volatility %{x:.1%}<br>3-month return %{y:+.1%}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line=dict(color=C["axis"], width=1))
    fig.update_xaxes(title="Volatility (risk) per year", tickformat=".0%", showgrid=True, gridcolor=C["grid"])
    fig.update_yaxes(title="3-month return", tickformat="+.0%")
    show(style(fig, 420, unified=False))
    st.caption("Up and to the left is the good corner: more return for less risk.")

    with st.expander("What the measures mean"):
        st.markdown(
            """
- **1, 3 and 6 month return**: the price change over about 21, 63 and 126 trading days. This is **momentum**.
- **Volatility**: how much daily returns jump around, scaled up to a year. Higher means riskier.
- **Return per risk**: the 6-month return divided by volatility. It rewards steady gains over wild ones.
- **Above 200-day average**: a price above its 200-day average is a common sign of an uptrend.
- **RSI (14)**: from 0 to 100. Above 70 is often read as "overbought", below 30 as "oversold".
- **Worst drop**: the biggest fall from a peak to a later low in the period (max drawdown).
"""
        )


# ---------------------------------------------------------------- page: Charts

def page_charts():
    options = list(dict.fromkeys(open_tickers() + holding_tickers() + pf["watchlist"] + [BENCHMARK]))
    c1, c2 = st.columns([1, 2])
    ticker = c1.selectbox("Stock", options)
    period = c2.segmented_control("Period", ["3 months", "6 months", "1 year", "All"], default="6 months")
    closes, problems = load_closes([ticker])
    show_problems(problems)
    if closes.empty:
        return
    c = closes[ticker].dropna()
    sma50, sma200, r = c.rolling(50).mean(), c.rolling(200).mean(), an.rsi(c)
    days = {"3 months": 92, "6 months": 183, "1 year": 365}.get(period)
    if days:
        cut = c.index.max() - pd.Timedelta(days=days)
        c, sma50, sma200, r = c[c.index >= cut], sma50[sma50.index >= cut], sma200[sma200.index >= cut], r[r.index >= cut]

    last_rsi = r.iloc[-1]
    change = c.iloc[-1] / c.iloc[0] - 1
    k1, k2, k3 = st.columns(3)
    k1.metric("Latest close", money(c.iloc[-1]), f"{pct(change, signed=True)} over this period")
    k2.metric(
        "Trend",
        "n/a" if pd.isna(sma200.iloc[-1]) else ("Uptrend" if c.iloc[-1] > sma200.iloc[-1] else "Downtrend"),
        "price vs its 200-day average", delta_color="off", delta_arrow="off",
    )
    k3.metric(
        "RSI (14)", f"{last_rsi:.0f}",
        "overbought" if last_rsi > 70 else ("oversold" if last_rsi < 30 else "in the normal range"), delta_color="off", delta_arrow="off",
    )

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.06)
    for series, name, color in ((c, "Close", C["blue"]), (sma50, "50-day average", C["orange"]), (sma200, "200-day average", C["aqua"])):
        fig.add_trace(
            go.Scatter(x=series.index, y=series, name=name, mode="lines", line=dict(color=color, width=2),
                       hovertemplate="$%{y:,.2f}<extra>" + name + "</extra>"),
            row=1, col=1,
        )
    fig.add_trace(
        go.Scatter(x=r.index, y=r, name="RSI", mode="lines", line=dict(color=C["blue"], width=2),
                   showlegend=False, hovertemplate="%{y:.0f}<extra>RSI</extra>"),
        row=2, col=1,
    )
    for level, label in ((70, "70 overbought"), (30, "30 oversold")):
        fig.add_hline(y=level, row=2, col=1, line=dict(color=C["axis"], width=1, dash="dash"),
                      annotation_text=label, annotation_position="top left",
                      annotation_font=dict(color=C["ink2"], size=11))
    fig.update_yaxes(tickprefix="$", row=1, col=1)
    fig.update_yaxes(range=[0, 100], tickvals=[0, 30, 70, 100], title="RSI", row=2, col=1)
    show(style(fig, 560))
    prices_note(closes)

    mine = [h for h in pf["holdings"] if h["ticker"] == ticker and not h.get("sell_date")]
    if mine:
        notes = [f"{h['shares']:g} shares bought at {money(h['buy_price'])}" for h in mine]
        watch = [h["watch_price"] for h in mine if h.get("watch_price")]
        extra = f" Your sell-check price is {money(max(watch))}." if watch else ""
        st.info(f"You own {ticker}: {'; '.join(notes)}.{extra}")
    with st.expander("Show the numbers"):
        st.dataframe(
            pd.DataFrame({"Close": c, "50-day average": sma50, "200-day average": sma200, "RSI": r}).sort_index(ascending=False).round(2),
            width="stretch",
        )


# ---------------------------------------------------------------- page: Risk

LEVEL_ICON = {"Lower": "🟢 Lower", "Medium": "🟡 Medium", "Higher": "🔴 Higher", "Unknown": "⚪ Unknown"}


def page_risk():
    if not open_tickers():
        st.info("No open holdings yet. Add one on the Holdings page.")
        return
    closes, problems = load_closes(holding_tickers() + [BENCHMARK])
    show_problems(problems)
    if closes.empty:
        return
    r = tracked(closes)
    pos = an.positions_by_ticker(r["summary"])
    if pos.empty:
        st.info("No open holdings yet.")
        return
    stats = an.compute_stats(closes)
    risk = an.risk_table(closes, pos, stats, BENCHMARK)
    port_vol = an.portfolio_volatility(closes, pos)
    bench_vol = float(stats.loc[BENCHMARK, "volatility"]) if BENCHMARK in stats.index else np.nan
    biggest = pos["weight"].idxmax()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Portfolio risk level", an.risk_level(port_vol),
        f"volatility {pct(port_vol)} a year", delta_color="off", delta_arrow="off",
        help="Based on how much your current mix would have jumped around over the past year. Cash counts as zero risk.",
    )
    k2.metric(f"{BENCHMARK} volatility", pct(bench_vol), "for comparison", delta_color="off", delta_arrow="off")
    k3.metric("Biggest position", biggest, f"{pos.loc[biggest, 'weight']:.0%} of the portfolio", delta_color="off", delta_arrow="off")
    k4.metric("Cash cushion", f"{r['cash_now'] / r['total_now']:.0%}", money(r["cash_now"], cents=False), delta_color="off", delta_arrow="off")

    flagged = risk[risk["flags"] != "None"]
    if flagged.empty:
        st.success("✓ No warning flags on your holdings right now.")
    else:
        st.subheader("Things to look at")
        for t, row in flagged.iterrows():
            st.warning(f"**{t}**: {row['flags']}", icon="⚠️")

    st.subheader("Risk check for each holding")
    table = pd.DataFrame(
        {
            "Stock": risk.index,
            "Risk level": risk["risk_level"].map(LEVEL_ICON),
            "% of portfolio": risk["weight"] * 100,
            "Volatility": risk["volatility"] * 100,
            "Beta": risk["beta"],
            "Worst drop": risk["max_drawdown"] * 100,
            "RSI": risk["rsi14"],
            "Above 200-day avg": risk["above_sma200"].map({True: "Yes", False: "No"}).fillna("n/a"),
            "Sell-check price": risk["watch_price"],
            "Room above it": risk["room_to_watch"] * 100,
            "Flags": risk["flags"],
        }
    )
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "% of portfolio": st.column_config.NumberColumn(format="%.1f%%"),
            "Volatility": st.column_config.NumberColumn(format="%.1f%%"),
            "Beta": st.column_config.NumberColumn(format="%.2f", help=f"How much it tends to move when {BENCHMARK} moves 1%. Above 1 swings more than the market."),
            "Worst drop": st.column_config.NumberColumn(format="%.1f%%"),
            "RSI": st.column_config.NumberColumn(format="%.0f"),
            "Sell-check price": st.column_config.NumberColumn(format="dollar"),
            "Room above it": st.column_config.NumberColumn(format="%+.1f%%", help="How far the latest close is above your sell-check price."),
        },
    )
    st.caption(
        f"Risk level comes from yearly volatility: under {an.LOWER_RISK_BELOW:.0%} is lower, "
        f"up to {an.HIGHER_RISK_ABOVE:.0%} is medium, above that is higher. "
        "These are rules of thumb based on past prices. They can't see news or predict what happens next."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("How bumpy each stock is")
        v = risk["volatility"].dropna().sort_values()
        fig = go.Figure(
            go.Bar(
                x=v.values, y=v.index, orientation="h", marker=dict(color=C["blue"], cornerradius=4),
                text=[f"{x:.0%}" for x in v.values], textposition="outside", textfont=dict(color=C["ink"]),
                cliponaxis=False, hovertemplate="%{y}: volatility %{x:.1%} a year<extra></extra>",
            )
        )
        if not np.isnan(bench_vol):
            fig.add_vline(x=bench_vol, line=dict(color=C["ink2"], width=1, dash="dash"),
                          annotation_text=f"{BENCHMARK} {bench_vol:.0%}", annotation_position="top",
                          annotation_font=dict(color=C["ink2"], size=11))
        fig.update_xaxes(tickformat=".0%", range=[0, max(v.max(), bench_vol if not np.isnan(bench_vol) else 0) * 1.2],
                         showgrid=True, gridcolor=C["grid"])
        fig.update_yaxes(showgrid=False, tickfont=dict(color=C["ink"]))
        show(style(fig, 80 + 38 * max(len(v), 2), unified=False))
    with c2:
        st.subheader("Which stocks move together")
        corr = an.correlation(closes, list(pos.index))
        if corr.empty:
            st.caption("Needs at least two holdings.")
        else:
            fig = go.Figure(
                go.Heatmap(
                    z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, xgap=2, ygap=2,
                    colorscale=[[0, C["red"]], [0.5, C["mid"]], [1, C["blue"]]],
                    text=corr.round(2).values, texttemplate="%{text}", textfont=dict(color=C["ink"], size=12),
                    colorbar=dict(thickness=10, tickvals=[-1, 0, 1], ticktext=["-1 opposite", "0 unrelated", "1 together"]),
                    hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>",
                )
            )
            fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=C["ink"]))
            fig.update_xaxes(tickfont=dict(color=C["ink"]))
            show(style(fig, 80 + 44 * len(corr), unified=False))
            st.caption("Near 1 means two stocks rise and fall together, so owning both is less diversified than it looks.")
    prices_note(closes)


# ---------------------------------------------------------------- page: Check a stock

def page_check():
    st.subheader("Check a stock before you buy")
    st.caption("Type any ticker to see how risky it is and how it would fit your portfolio. Nothing is bought or saved.")
    suggestions = [t for t in dict.fromkeys(pf["watchlist"]) if t not in open_tickers()]
    with st.form("check_form", border=False):
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        typed = c1.text_input("Ticker", key="check_input", placeholder="MSFT")
        go_btn = c2.form_submit_button("Check it", type="primary", width="stretch")
    if suggestions:
        def _picked():
            if st.session_state.get("check_pick"):
                st.session_state.check_ticker = st.session_state.check_pick
                st.session_state.check_input = st.session_state.check_pick
        st.pills("Or pick one from your watchlist you don't own", suggestions, key="check_pick", on_change=_picked)
    if go_btn:
        st.session_state.check_ticker = typed.strip().upper()
    ticker = st.session_state.get("check_ticker", "")
    if not ticker:
        st.info("Type a ticker above and press Check it.")
        return

    closes, problems = load_closes([ticker, BENCHMARK] + holding_tickers())
    show_problems(problems)
    a = an.assess_stock(closes, ticker, BENCHMARK) if not closes.empty else None
    if a is None:
        st.error(f"No prices found for {ticker}. Check the spelling of the ticker.")
        return

    st.markdown(f"### {ticker}")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Risk level", LEVEL_ICON[a["risk_level"]], f"volatility {pct(a['volatility'])} a year", delta_color="off", delta_arrow="off",
              help=f"Under {an.LOWER_RISK_BELOW:.0%} volatility is lower, up to {an.HIGHER_RISK_ABOVE:.0%} is medium, above that is higher.")
    k2.metric(f"Compared with {BENCHMARK}", "n/a" if pd.isna(a["bench_volatility"]) or not a["bench_volatility"] else f"{a['volatility'] / a['bench_volatility']:.1f}× as bumpy",
              f"{BENCHMARK} volatility {pct(a['bench_volatility'])}", delta_color="off", delta_arrow="off")
    k3.metric("Beta", "n/a" if pd.isna(a["beta"]) else f"{a['beta']:.2f}", f"moves this much when {BENCHMARK} moves 1", delta_color="off", delta_arrow="off",
              help="1 means it moves with the market. Above 1 swings more, below 1 swings less.")
    k4.metric("Worst drop this past year", pct(a["max_drawdown"]), "from a peak to a later low", delta_color="off", delta_arrow="off")

    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Latest close", money(a["last_close"]))
    k6.metric("3-month return", pct(a["ret_3m"], signed=True), f"1 month {pct(a['ret_1m'], signed=True)}", delta_color="off", delta_arrow="off")
    k7.metric("Trend", "n/a" if a["above_sma200"] is None else ("Uptrend" if a["above_sma200"] else "Downtrend"),
              "price vs its 200-day average", delta_color="off", delta_arrow="off")
    k8.metric("RSI (14)", f"{a['rsi14']:.0f}", "overbought" if a["rsi14"] > 70 else ("oversold" if a["rsi14"] < 30 else "normal range"),
              delta_color="off", delta_arrow="off")

    if a["flags"]:
        for f in a["flags"]:
            st.warning(f, icon="⚠️")
    else:
        st.success("✓ No warning flags for this stock right now.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**{ticker} vs {BENCHMARK} over the past year**")
        idx = closes[[c for c in dict.fromkeys([ticker, BENCHMARK])]].dropna()
        idx = idx[idx.index >= idx.index.max() - pd.Timedelta(days=365)]
        idx = idx / idx.iloc[0] * 100
        fig = go.Figure()
        for col, color in ((ticker, C["blue"]), (BENCHMARK, C["orange"])):
            if col in idx:
                fig.add_trace(go.Scatter(x=idx.index, y=idx[col], name=col, mode="lines", line=dict(color=color, width=2),
                                         hovertemplate="%{y:.1f}<extra>" + col + "</extra>"))
        fig.add_hline(y=100, line=dict(color=C["axis"], width=1))
        fig.update_yaxes(title="Value of $100 invested a year ago")
        show(style(fig, 340))
    with c2:
        st.markdown("**How it moves with what you own**")
        mine = [t for t in open_tickers() if t in closes.columns and t != ticker]
        if not mine:
            st.caption("Add holdings to see this.")
        else:
            corr = closes[[ticker] + mine].pct_change(fill_method=None).corr()[ticker].drop(ticker).sort_values()
            fig = go.Figure(go.Bar(
                x=corr.values, y=corr.index, orientation="h", marker=dict(color=C["blue"], cornerradius=4),
                text=[f"{v:.2f}" for v in corr.values], textposition="outside", textfont=dict(color=C["ink"]), cliponaxis=False,
                hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
            fig.update_xaxes(range=[-1.15, 1.15], tickvals=[-1, 0, 1], ticktext=["-1 opposite", "0 unrelated", "1 together"],
                             showgrid=True, gridcolor=C["grid"], zeroline=True, zerolinecolor=C["axis"])
            fig.update_yaxes(showgrid=False, tickfont=dict(color=C["ink"]))
            show(style(fig, 80 + 38 * max(len(corr), 2), unified=False))
            st.caption("Near 1 means it rises and falls with that holding, so it adds less variety to your portfolio.")

    st.subheader("What if I bought it?")
    if not pf["holdings"]:
        st.caption("Add your holdings first to compare.")
        return
    r = tracked(closes)
    pos = an.positions_by_ticker(r["summary"])
    c1, c2 = st.columns(2)
    shares = c1.number_input("Shares", min_value=1, value=10, step=1, key=f"wi_shares_{ticker}")
    price = c2.number_input("Price per share", min_value=0.01, value=float(round(a["last_close"], 2)), step=0.01, key=f"wi_price_{ticker}",
                            help="Starts at the latest close. Change it to the price you see in the game.")
    w = an.what_if_buy(closes, pos, r["total_now"], r["cash_now"], ticker, shares, price, settings["fee_per_trade"])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cost", money(w["cost"]), f"includes {money(settings['fee_per_trade'])} fee", delta_color="off", delta_arrow="off")
    m2.metric("Cash left after", money(w["cash_after"]), f"from {money(r['cash_now'])}", delta_color="off", delta_arrow="off")
    m3.metric(f"{ticker} share of portfolio", pct(w["weight_after"]))
    change = w["vol_after"] - w["vol_before"] if not (pd.isna(w["vol_after"]) or pd.isna(w["vol_before"])) else np.nan
    m4.metric("Portfolio volatility after", pct(w["vol_after"]),
              "n/a" if pd.isna(change) else f"{change * 100:+.1f} points ({'riskier' if change > 0.0005 else 'calmer' if change < -0.0005 else 'about the same'})",
              delta_color="inverse" if not pd.isna(change) and abs(change) > 0.0005 else "off", delta_arrow="auto",
              help="How much your whole portfolio would jump around per year after this buy. Cash counts as zero risk.")
    if shares < 10:
        st.warning("The game needs at least 10 shares per buy.", icon="⚠️")
    if w["cash_after"] < 0:
        st.error(f"That's {money(-w['cash_after'])} more than your cash.")
    if w["weight_after"] > an.BIG_POSITION and ticker != BENCHMARK:
        st.warning(f"This would make {ticker} over {an.BIG_POSITION:.0%} of your portfolio.", icon="⚠️")
    st.caption(f"Based on past prices only. It can't see news or predict what {ticker} does next.")

    with st.expander("I bought it in the game. Add it to my holdings"):
        if st.button(f"Add {shares:g} shares of {ticker} at {money(price)}", disabled=shares < 1):
            new, probs = an.clean_holdings([{"ticker": ticker, "shares": shares, "buy_price": price, "buy_date": TODAY.date()}])
            if probs:
                st.error(probs[0])
            else:
                update_portfolio({**pf, "holdings": pf["holdings"] + new})
                st.rerun()


# ---------------------------------------------------------------- page: News

SENTIMENT = {
    "positive": ("▲ Positive", "blue"),
    "negative": ("▼ Negative", "red"),
    "neutral": ("● Neutral", "neutral"),
    "n/a": ("○ No label", "neutral"),
}


def page_news():
    options = list(dict.fromkeys(open_tickers() + pf["watchlist"] + [BENCHMARK]))
    default = open_tickers() or options[:3]
    c1, c2 = st.columns([3, 1])
    chosen = c1.multiselect("Stocks", options, default=default)
    count = c2.selectbox("Articles per stock", [5, 10, 20], index=0)
    if not chosen:
        st.info("Pick at least one stock.")
        return

    news, problems = {}, []
    bar = st.progress(0.0, text="Loading news...")
    for i, t in enumerate(chosen):
        bar.progress(i / len(chosen), text=f"Loading news for {t} ({i + 1} of {len(chosen)})...")
        try:
            news[t] = cached_news(t, count)
        except massive.MassiveError as e:
            problems.append(f"{t}: {e}")
            if e.status in (401, 403, 429):
                break
    bar.empty()
    show_problems(list(dict.fromkeys(problems)))
    news = {t: a for t, a in news.items() if a}
    if not news:
        st.info("No articles found.")
        return

    st.subheader("Headline mood")
    order = ["positive", "neutral", "negative", "n/a"]
    counts = pd.DataFrame({t: pd.Series([a["sentiment"] if a["sentiment"] in order else "n/a" for a in arts]).value_counts() for t, arts in news.items()}).T
    counts = counts.reindex(columns=order).fillna(0).astype(int)
    fig = go.Figure()
    for key in order:
        if counts[key].sum() == 0:
            continue
        label, color = SENTIMENT[key]
        fig.add_trace(
            go.Bar(
                y=counts.index, x=counts[key], name=label, orientation="h",
                marker=dict(color=C["mid"] if key == "n/a" else C[color], line=dict(color=C["surface"], width=2)),
                text=[v if v else "" for v in counts[key]], textposition="inside", insidetextanchor="middle",
                hovertemplate="%{y}: %{x} " + key + "<extra></extra>",
            )
        )
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Articles", dtick=max(1, count // 5), showgrid=True, gridcolor=C["grid"])
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=C["ink"]))
    show(style(fig, 110 + 38 * len(counts), unified=False))
    st.caption(
        "Massive labels each article positive, negative or neutral for that company. "
        "A model writes the labels, so treat them as a quick read of the headlines, not a verdict."
    )

    tabs = st.tabs(list(news.keys()))
    for tab, (t, arts) in zip(tabs, news.items()):
        with tab:
            for a in arts:
                label, _ = SENTIMENT.get(a["sentiment"], SENTIMENT["n/a"])
                title = a["title"].replace("[", "(").replace("]", ")")
                link = a["url"] if a["url"].startswith(("http://", "https://")) else ""
                st.markdown(f"**[{title}]({link})**" if link else f"**{title}**")
                st.caption(" · ".join(x for x in (label, a["date"], a["publisher"]) if x))
                if a["reason"]:
                    st.write(a["reason"])
                st.divider()


# ---------------------------------------------------------------- layout

st.title("Investment Game Tracker")
st.caption(
    f"Stock Market Game, {pd.Timestamp(settings['game_start']):%b %d, %Y} to "
    f"{pd.Timestamp(settings['game_end']):%b %d, %Y}. Play money only. Nothing here is investment advice."
)

if not API_KEY:
    st.error("The Massive API key is missing, so prices can't load yet.")
    st.markdown(
        "On Streamlit, open your app's **Settings > Secrets**, paste the line below with your own key, and save:\n\n"
        '```\nMASSIVE_API_KEY = "paste-your-key-here"\n```'
    )
    st.stop()

nav_col, refresh_col = st.columns([5, 1], vertical_alignment="center")
with nav_col:
    page = st.segmented_control("Page", PAGES, default="Portfolio", label_visibility="collapsed", key="page") or "Portfolio"
with refresh_col:
    if st.button("Refresh prices", help="Prices are saved for 3 hours. This downloads them again."):
        st.cache_data.clear()
        _already_loaded().clear()
        st.rerun()

save_panel()

{
    "Portfolio": page_portfolio,
    "Holdings": page_holdings,
    "Screener": page_screener,
    "Charts": page_charts,
    "Risk": page_risk,
    "Check a stock": page_check,
    "News": page_news,
}[page]()
