"""Talking to Massive (https://api.massive.com).

Same requests as the Colab notebook, with one change: instead of pausing 12.5
seconds before every request, it lets up to 5 requests through right away and
only waits when the free plan's 5-per-minute limit would be broken.
"""

import os
import threading
import time
from collections import deque

import pandas as pd
import requests

BASE_URL = os.environ.get("MASSIVE_BASE_URL", "https://api.massive.com")


class MassiveError(Exception):
    """A problem talking to Massive, written so it can be shown to the user."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class RateLimiter:
    """Allows `max_calls` requests in any `period` seconds. Shared by every visitor."""

    def __init__(self, max_calls=5, period=61.0):
        self.max_calls = max_calls
        self.period = period
        self._calls = deque()
        self._lock = threading.Lock()

    def seconds_until_free(self):
        if self.max_calls <= 0:
            return 0.0
        with self._lock:
            now = time.time()
            while self._calls and now - self._calls[0] >= self.period:
                self._calls.popleft()
            if len(self._calls) < self.max_calls:
                return 0.0
            return self.period - (now - self._calls[0])

    def wait(self):
        if self.max_calls <= 0:  # 0 means "no limit" (paid plans)
            return
        while True:
            with self._lock:
                now = time.time()
                while self._calls and now - self._calls[0] >= self.period:
                    self._calls.popleft()
                if len(self._calls) < self.max_calls:
                    self._calls.append(now)
                    return
                sleep_for = self.period - (now - self._calls[0])
            time.sleep(max(sleep_for, 0.05))


limiter = RateLimiter()


def set_requests_per_minute(n):
    """5 for the free plan. 0 turns the limit off (paid plans)."""
    limiter.max_calls = int(n)


def massive_get(api_key, path, params=None, max_retries=2):
    """Send one GET request to Massive and return the JSON reply as a dict."""
    url = path if path.startswith("http") else BASE_URL + path
    headers = {"Authorization": f"Bearer {api_key}"}

    for attempt in range(max_retries + 1):
        limiter.wait()
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=30)
        except requests.RequestException:
            raise MassiveError("Couldn't reach Massive. Check the connection and try again.") from None

        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 401:
            raise MassiveError(
                "Massive didn't accept the API key. Check MASSIVE_API_KEY in the app's Secrets.", 401
            )
        if resp.status_code == 403:
            raise MassiveError(
                "Your Massive plan doesn't include this data, so this part is skipped.", 403
            )
        if resp.status_code == 429:
            if attempt < max_retries:
                time.sleep(20 if limiter.max_calls <= 0 else limiter.period)
                continue
            raise MassiveError(
                "Massive's requests-per-minute limit was hit. Wait a minute, then refresh.", 429
            )
        raise MassiveError(f"Unexpected reply from Massive (code {resp.status_code}).", resp.status_code)


EMPTY_BARS = ["open", "high", "low", "close", "volume"]


def get_daily_bars(api_key, ticker, start, end):
    """Daily bars for one ticker as a DataFrame indexed by date (one row per trading day)."""
    path = f"/v2/aggs/ticker/{ticker}/range/1/day/{start}/{end}"
    data = massive_get(api_key, path, {"adjusted": "true", "sort": "asc", "limit": 50000})
    rows = list(data.get("results") or [])
    while data.get("next_url"):  # extra pages are rare for daily bars
        data = massive_get(api_key, data["next_url"])
        rows.extend(data.get("results") or [])

    if not rows:
        return pd.DataFrame(columns=EMPTY_BARS)

    df = pd.DataFrame(rows)
    df["date"] = (
        pd.to_datetime(df["t"], unit="ms", utc=True)
        .dt.tz_convert("America/New_York")
        .dt.normalize()
        .dt.tz_localize(None)
    )
    df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    return df.set_index("date")[EMPTY_BARS]


def get_news(api_key, ticker, limit=5):
    """Latest articles for one ticker, with Massive's sentiment label for that ticker."""
    data = massive_get(
        api_key,
        "/v2/reference/news",
        {"ticker": ticker, "limit": int(limit), "order": "desc", "sort": "published_utc"},
    )
    articles = []
    for a in data.get("results") or []:
        mine = [i for i in (a.get("insights") or []) if i.get("ticker") == ticker]
        sentiment = (mine[0].get("sentiment") or "n/a") if mine else "n/a"
        articles.append(
            {
                "ticker": ticker,
                "date": (a.get("published_utc") or "")[:10],
                "title": a.get("title") or "(no title)",
                "url": a.get("article_url") or "",
                "publisher": (a.get("publisher") or {}).get("name") or "",
                "sentiment": sentiment.lower(),
                "reason": (mine[0].get("sentiment_reasoning") or "") if mine else "",
            }
        )
    return articles
