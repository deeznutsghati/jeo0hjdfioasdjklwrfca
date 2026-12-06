"""Read AAA's national average regular gas price from gasprices.aaa.com (the number Kalshi settles on).

AAA has no download of past values, so the bot records it once a day. The page's table has rows
"Current Avg.", "Yesterday Avg.", "Week Ago Avg." with Regular as the first price column, and a
"Price as of M/D/YY" line. NOTE: written without being able to open AAA's page from the development
machine; the first GitHub run is the real test. Any parsing doubt is recorded as a failure, never a guess.
"""
from __future__ import annotations

import re

import pandas as pd
import requests

import gas_config as C

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/124.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}
PRICE = r"\$\s*(\d\.\d{2,3})"


def _text(html: str) -> str:
    t = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", html)
    t = re.sub(r"(?s)<[^>]+>", " ", t)
    t = t.replace("&nbsp;", " ").replace("&#36;", "$")
    return re.sub(r"\s+", " ", t)


def _row(text: str, label: str):
    m = re.search(re.escape(label) + r"\s*" + PRICE, text, re.I)
    return float(m.group(1)) if m else None


def parse(html: str) -> dict:
    """Returns {'regular', 'yesterday', 'week_ago', 'as_of'}; raises ValueError if the price can't be found
    or two signs on the page disagree."""
    text = _text(html)
    current = _row(text, "Current Avg.")
    headline = None
    m = re.search(r"National Average\s*" + PRICE, text, re.I)
    if m:
        headline = float(m.group(1))
    if current is None and headline is None:
        raise ValueError("no 'Current Avg.' row or 'National Average' price on AAA's page")
    if current is not None and headline is not None and abs(current - headline) > 0.0005:
        raise ValueError(f"AAA page disagrees with itself: table {current} vs headline {headline}")
    regular = current if current is not None else headline
    if not (C.AAA_MIN <= regular <= C.AAA_MAX):
        raise ValueError(f"AAA price {regular} is outside {C.AAA_MIN}-{C.AAA_MAX}")
    as_of = None
    m = re.search(r"Price as of\s*(\d{1,2})/(\d{1,2})/(\d{2,4})", text, re.I)
    if m:
        mo, d, y = (int(x) for x in m.groups())
        as_of = str(pd.Timestamp(year=y + 2000 if y < 100 else y, month=mo, day=d).date())
    return dict(regular=regular, yesterday=_row(text, "Yesterday Avg."), week_ago=_row(text, "Week Ago Avg."),
                as_of=as_of)


def fetch(timeout: int = 30) -> tuple[dict, int]:
    r = requests.get(C.AAA_URL, headers=HEADERS, timeout=timeout)
    if r.status_code != 200:
        raise ValueError(f"AAA returned HTTP {r.status_code}")
    return parse(r.text), len(r.text)
