"""MD codes: read them from a column, or work them out from session dates and the fixture list.

Convention used when deriving codes:
- A session on a match date is MD.
- Within `post_window` days after a match, and nearer that match than the next one, it is MD+n.
- Otherwise it is MD-n, counted back from the next match.
A week is "congested" when the gap between the matches either side of a session is under 6 days.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_MD_RE = re.compile(r"^\s*(?:md|match\s*day|matchday|m\.d\.)\s*([+-])?\s*(\d{1,2})?\s*$", re.I)
_MINUS_RE = re.compile(r"^\s*md\s*_?(minus|plus)\s*_?(\d{1,2})\s*$", re.I)
_BARE_RE = re.compile(r"^\s*([+-])\s*(\d{1,2})\s*$")


def parse_md_code(value) -> tuple[str | None, int | None]:
    """'MD-4', 'md - 4', 'MD_minus_4', 'Matchday', '-4', 'MD-4 (Training)' -> ('MD-4', -4)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None, None
    s = str(value).strip()
    if not s:
        return None, None
    s = re.sub(r"\(.*?\)", "", s).strip()
    s = re.sub(r"\s*([+-])\s*", r"\1", s)  # "MD - 4" -> "MD-4"
    s = s.split(" ")[0] if re.match(r"^md[+-]?\d*(\s|$)", s, re.I) else s
    if s.lower() in {"match", "game", "md", "matchday", "match day"}:
        return "MD", 0
    m = _MD_RE.match(s)
    if m:
        sign, num = m.group(1), m.group(2)
        if num is None:
            return ("MD", 0) if sign is None else (None, None)
        n = int(num)
        if n == 0:
            return "MD", 0
        if sign == "+":
            return f"MD+{n}", n
        return f"MD-{n}", -n
    m = _MINUS_RE.match(s)
    if m:
        n = int(m.group(2))
        return (f"MD-{n}", -n) if m.group(1).lower() == "minus" else (f"MD+{n}", n)
    m = _BARE_RE.match(s)
    if m:
        n = int(m.group(2))
        return (f"MD+{n}", n) if m.group(1) == "+" else (f"MD-{n}", -n)
    return None, None


def md_sort_key(label: str) -> tuple[int, int]:
    """Order like a training week after a game: MD+1, MD+2, …, MD-6, …, MD-1, MD, then anything else."""
    _, off = parse_md_code(label)
    if off is None:
        return (3, 0)
    if off > 0:
        return (0, off)
    if off < 0:
        return (1, off)
    return (2, 0)


def order_md(labels) -> list[str]:
    return sorted({str(x) for x in labels if pd.notna(x)}, key=md_sort_key)


def derive_md(dates: pd.Series, match_dates, post_window: int = 2, max_pre: int = 7) -> pd.DataFrame:
    """MD label, offset, days to next / since last match and congestion for each date."""
    md = pd.DatetimeIndex(sorted({pd.Timestamp(d).normalize() for d in match_dates if pd.notna(d)}))
    out = pd.DataFrame(index=dates.index, columns=["md_label", "md_offset", "days_to_next", "days_since_last", "congested"])
    if len(md) == 0:
        out["congested"] = False
        return out
    d = pd.to_datetime(dates).dt.normalize()
    vals = d.values.astype("datetime64[D]")
    mdv = md.values.astype("datetime64[D]")
    nxt_idx = np.searchsorted(mdv, vals, side="left")
    prev_idx = np.searchsorted(mdv, vals, side="right") - 1
    labels, offsets, to_next, since, congested = [], [], [], [], []
    for v, ni, pi, isnat in zip(vals, nxt_idx, prev_idx, d.isna().values):
        if isnat:
            labels.append(None); offsets.append(np.nan); to_next.append(np.nan); since.append(np.nan); congested.append(False)
            continue
        dn = int((mdv[ni] - v).astype(int)) if ni < len(mdv) else None
        dp = int((v - mdv[pi]).astype(int)) if pi >= 0 else None
        to_next.append(dn if dn is not None else np.nan)
        since.append(dp if dp is not None else np.nan)
        gap = None
        if pi >= 0 and ni < len(mdv):
            gap = int((mdv[ni] - mdv[pi]).astype(int))
        if dn == 0:
            lab, off = "MD", 0
            # a match date sits between two games: congested if either gap is short
            prev_game = mdv[ni - 1] if ni - 1 >= 0 else None
            next_game = mdv[ni + 1] if ni + 1 < len(mdv) else None
            g1 = int((v - prev_game).astype(int)) if prev_game is not None else 99
            g2 = int((next_game - v).astype(int)) if next_game is not None else 99
            congested.append(min(g1, g2) < 6)
        else:
            if dp is not None and dp <= post_window and (dn is None or dp < dn):
                lab, off = f"MD+{dp}", dp
            elif dn is not None and dn <= max_pre:
                lab, off = f"MD-{dn}", -dn
            else:
                lab, off = None, np.nan  # too far from any game to sit in a training week
            congested.append(gap is not None and gap < 6)
        labels.append(lab)
        offsets.append(off)
    out["md_label"] = labels
    out["md_offset"] = offsets
    out["days_to_next"] = to_next
    out["days_since_last"] = since
    out["congested"] = congested
    return out


def parse_date_list(text: str) -> tuple[list[pd.Timestamp], list[str]]:
    """Dates pasted one per line or comma-separated. Day-first for ambiguous dates."""
    from .mapping import to_date

    tokens = [t.strip() for t in re.split(r"[\n,;]+", text or "") if t.strip()]
    if not tokens:
        return [], []
    s = pd.Series(tokens)
    d, bad, _ = to_date(s)
    good = sorted({x for x in d.dropna()})
    return good, [t for t, b in zip(tokens, bad) if b]


def dates_from_fixture_frame(df: pd.DataFrame) -> tuple[list[pd.Timestamp], str | None]:
    """Find the date column in an uploaded fixture list and return its dates."""
    from .mapping import to_date, guess_roles

    col = guess_roles(df).get("date")
    if col is None:
        best, best_rate = None, 0.0
        for c in df.columns:
            d, bad, _ = to_date(df[c].dropna().head(200))
            rate = d.notna().mean() if len(d) else 0
            if rate > best_rate:
                best, best_rate = c, rate
        col = best if best_rate > 0.7 else None
    if col is None:
        return [], None
    d, _, _ = to_date(df[col])
    return sorted({x for x in d.dropna()}), col
