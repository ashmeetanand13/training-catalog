"""Plotly figures. Colour has one job each:
   orange  = outlier (never anything else)       aqua = modified / RTP, left out by flag
   blue    = this week (shown, never judged)     grey = ordinary sessions and bands
Shapes repeat the meaning (× outlier, ▲ modified/RTP, ● this week) so colour is never alone.
Severity uses the status palette and always carries its label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
OUT = "#f47230"
EXCL = "#00b894"
CUR = "#257de0"
POINT = "#666666"
BAND = "rgba(102,102,102,0.14)"
BAND_EDGE = "rgba(102,102,102,0.55)"
SQUAD = "#257de0"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
STATUS = {"Critical": "#dc3c3d", "High": "#f18a59", "Medium": "#fbb315", "Low": "#b3b3b3"}
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def _base(fig: go.Figure, height: int, **kw) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=kw.pop("t", 36), b=kw.pop("b", 8)),
        font=dict(family=FONT, size=12, color=INK_2),
        hoverlabel=dict(font=dict(family=FONT, size=12)),
        showlegend=kw.pop("showlegend", False),
        **kw,
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="", zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    return fig


def fmt(v: float, unit: str = "") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    s = f"{v:,.1f}" if abs(v) < 100 and unit != "count" else f"{v:,.0f}"
    return f"{s} {unit}".strip() if unit and unit != "count" else s


def _swarm_offsets(values: np.ndarray, spread: float = 0.2) -> np.ndarray:
    """Deterministic beeswarm-ish offsets: neighbours in value get alternating x positions."""
    if len(values) == 0:
        return np.array([])
    order = np.argsort(values)
    span = (np.nanmax(values) - np.nanmin(values)) or 1.0
    offs = np.zeros(len(values))
    placed: list[tuple[float, float]] = []
    for i in order:
        y = values[i]
        for step in range(12):
            dx = (1 if step % 2 else -1) * ((step + 1) // 2) * spread / 5
            if abs(dx) > spread:
                dx = 0.0
                break
            if not any(abs(px - dx) < spread / 5.5 and abs(py - y) < span * 0.025 for px, py in placed):
                break
        placed.append((dx, y))
        offs[i] = dx
    return offs


def outlier_panel(points: pd.DataFrame, bands: pd.DataFrame, md_order: list[str], title: str, unit: str,
                  show_out: bool = True, show_fences: bool = True, show_before: bool = True,
                  show_squad: bool = False, show_excluded: bool = True, blend: bool = False) -> go.Figure:
    """One metric: sessions by MD code, the band after cleaning (mean ± 1 SD) and the cut-offs.

    points columns: md, value, kind ('kept'|'old'|'out'|'excl'|'cur'), hover
    bands columns:  md, after_mean, after_sd, before_mean, before_sd, fence_lo, fence_hi, squad_mean,
                    squad_sd, n_pool, n_kept, n_out, few, weight
    """
    fig = go.Figure()
    xi = {md: i for i, md in enumerate(md_order)}
    shapes, annotations = [], []
    top = 0.0
    vis = points[points["kind"].isin(["kept", "old", "cur"] + (["out"] if show_out else []) + (["excl"] if show_excluded else []))]
    if len(vis):
        top = max(top, float(vis["value"].max()))
    for _, b in bands.iterrows():
        for m_, s_ in [("after_mean", "after_sd")] + ([("before_mean", "before_sd")] if show_before and b["n_out"] else []) + \
                      ([("squad_mean", "squad_sd")] if show_squad else []):
            if pd.notna(b[m_]):
                top = max(top, float(b[m_] + (0 if pd.isna(b[s_]) else b[s_])))
    top = top * 1.08 or 1.0

    for _, b in bands.iterrows():
        if b["md"] not in xi:
            continue
        i = xi[b["md"]]
        x0, x1 = i - 0.4, i + 0.4
        if pd.notna(b["after_mean"]):
            sd = 0 if pd.isna(b["after_sd"]) else b["after_sd"]
            y0, y1 = max(b["after_mean"] - sd, 0), min(b["after_mean"] + sd, top)
            shapes.append(dict(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=BAND, line=dict(width=0), layer="below"))
            shapes.append(dict(type="line", x0=x0, x1=x1, y0=b["after_mean"], y1=b["after_mean"],
                               line=dict(color=BAND_EDGE, width=1.2, dash="dash"), layer="below"))
            annotations.append(dict(x=x0 + 0.02, y=b["after_mean"], xanchor="left", yanchor="bottom", showarrow=False,
                                    text=f"<b>{fmt(b['after_mean'])}</b>", font=dict(size=11, color=INK)))
            if pd.notna(b["after_sd"]):
                sub = f"±{fmt(b['after_sd'])}"
                if show_before and b["n_out"] and pd.notna(b["before_sd"]) and round(b["before_sd"]) != round(b["after_sd"]):
                    sub += f"<br><span style='color:#8a8a8a'>was ±{fmt(b['before_sd'])}</span>"
                annotations.append(dict(x=x0 + 0.02, y=b["after_mean"], xanchor="left", yanchor="top", showarrow=False,
                                        text=sub, font=dict(size=10, color=INK_2), align="left"))
        if show_before and b["n_out"] and pd.notna(b["before_mean"]):
            sd = 0 if pd.isna(b["before_sd"]) else b["before_sd"]
            shapes.append(dict(type="rect", x0=x0 + 0.03, x1=x1 - 0.03, y0=max(b["before_mean"] - sd, 0),
                               y1=min(b["before_mean"] + sd, top), line=dict(color="#8a8a8a", width=1, dash="dot"),
                               fillcolor="rgba(0,0,0,0)", layer="below"))
        if show_squad and pd.notna(b.get("squad_mean", np.nan)):
            sd = 0 if pd.isna(b["squad_sd"]) else b["squad_sd"]
            shapes.append(dict(type="rect", x0=x0 + 0.06, x1=x1 - 0.06, y0=max(b["squad_mean"] - sd, 0),
                               y1=min(b["squad_mean"] + sd, top), line=dict(color=SQUAD, width=1.3),
                               fillcolor="rgba(0,0,0,0)", layer="below"))
        if show_fences:
            for fv in (b["fence_lo"], b["fence_hi"]):
                if pd.notna(fv) and 0 <= fv <= top:
                    shapes.append(dict(type="line", x0=x0, x1=x1, y0=fv, y1=fv,
                                       line=dict(color=OUT, width=1.2, dash="dot"), layer="below", opacity=0.75))
        label = f"{int(b['n_kept'])}/{int(b['n_pool'])}" if b["n_out"] else f"{int(b['n_pool'])}"
        if b["few"]:
            label = f"{int(b['n_pool'])} · too few"
        if blend and pd.notna(b["after_mean"]):
            label += f"<br>{round(100 * b['weight'])}% own"
        annotations.append(dict(x=i, y=0, yref="paper", yshift=-24, yanchor="top", showarrow=False, text=label,
                                font=dict(size=10, color=OUT if b["n_out"] else ("#8a8a8a" if b["few"] else INK_2))))

    styles = {
        "kept": dict(name="Session", symbol="circle-open", color=POINT, size=8, opacity=0.9),
        "old": dict(name="Session (outside the last 10)", symbol="circle-open", color=POINT, size=8, opacity=0.3),
        "excl": dict(name="Modified / RTP, left out by flag", symbol="triangle-up", color=EXCL, size=9, opacity=0.8),
        "out": dict(name="Outlier", symbol="x-thin-open", color=OUT, size=10, opacity=1.0),
        "cur": dict(name="This week (never judged)", symbol="circle", color=CUR, size=10, opacity=1.0),
    }
    for kind, st_ in styles.items():
        if kind == "out" and not show_out:
            continue
        if kind == "excl" and not show_excluded:
            continue
        sub = points[points["kind"] == kind]
        if sub.empty:
            continue
        x = []
        for md, grp in sub.groupby("md"):
            if md not in xi:
                continue
            base = xi[md] + 0.2
            offs = _swarm_offsets(grp["value"].to_numpy(dtype=float), spread=0.17) if kind != "cur" else np.zeros(len(grp))
            x.append(pd.Series(base + offs, index=grp.index))
        if not x:
            continue
        xs = pd.concat(x)
        sub = sub.loc[xs.index]
        fig.add_trace(go.Scatter(
            x=xs.values, y=sub["value"], mode="markers", name=st_["name"],
            marker=dict(symbol=st_["symbol"], color=st_["color"], size=st_["size"], opacity=st_["opacity"],
                        line=dict(width=2 if kind == "out" else 1.3, color=st_["color"] if kind != "cur" else "white")),
            hovertext=sub["hover"], hoverinfo="text",
        ))

    fig.update_layout(shapes=shapes, annotations=annotations)
    fig.update_xaxes(tickmode="array", tickvals=list(range(len(md_order))), ticktext=[f"<b>{m}</b>" for m in md_order],
                     range=[-0.5, len(md_order) - 0.5], tickfont=dict(color=INK, size=12))
    fig.update_yaxes(range=[0, top], title=None, tickformat=",")
    unit_txt = f" ({unit})" if unit else ""
    return _base(fig, 370, title=dict(text=f"<b>{title}</b>{unit_txt}", x=0.01, font=dict(size=14, color=INK)),
                 b=58 if blend else 46)


def coverage_heatmap(table: pd.DataFrame, min_sample: int) -> go.Figure:
    z = table.to_numpy(dtype=float)
    thin = np.where(z < min_sample, z, np.nan)
    ok = np.where(z >= min_sample, z, np.nan)
    text = [[f"{int(v)}" for v in row] for row in z]
    hover = [[f"{p} · {md}: {int(z[i][j])} sessions" + (" (too few for a rule)" if z[i][j] < min_sample else "")
              for j, md in enumerate(table.columns)] for i, p in enumerate(table.index)]
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=thin, x=list(table.columns), y=list(table.index), colorscale=[[0, "#f3f3f3"], [1, "#e0e0e0"]],
                             showscale=False, text=text, texttemplate="%{text}", hovertext=hover, hoverinfo="text",
                             xgap=2, ygap=2, textfont=dict(color="#8a8a8a")))
    vmax = max(float(np.nanmax(z)) if z.size else 1, min_sample + 1)
    fig.add_trace(go.Heatmap(z=ok, x=list(table.columns), y=list(table.index),
                             colorscale=[[i / (len(SEQ) - 1), c] for i, c in enumerate(SEQ)], zmin=min_sample, zmax=vmax,
                             showscale=True, colorbar=dict(title=dict(text="sessions", side="right"), thickness=10, len=0.6),
                             text=text, texttemplate="%{text}", hovertext=hover, hoverinfo="text", xgap=2, ygap=2))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(side="top", tickfont=dict(color=INK))
    return _base(fig, max(240, 26 * len(table) + 70), t=40)


def issues_bar(table: pd.DataFrame) -> go.Figure:
    t = table.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=t["Rows"], y=[f"{c}  " for c in t["Check"]], orientation="h",
        marker=dict(color=[STATUS[s] for s in t["Severity"]], line=dict(width=0)),
        text=[f"{r:,} · {s}" for r, s in zip(t["Rows"], t["Severity"])], textposition="outside",
        textfont=dict(color=INK_2), cliponaxis=False,
        hovertext=[f"{c}<br>{s} · {r:,} rows ({p:.1f}%)" for c, s, r, p in zip(t["Check"], t["Severity"], t["Rows"], t["% of rows"])],
        hoverinfo="text",
    ))
    fig.update_xaxes(showgrid=True, gridcolor=GRID, title="rows affected")
    fig.update_yaxes(showgrid=False, tickfont=dict(color=INK))
    fig = _base(fig, max(220, 30 * len(t) + 60), t=10, b=40)
    fig.update_layout(margin=dict(r=90))
    return fig


def health_bar(clean: int, review: int, fix: int) -> go.Figure:
    total = max(clean + review + fix, 1)
    fig = go.Figure()
    for label, n, color in [("Clean", clean, "#0aac23"), ("Review", review, "#fbb315"), ("Fix", fix, "#dc3c3d")]:
        if n == 0:
            continue
        fig.add_trace(go.Bar(x=[n], y=["rows"], orientation="h", name=f"{label} {n:,}", marker=dict(color=color, line=dict(color="white", width=2)),
                             hovertext=f"{label}: {n:,} rows ({100 * n / total:.1f}%)", hoverinfo="text"))
    fig.update_layout(barmode="stack", legend=dict(orientation="h", y=-0.35, x=0, font=dict(color=INK)))
    fig.update_xaxes(visible=False, range=[0, total])
    fig.update_yaxes(visible=False)
    return _base(fig, 110, t=4, b=4, showlegend=True)


def missing_bar(df: pd.DataFrame, cols: list[str]) -> go.Figure:
    pct = df[cols].isna().mean().mul(100).sort_values()
    pct = pct[pct > 0]
    fig = go.Figure(go.Bar(x=pct.values, y=[f"{c}  " for c in pct.index], orientation="h", marker=dict(color=SEQ[4]),
                           text=[f"{v:.1f}%" for v in pct.values], textposition="outside", cliponaxis=False,
                           textfont=dict(color=INK_2), hovertemplate="%{y}: %{x:.1f}% blank<extra></extra>"))
    fig.update_xaxes(showgrid=True, gridcolor=GRID, title="% blank", ticksuffix="%")
    fig.update_yaxes(tickfont=dict(color=INK))
    return _base(fig, max(160, 26 * len(pct) + 60), t=10, b=40)


def box_by_md(df: pd.DataFrame, metric: str, md_order: list[str], label: str, unit: str) -> go.Figure:
    fig = go.Figure()
    for md in md_order:
        v = df.loc[df["_md_label"] == md, metric].dropna()
        if v.empty:
            continue
        fig.add_trace(go.Box(y=v, name=md, marker=dict(color=SEQ[4], size=5, opacity=0.6), line=dict(color=SEQ[5], width=1.5),
                             fillcolor="rgba(35,112,205,0.12)", boxpoints="outliers", hoverinfo="y"))
    fig.update_xaxes(tickfont=dict(color=INK), categoryorder="array", categoryarray=md_order)
    fig.update_yaxes(tickformat=",", title=unit if unit and unit != "count" else None)
    return _base(fig, 340, title=dict(text=f"<b>{label}</b> by MD code (all rows, before cleaning)", x=0.01, font=dict(size=14, color=INK)))


def sessions_over_time(df: pd.DataFrame, match_dates) -> go.Figure:
    d = df.dropna(subset=["_date"]).groupby("_date").size()
    fig = go.Figure(go.Bar(x=d.index, y=d.values, marker=dict(color=SEQ[3], line=dict(width=0)), name="Rows", showlegend=False,
                           hovertemplate="%{x|%a %d %b %Y}: %{y} rows<extra></extra>"))
    md = [pd.Timestamp(x) for x in match_dates]
    if md:
        ymax = float(d.max()) if len(d) else 1
        lo, hi = (d.index.min(), d.index.max()) if len(d) else (min(md), max(md))
        md = [x for x in md if lo - pd.Timedelta(days=7) <= x <= hi + pd.Timedelta(days=7)]
        fig.add_trace(go.Scatter(x=md, y=[ymax * 1.08] * len(md), mode="markers", name="Match day",
                                 marker=dict(symbol="triangle-down", color=INK, size=8),
                                 hovertemplate="Match %{x|%a %d %b %Y}<extra></extra>"))
    fig.update_yaxes(title="rows per day")
    return _base(fig, 260, t=10, showlegend=bool(md), legend=dict(orientation="h", y=1.12, x=0, font=dict(color=INK)))


def md_counts_bar(counts: pd.Series) -> go.Figure:
    fig = go.Figure(go.Bar(x=list(counts.index), y=counts.values, marker=dict(color=SEQ[4], line=dict(width=0)),
                           text=[f"{v:,}" for v in counts.values], textposition="outside", cliponaxis=False,
                           textfont=dict(color=INK_2), hovertemplate="%{x}: %{y:,} rows<extra></extra>"))
    fig.update_xaxes(tickfont=dict(color=INK), type="category")
    fig.update_yaxes(title="rows")
    return _base(fig, 240, t=16)


def timeline(points: pd.DataFrame, title: str, unit: str) -> go.Figure:
    """Metric over time for one player: kept, outliers, excluded, this week."""
    fig = go.Figure()
    styles = [("kept", "Session", "circle-open", POINT, 7), ("old", "Session", "circle-open", POINT, 7),
              ("excl", "Modified / RTP", "triangle-up", EXCL, 9), ("out", "Outlier", "x-thin-open", OUT, 10),
              ("cur", "This week", "circle", CUR, 10)]
    seen = set()
    for kind, name, sym, color, size in styles:
        sub = points[points["kind"] == kind]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(x=sub["date"], y=sub["value"], mode="markers", name=name, showlegend=name not in seen,
                                 marker=dict(symbol=sym, color=color, size=size, line=dict(width=2 if kind == "out" else 1.2, color=color)),
                                 hovertext=sub["hover"], hoverinfo="text"))
        seen.add(name)
    fig.update_yaxes(tickformat=",", rangemode="tozero")
    unit_txt = f" ({unit})" if unit else ""
    return _base(fig, 300, title=dict(text=f"<b>{title}</b>{unit_txt} over time", x=0.01, font=dict(size=14, color=INK)),
                 showlegend=True, legend=dict(orientation="h", y=1.14, x=0.35, font=dict(color=INK)))
