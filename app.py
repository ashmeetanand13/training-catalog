"""GPS Data Quality Explorer.

Upload any GPS export, map its columns, get MD codes from the file or from the fixture list,
see what data you have, what needs cleaning and how much, find outliers with the Outlier Lab
rules, then download a cleaned copy with a full audit trail.

Run:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from gpsq import charts as ch
from gpsq import cleaning as cl
from gpsq import loader
from gpsq import mapping as mp
from gpsq import outliers as ol
from gpsq import prepare as pr
from gpsq import quality as q
from gpsq import schedule as sch

HERE = Path(__file__).parent
DEMO_SEASON = HERE / "sample_data" / "demo_season_messy.csv"
DEMO_FIXTURES = HERE / "sample_data" / "demo_fixtures.csv"
DEMO_BLOCK = HERE / "synthetic_gps_training_dataset.csv"

st.set_page_config(page_title="GPS Data Quality Explorer", page_icon=":material/query_stats:", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 2.2rem; max-width: 1400px;}
.kicker {font-size: .78rem; letter-spacing: .1em; text-transform: uppercase; color: #666; margin-bottom: .2rem;}
.big {font-size: 1.9rem; font-weight: 700; line-height: 1.1;}
.big small {font-size: .95rem; font-weight: 400; color: #666; margin-left: .4rem;}
.chip {display:inline-block; padding: 1px 10px; margin: 2px 4px 2px 0; border-radius: 999px; background: rgba(102,102,102,.12);
       font-size: .82rem; font-variant-numeric: tabular-nums;}
.chip.hit {background: rgba(244,114,48,.16); color: #b44d16;}
.why {color:#555; font-size:.92rem;}
</style>
""",
    unsafe_allow_html=True,
)

SEV_ICON = {"Critical": "🔴 Critical", "High": "🟠 High", "Medium": "🟡 Medium", "Low": "⚪ Low"}


# ============================================================================ loading

@st.cache_data(show_spinner=False)
def load_file(raw: bytes, name: str, sheet: str | None, header_row: int | None) -> loader.LoadResult:
    return loader.read_any(raw, name, sheet, header_row)


@st.cache_data(show_spinner=False)
def sheets_of(raw: bytes, name: str) -> list[str]:
    return loader.list_sheets(raw, name)


@st.cache_data(show_spinner=False)
def build_prepared(raw_df: pd.DataFrame, cfg_json: str, header_row: int) -> pr.Prepared:
    cfg = json.loads(cfg_json)
    specs = [mp.MetricSpec(**s) for s in cfg["metrics"]]
    m = mp.Mapping(
        roles=cfg["roles"], metrics=specs, md_source=cfg["md_source"],
        match_dates=[pd.Timestamp(d) for d in cfg["match_dates"]], post_window=cfg["post_window"],
        modified_values=cfg["modified"], rtp_values=cfg["rtp"], gk_values=cfg["gk"],
    )
    return pr.prepare(raw_df, m, header_row)


@st.cache_data(show_spinner=False)
def dates_of_rows(col: pd.Series, mask: pd.Series) -> list[str]:
    d, _, _ = mp.to_date(col[mask])
    return sorted({x.strftime("%Y-%m-%d") for x in d.dropna()})


@st.cache_data(show_spinner=False)
def fixture_dates(raw: bytes, name: str) -> tuple[list[str], str | None]:
    lr = loader.read_any(raw, name)
    dates, col = sch.dates_from_fixture_frame(lr.data)
    return [d.strftime("%Y-%m-%d") for d in dates], col


def opt_index(options: list[str], value: str | None) -> int:
    return options.index(value) if value in options else 0


# ============================================================================ sidebar

with st.sidebar:
    st.markdown("### GPS Data Quality Explorer")
    st.caption("Upload a GPS export to see what you have, what needs cleaning, and which sessions are outliers.")
    source = st.radio("Data", ["Upload my file", "Demo: messy season", "Demo: training block"], key="source",
                      help="The demos are synthetic. The messy season has no MD column and a pile of planted export problems.")
    raw_bytes, file_name = None, None
    if source == "Upload my file":
        up = st.file_uploader("GPS export", type=loader.SUPPORTED_TYPES,
                              help="CSV, TSV, TXT, Excel (any sheet), JSON or Parquet. One row per player per session.")
        if up is not None:
            raw_bytes, file_name = up.getvalue(), up.name
    elif source == "Demo: messy season":
        raw_bytes, file_name = DEMO_SEASON.read_bytes(), DEMO_SEASON.name
    else:
        raw_bytes, file_name = DEMO_BLOCK.read_bytes(), DEMO_BLOCK.name

    sheet, header_override = None, None
    if raw_bytes is not None:
        sheets = sheets_of(raw_bytes, file_name)
        if len(sheets) > 1:
            sheet = st.selectbox("Sheet", sheets)
        with st.expander("Reading options"):
            auto = st.checkbox("Find the header row automatically", value=True,
                               help="Vendor exports often have a few lines of metadata above the column names.")
            if not auto:
                header_override = int(st.number_input("Header is on row (0 = first row)", 0, 200, 0)) or 0

if raw_bytes is None:
    st.title("GPS Data Quality Explorer")
    st.markdown(
        "Upload a GPS export in the sidebar, or pick one of the demos. The app works through five steps:"
    )
    st.markdown(
        """
1. **Columns & schedule**: it guesses which column is the player, date, MD code and each metric. Change anything it got wrong. No MD column? Give it the fixture list and it works the codes out.
2. **What you have**: players, dates, sessions per player at each MD code, and summary statistics for every metric.
3. **What needs cleaning**: blanks, text in number columns, impossible values, duplicates, sprint larger than HSR, poor GPS signal, MD codes that disagree with the fixtures, with how many rows each affects.
4. **Outlier lab**: the Outlier Lab rules (box-plot 1.5 × IQR per player at each MD code by default) with each player's band before and after.
5. **Clean & export**: choose a fix for each problem and download the cleaned data, a full audit trail and a log.
"""
    )
    st.info("Files are processed in this app session only. Flagged values are suggestions to review, not automatic deletions.")
    st.stop()

sig = hashlib.md5(raw_bytes).hexdigest()[:10] + (f"_{sheet}" if sheet else "")


def K(name: str) -> str:
    return f"{name}_{sig}"


try:
    lr = load_file(raw_bytes, file_name, sheet, header_override)
except Exception as exc:  # noqa: BLE001 - show any reader failure to the user
    st.error(f"Could not read **{file_name}**: {exc}")
    st.stop()

raw = lr.data
if raw.empty or raw.shape[1] < 2:
    st.error("The file was read but has no usable table. Check the sheet or the header row in Reading options.")
    st.stop()

with st.sidebar:
    st.divider()
    st.markdown(f"**{file_name}**  \n{len(raw):,} rows · {raw.shape[1]} columns")
    for n_ in lr.notes:
        st.caption(n_)

st.title("GPS Data Quality Explorer")
tabs = st.tabs(["1 · Columns & schedule", "2 · What you have", "3 · What needs cleaning", "4 · Outlier lab", "5 · Clean & export"])

# ============================================================================ 1. columns & schedule

with tabs[0]:
    st.markdown('<p class="kicker">Step 1</p>', unsafe_allow_html=True)
    st.subheader("Tell the app which column is which")
    st.caption("Best guesses are filled in from the column names and contents. Change anything that is wrong.")
    with st.expander(f"Preview of {file_name}", expanded=False):
        st.dataframe(raw.head(12), width="stretch", hide_index=True)

    guessed = mp.guess_roles(raw)
    cols = [mp.NONE] + list(raw.columns)
    roles: dict[str, str | None] = {}

    st.markdown("##### Who, when and what")
    c = st.columns(3)
    order = ["player", "date", "md_code", "session_type", "status", "position", "duration", "device", "session_id"]
    for i, role in enumerate(order):
        with c[i % 3]:
            choice = st.selectbox(mp.ROLES[role]["label"], cols, index=opt_index(cols, guessed.get(role)), key=K(f"role_{role}"),
                                  help="Required" if role in ("player", "date") else None)
            roles[role] = None if choice == mp.NONE else choice

    st.markdown("##### GPS signal quality (optional)")
    c = st.columns(4)
    for i, role in enumerate(mp.SIGNAL_ROLES):
        with c[i]:
            choice = st.selectbox(mp.SIGNAL_ROLES[role]["label"], cols, index=opt_index(cols, guessed.get(role)), key=K(f"role_{role}"))
            roles[role] = None if choice == mp.NONE else choice

    if roles["player"] is None:
        st.error("Choose the player column to carry on.")
        st.stop()

    st.markdown("##### Load metrics")
    used = {v for v in roles.values() if v}
    metric_options = [c_ for c_ in raw.columns if c_ not in used]
    default_metrics = [m_ for m_ in mp.guess_metrics(raw, roles) if m_ in metric_options]
    metrics = st.multiselect("Metrics to check", metric_options, default=default_metrics, key=K("metrics"),
                             help="Distances, counts, speeds, loads: any number column you want cleaned and banded.")
    if not metrics:
        st.warning("Choose at least one metric.")
        st.stop()

    base_specs = mp.metric_specs(raw, metrics)
    kind_labels = {k: v["label"] for k, v in mp.METRIC_KINDS.items()}
    kind_from_label = {v: k for k, v in kind_labels.items()}
    spec_df = pd.DataFrame([{
        "Column": s.column, "Treated as": kind_labels[s.kind], "Show as": s.label, "Unit": s.unit,
        "Lowest plausible": s.lo, "Highest plausible": s.hi, "Speed based": s.speed_based,
    } for s in base_specs])
    st.caption("Plausible limits are for one session and are only a starting point: edit them to fit your system, "
               "metric definitions and squad. Speed-based metrics are the ones poor GPS signal affects most.")
    edited = st.data_editor(
        spec_df, hide_index=True, width="stretch", key=K("spec_editor_" + hashlib.md5("|".join(metrics).encode()).hexdigest()[:8]),
        disabled=["Column"],
        column_config={
            "Treated as": st.column_config.SelectboxColumn(options=list(kind_labels.values()), required=True),
            "Lowest plausible": st.column_config.NumberColumn(format="%g"),
            "Highest plausible": st.column_config.NumberColumn(format="%g"),
        },
    )
    specs: list[mp.MetricSpec] = []
    for (_, row), base in zip(edited.iterrows(), base_specs):
        kind = kind_from_label.get(row["Treated as"], base.kind)
        lo = None if pd.isna(row["Lowest plausible"]) else float(row["Lowest plausible"])
        hi = None if pd.isna(row["Highest plausible"]) else float(row["Highest plausible"])
        specs.append(mp.MetricSpec(base.column, kind, str(row["Show as"]) or base.column, str(row["Unit"] or ""),
                                   lo, hi, bool(row["Speed based"]), base.note))
    for s in specs:
        if s.note:
            st.caption(f"{s.column}: {s.note}")

    # Participation and positions
    modified_vals, rtp_vals, gk_vals = [], [], []
    if roles["status"] or roles["position"]:
        st.markdown("##### Sessions that should not set a player's normal")
        c = st.columns(3)
        if roles["status"]:
            sv = mp.safe_unique(raw[roles["status"]])
            gm, gr = mp.guess_status_values(sv)
            with c[0]:
                modified_vals = st.multiselect("Values that mean a modified session", sv, default=gm, key=K("mod_vals"),
                                               help="Left early, adapted or individual work.")
            with c[1]:
                rtp_vals = st.multiselect("Values that mean return-to-play", sv, default=gr, key=K("rtp_vals"),
                                          help="A player building back after injury is deliberately below normal.")
        if roles["position"]:
            pv = mp.safe_unique(raw[roles["position"]])
            with c[2]:
                gk_vals = st.multiselect("Values that mean goalkeeper", pv, default=mp.guess_gk_values(pv), key=K("gk_vals"),
                                         help="Keeper load lives in dives, not metres. They are left out of the bands by default.")

    # Schedule
    st.markdown("##### Schedule and MD codes")
    match_dates: set[str] = set()
    md_source = "column"
    post_window = 2
    if roles["date"] is None:
        st.info("Map a date column to work MD codes out from the fixture list." if roles["md_code"] is None else
                "MD codes come from your MD column. Map a date column to check them against the fixtures.")
    else:
        c = st.columns([1.2, 1, 1])
        with c[0]:
            if roles["md_code"]:
                md_choice = st.radio("Use MD codes from", ["The MD column in my file", "The fixture list (work them out)"],
                                     key=K("md_source"),
                                     help="Either way, the app compares the two and flags disagreements if it has match dates.")
                md_source = "column" if md_choice.startswith("The MD column") else "schedule"
            else:
                st.markdown("No MD column, so MD codes are **worked out from match dates**.")
                md_source = "schedule"
            post_window = int(st.number_input("Days after a match labelled MD+n", 0, 4, 2, key=K("post_window"),
                                              help="With 2: the two days after a game are MD+1 and MD+2, the rest count down to the next game."))
        with c[1]:
            if roles["session_type"]:
                stv = mp.safe_unique(raw[roles["session_type"]])
                match_types = st.multiselect("Session types that are matches", stv, default=mp.guess_match_values(stv),
                                             key=K("match_types"))
                if match_types:
                    mask = raw[roles["session_type"]].astype("string").str.strip().isin(match_types).fillna(False)
                    match_dates |= set(dates_of_rows(raw[roles["date"]], mask))
            pasted = st.text_area("Paste extra match dates", key=K("pasted"), height=80,
                                  placeholder="2026-08-08, 15/08/2026 …",
                                  help="Any games the file does not show, such as cup ties with no GPS file. Day-first for ambiguous dates.")
            pdates, bad_tokens = sch.parse_date_list(pasted)
            match_dates |= {d.strftime("%Y-%m-%d") for d in pdates}
            if bad_tokens:
                st.caption(f"Could not read: {', '.join(bad_tokens[:5])}")
        with c[2]:
            fx = st.file_uploader("Fixture list (optional)", type=["csv", "xlsx", "xls", "txt"], key=K("fixtures"),
                                  help="Any file with a date column. Other columns are ignored.")
            if fx is not None:
                fd, fcol = fixture_dates(fx.getvalue(), fx.name)
                if fd:
                    st.caption(f"{len(fd)} match dates from the **{fcol}** column.")
                else:
                    st.warning("No date column found in the fixture list.")
                match_dates |= set(fd)
            elif source == "Demo: messy season":
                use_demo = st.checkbox("Use the demo fixture list", value=True, key=K("demo_fx"),
                                       help="It includes a cup tie with no GPS file. Untick it to see the MD codes around that game go wrong.")
                if use_demo:
                    fd, _ = fixture_dates(DEMO_FIXTURES.read_bytes(), DEMO_FIXTURES.name)
                    match_dates |= set(fd)

        if md_source == "schedule" and not match_dates:
            st.warning("No match dates yet. Pick the session types that are matches, upload a fixture list or paste dates.")

    cfg = {
        "roles": roles,
        "metrics": [s.__dict__ for s in specs],
        "md_source": md_source,
        "match_dates": sorted(match_dates),
        "post_window": post_window,
        "modified": modified_vals, "rtp": rtp_vals, "gk": gk_vals,
    }
    P = build_prepared(raw, json.dumps(cfg, default=str), lr.header_row)
    df = P.df
    md_order = ol.available_md(df)

    if df["_md_label"].notna().any():
        cc = st.columns([2, 1])
        with cc[0]:
            counts = df["_md_label"].value_counts().reindex(md_order).dropna()
            st.plotly_chart(ch.md_counts_bar(counts), width="stretch", config={"displayModeBar": False})
        with cc[1]:
            src_txt = "worked out from match dates" if (P.has_schedule_md and (md_source == "schedule" or not P.has_file_md)) else "read from your MD column"
            st.markdown(f"MD codes **{src_txt}**.")
            if match_dates:
                md_sorted = sorted(match_dates)
                st.markdown(f"**{len(md_sorted)} match dates**, {pd.Timestamp(md_sorted[0]):%d %b %Y} to {pd.Timestamp(md_sorted[-1]):%d %b %Y}.")
            if P.has_file_md and P.has_schedule_md:
                both = df["_md_file"].notna() & df["_md_sched"].notna()
                agree = (df.loc[both, "_md_file"] == df.loc[both, "_md_sched"]).mean() if both.any() else np.nan
                st.markdown(f"Your MD column agrees with the fixture list on **{100 * agree:.1f}%** of rows." if both.any() else "")
            if df["_congested"].any():
                st.markdown(f"**{int(df['_congested'].sum()):,} rows** fall in congested weeks (games under 6 days apart).")
            no_md = int((df["_md_label"].isna() & df["_date"].notna()).sum())
            if no_md:
                st.caption(f"{no_md} dated rows have no MD code (more than 7 days from a game, or no MD label).")
    elif roles["md_code"] is None and roles["date"] is not None:
        st.info("No MD codes yet, so bands are worked out per player across all days.")

metric_cols = [s.column for s in specs]
spec_by_col = {s.column: s for s in specs}
td_spec = next((s for s in specs if s.kind == "total_distance"), None)
n_rows = len(df)

# ============================================================================ 2. what you have

with tabs[1]:
    st.markdown('<p class="kicker">Step 2</p>', unsafe_allow_html=True)
    st.subheader("What data you have")
    dated = df["_date"].dropna()
    today = pd.Timestamp.today().normalize()
    dated_ok = dated[dated <= today]
    k = st.columns(6)
    k[0].metric("Rows", f"{n_rows:,}")
    k[1].metric("Players", f"{df['_player'].nunique():,}")
    k[2].metric("Session days", f"{dated_ok.nunique():,}" if len(dated_ok) else "–")
    k[3].metric("First day", f"{dated_ok.min():%d %b %y}" if len(dated_ok) else "–")
    k[4].metric("Last day", f"{dated_ok.max():%d %b %y}" if len(dated_ok) else "–")
    k[5].metric("Metrics", f"{len(metric_cols)}")
    n_future, n_nodate = int((dated > today).sum()), int(df["_date"].isna().sum())
    if n_future or n_nodate:
        st.caption(f"Dates leave out {n_future} row(s) dated in the future and {n_nodate} row(s) with no readable date; see step 3.")

    min_sample_cov = int(st.session_state.get(K("min_sample"), ol.MIN_SAMPLE))
    cov = q.coverage_table(df)
    if not cov.empty:
        st.markdown("##### Sessions per player at each MD code")
        thin_cells = int((cov.drop(columns=["MD"], errors="ignore") < min_sample_cov).to_numpy().sum())
        st.caption(f"Blue cells have at least {min_sample_cov} sessions, enough for an outlier rule. Grey cells "
                   f"({thin_cells} outside match days) have too few: compare them with the squad or blend instead.")
        st.plotly_chart(ch.coverage_heatmap(cov, min_sample_cov), width="stretch", config={"displayModeBar": False})

    st.markdown("##### Summary statistics (before cleaning)")
    summ = q.metric_summary(df, specs, P)
    summ = summ.round({c_: 1 for c_ in ["Blank %", "Mean", "SD", "CV %", "Min", "Q1", "Median", "Q3", "Max", "Skew"]})
    st.dataframe(
        summ, hide_index=True, width="stretch",
        column_config={c_: st.column_config.NumberColumn(format="%.1f") for c_ in ["Blank %", "CV %", "Skew"]}
        | {c_: st.column_config.NumberColumn(format="localized") for c_ in ["Mean", "SD", "Min", "Q1", "Median", "Q3", "Max"]},
    )
    st.caption("CV % = SD ÷ mean: how much the metric varies. Skew far above 0 means a long tail of big values, "
               "typical of HSR and sprint. Zeros, values below 0 and values above the plausible limit are counted here "
               "and explained in step 3.")

    c = st.columns([1, 1])
    with c[0]:
        if md_order:
            pick = st.selectbox("Distribution of", metric_cols, format_func=lambda x: spec_by_col[x].label, key=K("dist_metric"))
            st.plotly_chart(ch.box_by_md(df, pick, md_order, spec_by_col[pick].label, spec_by_col[pick].unit),
                            width="stretch", config={"displayModeBar": False})
    with c[1]:
        if len(dated):
            st.markdown("##### Rows per day")
            st.plotly_chart(ch.sessions_over_time(df[df["_date"] <= today], sorted(match_dates)), width="stretch",
                            config={"displayModeBar": False})
            st.caption("A tall bar is often a session exported twice; a gap is missing uploads.")

# ============================================================================ 3. what needs cleaning

with tabs[2]:
    st.markdown('<p class="kicker">Step 3</p>', unsafe_allow_html=True)
    st.subheader("What needs cleaning, and how much")
    with st.expander("Thresholds used by the checks"):
        T = dict(q.DEFAULT_THRESHOLDS)
        c = st.columns(5)
        T["hdop_max"] = c[0].number_input("HDOP above", 0.5, 10.0, T["hdop_max"], 0.1, key=K("t_hdop"))
        T["sats_min"] = c[1].number_input("Satellites below", 1, 20, int(T["sats_min"]), key=K("t_sats"))
        T["loss_max"] = c[2].number_input("Signal loss above (%)", 0.0, 100.0, T["loss_max"], 0.5, key=K("t_loss"))
        T["fix_min"] = c[3].number_input("Valid fix below (%)", 0.0, 100.0, T["fix_min"], 1.0, key=K("t_fix"))
        T["low_speed_kmh"] = c[4].number_input("Max speed too low (km/h)", 0.0, 25.0, T["low_speed_kmh"], 1.0, key=K("t_low"))
        c = st.columns(5)
        T["dur_min"] = c[0].number_input("Duration under (min)", 0.0, 60.0, T["dur_min"], 1.0, key=K("t_dmin"))
        T["dur_max"] = c[1].number_input("Duration over (min)", 30.0, 1000.0, T["dur_max"], 10.0, key=K("t_dmax"))
        T["mpm_min"] = c[2].number_input("Metres per min under", 0.0, 100.0, T["mpm_min"], 1.0, key=K("t_mmin"))
        T["mpm_max"] = c[3].number_input("Metres per min over", 50.0, 400.0, T["mpm_max"], 5.0, key=K("t_mmax"))
        st.caption("Metric plausibility limits are edited in step 1.")

    issues = q.run_checks(P, specs, T, min_sample=min_sample_cov)
    H = q.health(issues, n_rows)
    to_blank = pd.DataFrame(False, index=df.index, columns=metric_cols)
    for i_ in issues:
        if i_.default_fix == "null_values" and i_.category not in ("Coverage", "Outliers"):
            for col, m_ in i_.cells.items():
                if col in to_blank.columns:
                    to_blank[col] |= m_ & df[col].notna()
    blank_cells = int(to_blank.to_numpy().sum())

    k = st.columns(5)
    k[0].metric("Clean rows", f"{H['score']:.1f}%", help="Rows with no problem to fix or review (coverage notes excluded).")
    k[1].metric("Rows to fix", f"{H['fix']:,}", help="Rows with a problem that has a clear fix: drop or blank a value.")
    k[2].metric("Rows to review", f"{H['review']:,}", help="Rows that need a human look: possible duplicates, poor signal, odd durations.")
    k[3].metric("Values to blank", f"{blank_cells:,}")
    k[4].metric("Checks failed", f"{sum(1 for i_ in issues if i_.category != 'Coverage')}")
    st.plotly_chart(ch.health_bar(H["clean"], H["review"], H["fix"]), width="stretch", config={"displayModeBar": False})

    if not issues:
        st.success("No problems found with the current checks and thresholds.")
    else:
        it = q.issues_table(issues, n_rows)
        st.markdown("##### Rows affected by each check")
        st.plotly_chart(ch.issues_bar(it[it["Category"] != "Coverage"]), width="stretch", config={"displayModeBar": False})
        st.caption("Coverage notes (too few sessions for a rule) are left off the chart: they need pooling, not cleaning.")
        st.markdown("##### What to do about each")
        show = it.drop(columns=["_key"]).copy()
        show["Severity"] = show["Severity"].map(SEV_ICON)
        st.dataframe(show, hide_index=True, width="stretch", height=min(640, 36 * (len(show) + 1) + 4),
                     column_config={"% of rows": st.column_config.NumberColumn(format="%.1f%%"),
                                    "Details": st.column_config.TextColumn(width="large")})

        st.markdown("##### Look at the rows")
        titles = {i_.title: i_ for i_ in issues}
        chosen = st.selectbox("Check", list(titles), key=K("issue_pick"))
        iss = titles[chosen]
        st.markdown(f"<p class='why'><b>Why it matters.</b> {iss.why}<br><b>Suggested fix.</b> {iss.action}"
                    + (f"<br><b>Details.</b> {iss.detail}" if iss.detail else "") + "</p>", unsafe_allow_html=True)
        show_cols = ["_row", "_player", "_date", "_md_label"]
        show_cols += [c_ for c_ in [roles.get("session_type")] if c_]
        show_cols += [c_ for c_ in iss.columns if c_ in df.columns and c_ not in show_cols]
        if iss.key == "poor_signal":
            show_cols += [c_ for c_ in ["_sats", "_hdop", "_loss", "_fix"] if df[c_].notna().any()]
        if iss.key in ("duration_odd", "mpm_odd"):
            show_cols += ["_duration"]
        if iss.key in ("no_date", "future_date") and roles["date"]:
            show_cols.append(roles["date"])
        if iss.key in ("placeholder_text", "unreadable_number"):
            rows_view = raw.loc[iss.rows, iss.columns].copy()
            rows_view.insert(0, "line in file", df.loc[iss.rows, "_row"])
            rows_view.insert(1, "player", df.loc[iss.rows, "_player"])
        else:
            rows_view = df.loc[iss.rows, list(dict.fromkeys(show_cols))].rename(columns={
                "_row": "line in file", "_player": "player", "_date": "date", "_md_label": "MD", "_sats": "satellites",
                "_hdop": "HDOP", "_loss": "signal loss %", "_fix": "valid fix %", "_duration": "duration"})
        st.dataframe(rows_view.head(500), hide_index=True, width="stretch")
        st.download_button("Download these rows", rows_view.to_csv(index=False).encode(), f"rows_{iss.key}.csv", "text/csv",
                           key=K(f"dl_{iss.key}"))

    with st.expander("Blank cells per column (whole file)"):
        st.plotly_chart(ch.missing_bar(raw.replace(r"^\s*$", np.nan, regex=True), list(raw.columns)), width="stretch",
                        config={"displayModeBar": False})

# ---------------------------------------------------------------------------- cleaning plan (shared)

PLAN_ISSUES = [i_ for i_ in issues if i_.category != "Coverage"]


def plan_choice(issue: q.Issue) -> str:
    return st.session_state.get(K(f"fix_{issue.key}"), issue.default_fix)


def judged_frame(apply_quality: bool) -> tuple[pd.DataFrame, pd.Series]:
    """Data the outlier rules see: rows the plan drops are left out, blanked values are blank."""
    work = df.copy()
    eligible = pd.Series(True, index=df.index)
    if not apply_quality:
        return work, eligible
    speed = [s.column for s in specs if s.speed_based]
    for i_ in PLAN_ISSUES:
        fix = plan_choice(i_)
        if fix == "drop_row":
            eligible &= ~i_.rows
        elif fix == "null_values":
            for col, m_ in i_.cells.items():
                if col in work.columns:
                    work.loc[m_, col] = np.nan
        elif fix == "null_speed":
            for col in speed:
                work.loc[i_.rows, col] = np.nan
    return work, eligible


# ============================================================================ 4. outlier lab

with tabs[3]:
    st.markdown('<p class="kicker">Step 4 · Outlier Lab rules</p>', unsafe_allow_html=True)
    st.subheader("Look before you cut")
    st.caption("Each point is one session, grouped by MD code. The shaded band is mean ± 1 SD after the rule. "
               "Scope first, statistics second: modified and return-to-play sessions are left out by their flag, "
               "and no rule runs on fewer sessions than the minimum.")

    has_md = df["_md_label"].notna().any()
    groupings = ["player_md", "squad_md", "player"] if has_md else ["player"]
    box = st.container(border=True)
    with box:
        excl_gk_state = bool(st.session_state.get(K("lab_gk"), True)) and bool(gk_vals)
        gk_players = set(df.loc[df["_is_gk"], "_player"].dropna()) if excl_gk_state else set()
        players = sorted(p_ for p_ in df["_player"].dropna().unique().tolist() if p_ not in gk_players)
        busiest = df[df["_player"].isin(players)]["_player"].value_counts()
        player_opts = (["Squad mean"] if has_md else []) + players
        default_player = busiest.index[0] if len(busiest) else (player_opts[0] if player_opts else None)
        r1 = st.columns([1, 3])
        with r1[0]:
            player = st.selectbox("Player", player_opts, index=opt_index(player_opts, default_player), key=K("lab_player"),
                                  help="Goalkeepers are hidden while 'Leave goalkeepers out' is ticked.")
        with r1[1]:
            rule = st.segmented_control("Rule", list(ol.RULES), default="iqr", format_func=lambda r: ol.RULES[r]["name"],
                                        key=K("lab_rule")) or "iqr"
        r1b = st.columns([1.3, 2.7], vertical_alignment="center")
        with r1b[0]:
            if rule != "none":
                R = ol.RULES[rule]
                kval = st.slider(f"Cut-off · {R['fmt'](R['default'])} is usual", float(R["min"]), float(R["max"]),
                                 float(R["default"]), float(R["step"]), key=K(f"lab_k_{rule}"), format="%.1f")
            else:
                kval = 0.0
        with r1b[1]:
            st.caption((f"**{ol.RULES[rule]['fmt'](kval)}**. " if rule != "none" else "") + ol.RULES[rule]["hint"])

        r2 = st.columns([1.5, 0.7, 1.3])
        with r2[0]:
            grouping = st.radio("Compare each session with", groupings, format_func=lambda g: ol.GROUPINGS[g]["label"],
                                key=K("lab_grouping"), horizontal=True)
        with r2[1]:
            min_sample = int(st.number_input("Min sessions for a rule", 3, 30, ol.MIN_SAMPLE, key=K("min_sample"),
                                             help="No rule runs on a group smaller than this. The Outlier Lab uses 8."))
        with r2[2]:
            scope = st.segmented_control("Judge", ["metric", "td"], default="metric",
                                         format_func=lambda x: "Each metric" if x == "metric" else "Total distance only",
                                         key=K("lab_scope"), disabled=td_spec is None,
                                         help="Total distance only: a session out on total distance is out on every metric.") or "metric"

        r3 = st.columns([1.2, 1.8])
        with r3[0]:
            has_status = bool(roles["status"]) and bool(modified_vals or rtp_vals)
            mod = st.segmented_control("Modified & RTP sessions", ["exclude", "include"], default="exclude",
                                       format_func=lambda x: "Exclude by flag" if x == "exclude" else "Leave in",
                                       key=K("lab_mod"), disabled=not has_status,
                                       help=None if has_status else "Map a participation column in step 1 to use this.") or "exclude"
        with r3[1]:
            src = st.segmented_control("Band from", ["own", "recent", "blend"], default="own",
                                       format_func=lambda x: {"own": "Whole season", "recent": f"Last {ol.RECENT} sessions",
                                                              "blend": "Blend with squad"}[x],
                                       key=K("lab_src"), disabled=player == "Squad mean" or not has_md) or "own"
            src_hint = {
                "own": "The band is the mean ± SD of every kept session at that MD code.",
                "recent": f"Only the {ol.RECENT} most recent kept sessions at each MD code make the band (older points fade). The rule still judges the whole season.",
                "blend": f"Own sessions mixed with the squad's band scaled to the player's level. Weight on own data = n ÷ (n + {ol.K0}): 4 sessions a third, 24 three quarters.",
            }[src]
            st.caption(src_hint)

        r4 = st.columns([2.2, 0.9, 1.6])
        with r4[0]:
            default_codes = [m_ for m_ in md_order if m_ != "MD"] or md_order
            codes = st.pills("MD codes", md_order, selection_mode="multi", default=default_codes, key=K("lab_codes")) if has_md else []
            if has_md and not codes:
                codes = default_codes
        with r4[1]:
            mode = st.segmented_control("Outliers", ["mark", "remove"], default="mark",
                                        format_func=lambda x: "Mark ×" if x == "mark" else "Remove", key=K("lab_mode")) or "mark"
        with r4[2]:
            extras = st.pills("Show", ["Cut-off lines", "Band before", "Squad band"], selection_mode="multi",
                              default=["Cut-off lines", "Band before"], key=K("lab_extras"))
        r5 = st.columns(4)
        with r5[0]:
            excl_gk = st.checkbox("Leave goalkeepers out", value=True, key=K("lab_gk"), disabled=not gk_vals)
        with r5[1]:
            excl_cong = st.checkbox("Leave congested weeks out", value=False, key=K("lab_cong"),
                                    disabled=not df["_congested"].any())
        with r5[2]:
            apply_q = st.checkbox("Ignore what step 3 caught", value=True, key=K("lab_q"),
                                  help="Rows the cleaning plan drops are not judged and blanked values are ignored, so an impossible value cannot widen the band.")
        with r5[3]:
            hold = st.checkbox("Hold out 'this week'", value=False, key=K("lab_hold"),
                               disabled=not len(dated), help="Never judge the week you are reporting on. The band exists to judge it.")
        holdout = None
        if hold and len(dated):
            hd = st.date_input("This week starts on", value=(dated_ok.max() - pd.Timedelta(days=6)).date(), key=K("lab_hold_date"))
            holdout = pd.Timestamp(hd)

    settings = ol.Settings(rule=rule, k=kval, grouping=grouping, min_sample=min_sample, scope=scope,
                           exclude_flagged=(mod == "exclude"), exclude_gk=excl_gk and bool(gk_vals),
                           exclude_congested=excl_cong, md_codes=codes if has_md else None, holdout_from=holdout)
    work, eligible = judged_frame(apply_q)
    td_col = td_spec.column if td_spec else None
    RES = ol.detect(work, metric_cols, settings, td_col, eligible)
    SQ, SQR = ol.detect_squad(work, RES, metric_cols, td_col) if has_md else (pd.DataFrame(), None)
    shown_codes = codes if has_md else ["All days"]
    if not has_md:
        work = work.assign(_md_label="All days")

    is_squad = player == "Squad mean"
    data_v = SQ if is_squad else work
    res_v = SQR if is_squad else RES
    sel = pd.Series(True, index=data_v.index) if is_squad else (work["_player"] == player)

    # issues by row, for "likely data error" verdicts
    row_issues = q.row_issue_labels([i_ for i_ in issues if i_.category not in ("Coverage",)], df.index)

    # ---- summary
    sel_pool = sel & res_v.pool
    total_pts = int(sum(data_v.loc[sel_pool, c_].notna().sum() for c_ in metric_cols))
    out_pts = int(res_v.flags.loc[sel].to_numpy().sum())
    out_sessions = int(res_v.any_out.loc[sel].sum())
    pct = 100 * out_pts / max(total_pts, 1)
    chips = "".join(
        f"<span class='chip{' hit' if res_v.flags.loc[sel, c_].sum() else ''}'>{spec_by_col[c_].label} {int(res_v.flags.loc[sel, c_].sum())}</span>"
        for c_ in metric_cols)
    if total_pts == 0:
        st.info(f"No sessions of {player} are judged under these settings. Check the MD codes, the goalkeeper and "
                "participation options, or the minimum sessions.")
    st.markdown(f"<div class='big'>{out_pts} point{'s' if out_pts != 1 else ''} out<small>{player} · of {total_pts:,} · "
                f"{pct:.1f}% · {out_sessions} session{'s' if out_sessions != 1 else ''}</small></div><div>{chips}</div>",
                unsafe_allow_html=True)

    # ---- charts
    def points_for(metric: str) -> pd.DataFrame:
        recs = []
        cells = sel & data_v["_md_label"].isin(shown_codes if has_md else ["All days"])
        b_used = None
        if src == "recent" and not is_squad:
            kept = cells & res_v.pool & ~res_v.flags[metric] & data_v[metric].notna()
            b_used = set(data_v[kept].sort_values("_date").groupby("_md_label").tail(ol.RECENT).index)
        s_ = spec_by_col[metric]
        for ix, r in data_v[cells & data_v[metric].notna()].iterrows():
            if res_v.current.get(ix, False):
                kind = "cur"
            elif res_v.excluded.get(ix, False):
                kind = "excl"
            elif not res_v.pool.get(ix, False):
                continue
            elif res_v.flags.at[ix, metric]:
                kind = "out"
            else:
                kind = "kept" if b_used is None or ix in b_used else "old"
            lo_, hi_ = res_v.lo.at[ix, metric], res_v.hi.at[ix, metric]
            hov = f"<b>{r['_date']:%d %b %Y} · {r['_md_label']}</b>" if pd.notna(r["_date"]) else f"<b>{r['_md_label']}</b>"
            if kind == "cur":
                hov += " · this week"
            if is_squad:
                hov += f"<br>{int(r['_n'])} players"
            elif r["_status"] != "full":
                hov += f"<br>{'Modified session' if r['_status'] == 'modified' else 'Return-to-play build-up'}"
            hov += f"<br>{s_.label}: <b>{ch.fmt(r[metric], s_.unit)}</b>"
            if kind == "out":
                why = (f"above the cut-off {ch.fmt(hi_, s_.unit)}" if r[metric] > hi_ else f"below the cut-off {ch.fmt(lo_, s_.unit)}") \
                    if pd.notna(hi_) else "out on total distance"
                hov += f"<br><span style='color:{ch.OUT}'>Outlier: {why}</span>"
            if not is_squad and row_issues.get(ix):
                hov += "<br>Data issues: " + "; ".join(row_issues[ix][:3])
            recs.append({"md": r["_md_label"], "value": r[metric], "kind": kind, "date": r["_date"], "hover": hov})
        return pd.DataFrame(recs, columns=["md", "value", "kind", "date", "hover"])

    panels = st.columns(2)
    band_cache: dict[str, pd.DataFrame] = {}
    for n_, metric in enumerate(metric_cols):
        s_ = spec_by_col[metric]
        bands = ol.player_bands(work, RES, metric, player, shown_codes, src, SQ if has_md else None, SQR)
        band_cache[metric] = bands
        pts = points_for(metric)
        fig = ch.outlier_panel(pts, bands, shown_codes, s_.label, s_.unit, show_out=(mode == "mark"),
                               show_fences="Cut-off lines" in extras, show_before="Band before" in extras,
                               show_squad=("Squad band" in extras) and not is_squad and has_md,
                               show_excluded=(mod == "exclude") and not is_squad, blend=(src == "blend" and not is_squad))
        with panels[n_ % 2]:
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=K(f"panel_{metric}"))
    st.caption("○ session · × outlier · ▲ modified / RTP, left out by flag · ● this week (never judged) · "
               "grey band = mean ± 1 SD after the rule · dotted box = band before · dotted orange lines = cut-offs · "
               "blue box = squad band · under each MD code: sessions kept / judged ('too few' = under the minimum, no rule ran)")

    if not is_squad and len(dated):
        with st.expander(f"{player} over time"):
            tm = st.selectbox("Metric", metric_cols, format_func=lambda x: spec_by_col[x].label, key=K("tl_metric"))
            st.plotly_chart(ch.timeline(points_for(tm), spec_by_col[tm].label, spec_by_col[tm].unit), width="stretch",
                            config={"displayModeBar": False})

    # ---- bands table
    if has_md:
        st.markdown("##### The band each player is left with")
        bt_metric = st.pills("Metric", metric_cols, default=metric_cols[min(2, len(metric_cols) - 1)],
                             format_func=lambda x: spec_by_col[x].label, key=K("bt_metric")) or metric_cols[0]
        bt = ol.bands_table(work, RES, bt_metric, shown_codes, src, SQ, SQR)
        st.caption("Mean ± SD per MD code under the settings above, with sessions used and points taken out. "
                   "Spread (CV) shows how much each player's normal week varies. 'too few' = under the minimum, so no rule ran.")
        st.dataframe(bt.style.apply(lambda r: ["background-color: rgba(37,125,224,.10)" if r["Player"] == player else "" for _ in r], axis=1),
                     hide_index=True, width="stretch")

    # ---- rule comparison + outlier sessions
    c = [st.container(), st.container()]
    issue_rows = pd.Series(False, index=df.index)
    for i_ in issues:
        if i_.category in ("Validity", "Consistency", "Uniqueness", "Signal quality") and i_.key not in ("missing_metric", "placeholder_text"):
            issue_rows |= i_.rows
    with c[0]:
        st.markdown(f"##### Every rule at its usual cut-off · {player}")
        st.caption("Same settings as above. 'With a data issue' = the session also failed a check in step 3 (signal, "
                   "duplicate, impossible value…), so it is probably an error. 'Statistical only' = nothing else wrong: "
                   "check it, it may be a real big or small session.")
        comp = []
        for r_, kk in ol.COMPARE:
            s2 = ol.Settings(**{**settings.__dict__, "rule": r_, "k": kk})
            if is_squad:
                x = ol.detect(SQ, metric_cols, ol.Settings(**{**s2.__dict__, "grouping": "squad_md", "exclude_flagged": False, "exclude_gk": False}), td_col)
                sess = x.any_out
                comp.append({"Rule": ol.rule_label(r_, kk), "Points out": int(x.flags.to_numpy().sum()), "Sessions out": int(sess.sum()),
                             "With a data issue": None, "Statistical only": None})
            else:
                x = ol.detect(work, metric_cols, s2, td_col, eligible)
                sess = x.any_out & sel
                with_issue = int((sess & issue_rows).sum())
                comp.append({"Rule": ol.rule_label(r_, kk), "Points out": int(x.flags.loc[sel].to_numpy().sum()),
                             "Sessions out": int(sess.sum()), "With a data issue": with_issue,
                             "Statistical only": int(sess.sum()) - with_issue})
        comp_df = pd.DataFrame(comp)
        current_label = ol.rule_label(rule, kval)
        st.dataframe(comp_df.style.apply(lambda r: ["background-color: rgba(37,125,224,.10)" if r["Rule"] == current_label else "" for _ in r], axis=1),
                     hide_index=True, width="stretch")
    with c[1]:
        st.markdown(f"##### Outlier sessions · {player} · {current_label}")
        out_ix = res_v.any_out[res_v.any_out & sel].index
        recs = []
        for ix in out_ix:
            r = data_v.loc[ix]
            hits = [f"{spec_by_col[c_].label} {ch.fmt(r[c_], spec_by_col[c_].unit)}" for c_ in metric_cols if res_v.flags.at[ix, c_]]
            rec = {"Date": r["_date"], "MD": r["_md_label"], "Out on": ", ".join(hits)}
            if not is_squad:
                labels = row_issues.get(ix) or []
                rec["Data issues"] = "; ".join(labels)
                rec["Verdict"] = "Likely data error" if issue_rows.get(ix, False) else ("Modified / RTP" if r["_status"] != "full" else "Check: could be real")
            recs.append(rec)
        if recs:
            st.dataframe(pd.DataFrame(recs).sort_values("Date"), hide_index=True, width="stretch",
                         column_config={"Date": st.column_config.DateColumn(format="D MMM YYYY")})
        else:
            st.info("No session is out under this rule.")

    with st.expander("What each rule is really doing, and the checklist"):
        g = st.columns(2)
        notes = [
            ("Avoid as default", "Beyond k SD", "The outlier inflates the very SD it is judged against, so a big error can hide itself. With 10 to 20 points a column, one bad session can double the SD."),
            ("What the Outlier Lab uses", "Box-plot, 1.5 × IQR, per player", "Fences come from the middle half of the player's own column, so they follow their spread: tight for a centre-back, wide for a winger. Only runs once a column has 8 sessions."),
            ("Avoid on small numbers", "Median ± %", "One percentage for every player and metric. On a 15 m MD-2 sprint median, ± 50% is a 7 to 22 m window, and half of a normal winger's sessions fail it."),
            ("Avoid", "Percentile trim", "Always removes about 2k% of every column. With 12 sessions it removes a session at each end whether anything went wrong or not."),
            ("Robust alternative", "Robust z (MAD)", "Median ± k × 1.4826 × MAD. Like the box-plot rule, one wild value barely moves it. Stops when more than half the values are identical."),
            ("For thin columns", "Blend with the squad", "Under 8 sessions, borrow the squad's shape scaled to the player's level. With 4 sessions the band is a third their own; by 24 it is three quarters."),
        ]
        for n_, (verdict, title, text) in enumerate(notes):
            with g[n_ % 2]:
                st.markdown(f"**{title}** · _{verdict}_  \n<span class='why'>{text}</span>", unsafe_allow_html=True)
        st.markdown("""
**The checklist**
- **Scope first, statistics second.** Remove modified and return-to-play sessions by their flag before any rule runs.
- **Judge each player against themselves, on each metric.** A faulty unit shows on one player's sprint and nowhere in the squad mean.
- **Never judge the week you are reporting on.** The band exists to judge it.
- **No rule under 8 sessions.** Blend with the squad's shape instead of trusting quartiles of five points.
- **Mark first, remove second.** Every flagged session gets a reason (error or real) before it leaves the band.
- **Report each player's spread with their band.** ± 40 m of sprint means something different for a centre-back and a winger.
""")

# ============================================================================ 5. clean & export

with tabs[4]:
    st.markdown('<p class="kicker">Step 5</p>', unsafe_allow_html=True)
    st.subheader("Choose a fix for each problem, then download")
    st.caption("Nothing in your original file changes. Defaults follow the suggested fixes; outliers are only flagged "
               "unless you choose otherwise.")

    out_issue = cl.outlier_issue(RES, ol.rule_label(rule, kval) + (" per player per MD code" if grouping == "player_md" else ""))
    plan_issues = PLAN_ISSUES + ([out_issue] if out_issue.n else [])
    plan: dict[str, str] = {}
    hdr = st.columns([3.2, 1, 0.8, 2.4])
    hdr[0].markdown("**Problem**")
    hdr[1].markdown("**Severity**")
    hdr[2].markdown("**Rows**")
    hdr[3].markdown("**What to do**")
    for i_ in plan_issues:
        row = st.columns([3.2, 1, 0.8, 2.4], vertical_alignment="center")
        row[0].markdown(f"{i_.title}  \n<span class='why'>{i_.category}</span>", unsafe_allow_html=True)
        row[1].markdown(SEV_ICON[q.SEVERITY_LABEL[i_.severity]])
        row[2].markdown(f"{i_.n:,}")
        plan[i_.key] = row[3].selectbox("fix", i_.fixes, index=i_.fixes.index(i_.default_fix), key=K(f"fix_{i_.key}"),
                                        format_func=lambda f: q.FIX_LABEL[f], label_visibility="collapsed")

    OUTC = cl.apply_plan(df, P.original_columns, specs, plan_issues, plan)
    st.divider()
    k = st.columns(4)
    k[0].metric("Rows kept", f"{len(OUTC.cleaned):,}", delta=f"-{int(OUTC.dropped.sum()):,}" if OUTC.dropped.any() else None,
                delta_color="off")
    k[1].metric("Rows dropped", f"{int(OUTC.dropped.sum()):,}")
    n_blanked = int((OUTC.blanked & df[metric_cols].notna()).to_numpy().sum())
    k[2].metric("Values blanked", f"{n_blanked:,}", help="Numbers replaced by a blank. Placeholder text such as N/A was already blank and is not counted.")
    k[3].metric("Rows flagged for review", f"{int((OUTC.audit['dq_action'] == 'kept, flagged').sum()):,}")

    ba = cl.before_after(df, OUTC, specs).round(1)
    st.markdown("##### Before and after")
    st.dataframe(ba, hide_index=True, width="stretch",
                 column_config={c_: st.column_config.NumberColumn(format="localized") for c_ in ba.columns if c_ not in ("Metric",)})

    st.markdown("##### Cleaned data")
    st.dataframe(OUTC.cleaned.head(300), hide_index=True, width="stretch")
    st.caption("Added columns: source_line (line in your file), md_code, days to/since a match and congested week (when worked "
               "out from fixtures), participation_flag, dq_issues (every check the row failed) and dq_values_blanked.")

    stem = Path(file_name).stem
    issues_out = q.issues_table(issues, n_rows).drop(columns=["_key"])
    bands_sheet = ol.bands_table(work, RES, metric_cols[0], shown_codes, src, SQ, SQR) if has_md else pd.DataFrame()
    settings_sheet = pd.DataFrame([
        {"Setting": "Outlier rule", "Value": ol.rule_label(rule, kval)},
        {"Setting": "Compared within", "Value": ol.GROUPINGS[grouping]["label"]},
        {"Setting": "Minimum sessions for a rule", "Value": min_sample},
        {"Setting": "Judge", "Value": "Each metric" if scope == "metric" else "Total distance only"},
        {"Setting": "Modified / RTP", "Value": "Excluded by flag" if mod == "exclude" else "Left in"},
        {"Setting": "MD codes", "Value": ", ".join(shown_codes)},
        {"Setting": "MD code source", "Value": "Fixture list" if (P.has_schedule_md and (md_source == "schedule" or not P.has_file_md)) else "File column"},
        {"Setting": "Match dates", "Value": ", ".join(sorted(match_dates))},
    ] + [{"Setting": f"Limit · {s.label}", "Value": f"{s.lo} to {s.hi} {s.unit}"} for s in specs]
      + [{"Setting": f"Threshold · {k_}", "Value": v_} for k_, v_ in T.items()])

    c = st.columns(4)
    c[0].download_button("Cleaned data (CSV)", OUTC.cleaned.to_csv(index=False).encode(), f"{stem}_cleaned.csv", "text/csv",
                         type="primary", width="stretch")
    c[1].download_button("All rows with flags (CSV)", OUTC.audit.to_csv(index=False).encode(), f"{stem}_audit.csv", "text/csv",
                         width="stretch")
    c[2].download_button(
        "Workbook (Excel)",
        cl.to_excel({"Cleaned data": OUTC.cleaned, "All rows + flags": OUTC.audit, "Issues": issues_out,
                     "Cleaning log": OUTC.log, f"Bands {spec_by_col[metric_cols[0]].label}"[:31]: bands_sheet,
                     "Settings": settings_sheet.astype(str)}),
        f"{stem}_cleaning.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    def md_table(frame: pd.DataFrame) -> str:
        if frame.empty:
            return "_none_"
        head = "| " + " | ".join(map(str, frame.columns)) + " |"
        sep = "| " + " | ".join("---" for _ in frame.columns) + " |"
        body = ["| " + " | ".join(str(v) for v in r) + " |" for r in frame.itertuples(index=False)]
        return "\n".join([head, sep, *body])

    report_txt = "\n".join([
        f"# Cleaning report: {file_name}", "",
        f"- Rows in file: {n_rows:,}", f"- Rows kept: {len(OUTC.cleaned):,}", f"- Rows dropped: {int(OUTC.dropped.sum()):,}",
        f"- Values blanked: {n_blanked:,}", f"- Clean rows before any fix: {H['score']:.1f}%", "",
        "## Actions", "", md_table(OUTC.log), "", "## Settings", "", md_table(settings_sheet.astype(str)), ""])
    c[3].download_button("Cleaning log (Markdown)", report_txt.encode(), f"{stem}_cleaning_log.md", "text/markdown", width="stretch")

    with st.expander("Cleaning log"):
        st.dataframe(OUTC.log, hide_index=True, width="stretch")

st.caption("GPS Data Quality Explorer · Thresholds and limits are illustrative: validate them against your GPS system, "
           "metric definitions and squad before operational use. A flagged value is a prompt to check, not a reason to delete.")
