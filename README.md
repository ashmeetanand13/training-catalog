# GPS Data Quality Explorer

A Streamlit app for football GPS data. You upload a session export in whatever format your system produces, and the app does four things:

- It works out each session's MD code from the dates and your match schedule.
- It shows what data you have.
- It shows how much of it needs cleaning, and what.
- It finds statistical outliers using the rules from the Outlier Lab.

It never deletes anything on its own. You choose a fix for each problem, then download the cleaned file together with an audit trail.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. To try it without your own data, pick a demo in the sidebar:

| Demo | What it is |
|---|---|
| **Demo: messy season** | `sample_data/demo_season_messy.csv`: a synthetic season with 18 players and about 2,100 rows. Problems are planted on purpose (see *Demo data* below). It comes with a fixture list, `sample_data/demo_fixtures.csv`. |
| **Demo: training block** | `synthetic_gps_training_dataset.csv`: the original 211-row demo file. It already has an MD column. |

## The five steps

### 1 · Columns & schedule
- **Reading the file.** CSV, TSV, TXT, Excel (`.xlsx`, `.xlsm`, `.xls`), JSON and Parquet are all accepted.
  - Excel: you choose the sheet.
  - Text files: the delimiter (`,` `;` tab `|`) and the encoding are detected for you.
  - Header row: if your export has title lines above it, the header row is found for you. You can override it.
- **Column roles.** The app guesses which column is the player, the date, the MD code, the session type, participation, position, duration and device. It also looks for GPS signal columns: satellites, HDOP, signal loss and valid fix %. Change any guess with the dropdowns.
- **Metrics.** Every numeric column is offered as a metric. Each metric is given a type (total distance, HSR, sprint, accelerations, max speed, player load and so on), and the type sets the plausible range.
  - Values written as text are converted: `1,234`, `1.234,5`, `N/A`, `-`, `12 m` and so on.
  - Units in m/s or km are picked up.
  - You can edit the label, unit and limits in the table.
- **Participation.** Choose which values mean modified or RTP, and which positions are goalkeepers.
- **Match schedule.** There are two ways to get MD codes:
  - Use the MD column in the file.
  - Work them out from match dates. Paste the dates, upload a fixture file, or use the rows whose session type means a match.

  If the file has an MD column and you also give match dates, the file's codes are checked against the fixtures.

  How codes are assigned:
  - A session on a match date is **MD**.
  - Up to *n* days after a game (default 2), a session is **MD+1** or **MD+2**, as long as it is nearer that game than the next one.
  - Any other session is **MD-1** to **MD-7** before the next game.
  - Weeks with games less than 6 days apart are marked as congested.

### 2 · What you have
- Counts of rows, players, session days, the date range and the metrics found.
- A heat map of sessions per player per MD code, so thin cells show up.
- Summary statistics for each metric: count, blank %, mean, SD, CV, min, quartiles, max, skew, zeros, values below 0 and values above the limit.
- Box plots by MD code.
- Rows per day, with match days marked.

### 3 · What needs cleaning
The app gives a health score (% of rows with no problems) plus counts of rows to fix, rows to review and values to blank. It then lists every check that failed, with its severity, the rows affected and why it matters. You can drill into any check to see the exact rows and download them.

| Category | Checks |
|---|---|
| Completeness | empty rows, missing player, missing or unreadable date, blank metric values |
| Validity | date in the future, placeholder text, text that is not a number, negative values, above the plausible maximum, zero total distance, max speed too low for the distance, implausible duration |
| Consistency | HSR > total distance, sprint > HSR, distance per minute out of range |
| Uniqueness | exact duplicate rows, same player on the same day, identical numbers on different days |
| Signal quality | poor GPS signal (HDOP, satellites, signal loss, valid fix) |
| Schedule | MD code unreadable, MD code disagrees with the fixture list, no MD code, session type says match but code is not MD |
| Coverage | a player at an MD code with fewer than the minimum number of sessions |

You can change every threshold (HDOP, satellites, duration, metres per minute and so on) under **Thresholds**.

### 4 · Outlier lab
This is a port of the Outlier Lab artifact. Outliers are judged within each group, and the defaults are the same as in the artifact:

- Groups are **each player at each MD code**, using the **box-plot rule at 1.5 × IQR**.
- A group needs at least 8 sessions to be judged.
- Modified and RTP sessions are left out.
- Goalkeepers are left out.
- Sessions in "this week" can be held out, so they are never judged.
- Outliers are marked first, and removed only if you choose to.

| Rule | Outlier means |
|---|---|
| Beyond k SD | more than k standard deviations from the mean |
| Box-plot (IQR) | below Q1 − k·IQR or above Q3 + k·IQR |
| Median ± % | more than k % away from the median |
| Percentile trim | in the bottom or top k % |
| Robust z (MAD) | more than k robust SDs from the median (1.4826 × MAD) |

Other settings you can change:
- Grouping: player × MD, squad × MD, or player across all days.
- Which sessions the bands are built from.
- Which MD codes are shown.
- Whether to skip congested weeks.
- Whether to ignore rows already caught by step 3.

What you see:
- **Charts.** One chart per metric. The band is drawn before and after outliers are removed, along with the fences and the squad band. Outliers are shown as an orange ×, modified/RTP sessions as an aqua ▲, and this week's sessions as a blue ●.
- **Bands table.** The bands for every player.
- **Rule comparison.** How many points each rule would remove at its usual cut-off.
- **Outlier sessions.** A list of outlier sessions, showing whether each one also has a data-quality problem (likely an error) or is only statistically unusual (it may be a genuine big session).

### 5 · Clean & export
You choose a fix for each issue:
- drop the rows
- blank the bad values
- blank only the speed metrics
- keep them and flag them for review

Outliers default to **keep and flag**. The app then shows a before/after table and lets you download:

- `<file>_cleaned.csv`: the rows you kept. Columns are added for the MD code, days to the next match, days since the last match, congested week, participation, the issues found on that row and the values that were blanked.
- `<file>_audit.csv`: every original row with its flags and the action taken.
- `<file>_cleaning.xlsx`, an Excel workbook with these sheets: cleaned data, all rows with flags, issues, cleaning log, bands and settings.
- `<file>_cleaning_log.md`, a Markdown cleaning log you can paste into a report.

## Demo data

`python scripts/make_demo_data.py` rebuilds `sample_data/`. The generator is seeded, so the files come out the same every time. Everything in them is simulated: there is no club or player data.

**Problems planted in the messy season:**

File format:
- Three title lines above the header.
- Day-first dates.
- No MD column.

Whole-session problems:
- A drill export duplicated on an MD-2, so everyone shows ×1.95.
- A GPS dropout on an MD-1 for 6 players.
- A faulty unit on one winger, giving sprint ×3.6.
- A whole session exported twice.

Row-level problems:
- Placeholder text.
- Thousands separators.
- Blank values.
- Negative distances and zero distances.
- HSR greater than total distance.
- Sprint greater than HSR.
- A speed channel failure (max speed 2.1 km/h).
- A unit left recording for 612 minutes.
- Missing players.
- A 2027 typo and 31/02/2026 among the dates.
- A copied row.

**The cup tie.** The fixture list includes a cup tie that has no GPS match file. MD codes worked out from the session file alone are wrong around it, and they come out right once the fixture list is added.

## Project layout

```
app.py                  Streamlit app (the five tabs)
gpsq/
  loader.py             read any file: sheets, header row, delimiter, encoding
  mapping.py            column-role guessing, metric types, number/date parsing
  schedule.py           MD-code parsing and MD codes from fixture dates
  prepare.py            builds the working table from the file + mapping
  quality.py            the data-quality checks and health summary
  outliers.py           Outlier Lab rules, grouping, bands, squad comparison
  cleaning.py           applies the chosen fixes, builds the exports
  charts.py             Plotly figures
scripts/make_demo_data.py
sample_data/            demo season + fixture list
legacy/app_v1.py        the previous single-file version of the app, kept for reference
.streamlit/config.toml  theme and upload limit (200 MB)
```

To run the old version: `streamlit run legacy/app_v1.py`.

## Deploying on Streamlit Community Cloud
1. Put the folder in a GitHub repository. Leave out `.venv/`.
2. At https://share.streamlit.io choose **Create app**, pick the repository and set `app.py` as the entry point.
3. Uploaded files are held in memory for that session only. Before sharing a public link, think about whether your GPS data should be uploaded to a hosted app at all.

## Important
The thresholds, plausible ranges and outlier rules are reasonable starting points. They are not validated standards for your system or squad, so adjust them to your device, your metric definitions and your squad.

A flagged session is something to review. It is not proof of an error: a genuine big session can be a statistical outlier. Check flagged rows against the raw traces, device metadata and session context before you remove anything.
