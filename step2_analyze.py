#!/usr/bin/env python3
"""
Step 2 — Comprehensive analysis + local dashboard.

Reads ONLY the de-identified output of step 1 and produces:

    <output>/dashboard.html          interactive local dashboard (open in browser)
    <output>/analysis_summary.json   compact stats used by step 3 (LLM suggestions)

Requires >= MIN_DAYS (90) days between first and last record so the analysis
is meaningful; otherwise it exits with a clear message.

Analysis domains (each only rendered when data exists):
  - Activity   : steps, distance, active energy, exercise minutes, trends,
                 weekday patterns, workout types & times
  - Heart      : resting HR, HRV (SDNN), walking HR, VO2max
  - Sleep      : nightly duration, stages, efficiency, bed/wake times,
                 consistency, month-to-month trend
  - Body       : weight, BMI, body fat, body/basal/wrist temperature,
                 respiratory rate, blood oxygen
  - Cycle      : menstrual cycle detection, cycle/period lengths, basal body
                 temperature by cycle day, phase-based averages (if present)
  - Interactions (the point of this skill — metrics are analyzed TOGETHER):
      * exercise volume vs same-night sleep duration/efficiency
      * workout time-of-day (morning/afternoon/evening) vs sleep
      * workout type vs sleep
      * activity vs resting heart rate / HRV (weekly)
      * sleep vs next-day HRV (recovery)
      * cycle phase vs sleep, HRV, resting HR, temperature, exercise
      * correlation matrix across all daily metrics

Charts are rendered with plotly.js loaded from its CDN, so the figure JSON is
built here with pandas/numpy only — no plotting library needed in Python.
(Viewing the dashboard needs an internet connection the first time so the
browser can fetch plotly.js; your health data itself never leaves the file.)

Usage:
    python step2_analyze.py --input deidentified/ --output analysis/
"""

import argparse
import json
import os
import uuid

import numpy as np
import pandas as pd

MIN_DAYS = 90    # minimum data span (days) required for a meaningful analysis
MIN_CORR_N = 10  # minimum paired observations before a correlation is reported
PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"

# Map raw HK identifiers -> short names used everywhere below.
QUANTITY_TYPES = {
    "HKQuantityTypeIdentifierStepCount": "steps",
    "HKQuantityTypeIdentifierDistanceWalkingRunning": "distance_km",
    "HKQuantityTypeIdentifierActiveEnergyBurned": "active_energy",
    "HKQuantityTypeIdentifierBasalEnergyBurned": "basal_energy",
    "HKQuantityTypeIdentifierAppleExerciseTime": "exercise_min",
    "HKQuantityTypeIdentifierFlightsClimbed": "flights",
    "HKQuantityTypeIdentifierHeartRate": "heart_rate",
    "HKQuantityTypeIdentifierRestingHeartRate": "resting_hr",
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv",
    "HKQuantityTypeIdentifierWalkingHeartRateAverage": "walking_hr",
    "HKQuantityTypeIdentifierBodyMass": "weight_kg",
    "HKQuantityTypeIdentifierBodyMassIndex": "bmi",
    "HKQuantityTypeIdentifierBodyFatPercentage": "body_fat",
    "HKQuantityTypeIdentifierBodyTemperature": "body_temp",
    "HKQuantityTypeIdentifierBasalBodyTemperature": "basal_temp",
    "HKQuantityTypeIdentifierAppleSleepingWristTemperature": "wrist_temp",
    "HKQuantityTypeIdentifierRespiratoryRate": "resp_rate",
    "HKQuantityTypeIdentifierOxygenSaturation": "spo2",
    "HKQuantityTypeIdentifierVO2Max": "vo2max",
}
# How each metric aggregates to one value per day.
DAILY_AGG = {
    "steps": "sum", "distance_km": "sum", "active_energy": "sum",
    "basal_energy": "sum", "exercise_min": "sum", "flights": "sum",
    "heart_rate": "mean", "resting_hr": "mean", "hrv": "mean",
    "walking_hr": "mean", "weight_kg": "mean", "bmi": "mean",
    "body_fat": "mean", "body_temp": "mean", "basal_temp": "mean",
    "wrist_temp": "mean", "resp_rate": "mean", "spo2": "mean", "vo2max": "mean",
}
SLEEP_TYPE = "HKCategoryTypeIdentifierSleepAnalysis"
FLOW_TYPE = "HKCategoryTypeIdentifierMenstrualFlow"

PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2",
           "#EECA3B", "#B279A2", "#FF9DA6"]


class InsufficientDataError(Exception):
    """Raised when the export spans less than MIN_DAYS days."""


# ---------------------------------------------------------------------------
# Loading & daily aggregation
# ---------------------------------------------------------------------------

def _parse_local(series: pd.Series) -> pd.Series:
    """Parse Apple timestamps ('2026-01-05 07:30:00 -0800') keeping LOCAL
    clock time (offset stripped). Local time is what matters for bedtimes,
    time-of-day analysis, and day bucketing."""
    return pd.to_datetime(series.astype(str).str.slice(0, 19),
                          format="%Y-%m-%d %H:%M:%S", errors="coerce")


def load_data(input_dir: str, min_days: int = MIN_DAYS) -> dict:
    """Load step-1 outputs into typed DataFrames. Enforces the day threshold."""
    rec_path = os.path.join(input_dir, "records.csv")
    if not os.path.exists(rec_path):
        raise SystemExit(f"ERROR: {rec_path} not found. Run step1_deidentify.py first "
                         "and point --input at its output folder.")
    records = pd.read_csv(rec_path, dtype=str).fillna("")
    if records.empty:
        raise InsufficientDataError("records.csv is empty — nothing to analyze.")

    records["start"] = _parse_local(records["startDate"])
    records["end"] = _parse_local(records["endDate"])
    records = records.dropna(subset=["start"]).copy()
    if records.empty:
        raise InsufficientDataError("no records with valid dates found.")
    records.loc[records["end"].isna(), "end"] = records["start"]
    records["num_value"] = pd.to_numeric(records["value"], errors="coerce")

    span_days = (records["start"].max() - records["start"].min()).days
    if span_days < min_days:
        raise InsufficientDataError(
            f"Your export spans only {span_days} days of data; at least {min_days} days "
            "(~3 months) are required for a meaningful analysis. Keep collecting "
            "data and re-run later.")

    profile = {}
    ppath = os.path.join(input_dir, "profile.json")
    if os.path.exists(ppath):
        with open(ppath, encoding="utf-8") as f:
            profile = json.load(f)

    workouts = pd.DataFrame()
    wpath = os.path.join(input_dir, "workouts.csv")
    if os.path.exists(wpath):
        workouts = pd.read_csv(wpath, dtype=str).fillna("")
        if not workouts.empty:
            workouts["start"] = _parse_local(workouts["startDate"])
            workouts["end"] = _parse_local(workouts["endDate"])
            workouts = workouts.dropna(subset=["start"]).copy()
            workouts["duration_min"] = pd.to_numeric(workouts["duration"], errors="coerce")
            workouts["distance"] = pd.to_numeric(workouts.get("totalDistance"), errors="coerce")
            workouts["energy"] = pd.to_numeric(workouts.get("totalEnergyBurned"), errors="coerce")
            workouts["activity"] = (workouts["workoutActivityType"]
                                    .str.replace("HKWorkoutActivityType", "", regex=False))
            # zero/blank-duration entries carry no signal
            workouts = workouts[workouts["duration_min"].fillna(0) > 0]
            workouts["date"] = workouts["start"].dt.date
            workouts["start_hour"] = workouts["start"].dt.hour

    return {"records": records, "workouts": workouts, "profile": profile,
            "span_days": span_days}


def merge_intervals(intervals):
    """Union of (start, end) intervals -> total non-overlapping hours.
    Prevents double counting when both iPhone and Watch log the same sleep."""
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    total, cur_s, cur_e = 0.0, intervals[0][0], intervals[0][1]
    for s, e in intervals[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += (cur_e - cur_s).total_seconds()
            cur_s, cur_e = s, e
    total += (cur_e - cur_s).total_seconds()
    return total / 3600.0


def build_daily(records: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar day with every available metric.

    Duplicate handling: 'sum' metrics (steps etc.) are logged by multiple
    sources (iPhone + Watch); summing everything double counts. Per Apple's
    own priority approach we keep, per day, the source reporting the LARGEST
    total. 'mean' metrics simply average across sources.
    """
    df = records[records["type"].isin(QUANTITY_TYPES)].copy()
    if df.empty:
        return pd.DataFrame()
    df = df.dropna(subset=["num_value"])
    df["metric"] = df["type"].map(QUANTITY_TYPES)
    df["date"] = df["start"].dt.normalize()

    frames = []
    for metric, grp in df.groupby("metric"):
        if DAILY_AGG[metric] == "sum":
            per_src = grp.groupby(["date", "source"])["num_value"].sum().reset_index()
            daily = per_src.groupby("date")["num_value"].max()  # best source per day
        else:
            daily = grp.groupby("date")["num_value"].mean()
        frames.append(daily.rename(metric))
    daily = pd.concat(frames, axis=1).sort_index()
    daily.index.name = "date"
    # SpO2 is exported as a fraction (0.97) — convert to %
    if "spo2" in daily and daily["spo2"].max() <= 1.5:
        daily["spo2"] = daily["spo2"] * 100
    return daily


def build_sleep(records: pd.DataFrame) -> pd.DataFrame:
    """One row per NIGHT. Nights are bucketed noon-to-noon: a session starting
    23:00 Jan 1 and one starting 01:30 Jan 2 both belong to 'night of Jan 1'."""
    sl = records[records["type"] == SLEEP_TYPE].copy()
    if sl.empty:
        return pd.DataFrame()
    sl["night"] = (sl["start"] - pd.Timedelta(hours=12)).dt.normalize()

    def val_bucket(v):
        v = str(v)
        if "InBed" in v:
            return "in_bed"
        if "Awake" in v:
            return "awake"
        if "Deep" in v:
            return "deep"
        if "REM" in v:
            return "rem"
        if "Asleep" in v or "Core" in v:  # AsleepCore/Unspecified/legacy Asleep
            return "asleep"
        return "other"

    sl["bucket"] = sl["value"].map(val_bucket)
    rows = []
    for night, grp in sl.groupby("night"):
        ivs = {b: [(r.start, r.end) for r in grp[grp["bucket"] == b].itertuples()
                   if r.end > r.start]
               for b in ("in_bed", "asleep", "deep", "rem", "awake")}
        asleep_all = ivs["asleep"] + ivs["deep"] + ivs["rem"]
        asleep_h = merge_intervals(asleep_all)
        in_bed_h = merge_intervals(ivs["in_bed"]) or merge_intervals(
            asleep_all + ivs["awake"])
        stages = bool(ivs["deep"] or ivs["rem"])
        if asleep_h == 0 and in_bed_h > 0:
            asleep_h = in_bed_h * 0.9  # phone-only 'InBed' data: estimate
        starts, ends = grp["start"].min(), grp["end"].max()
        rows.append({
            "night": night,
            "asleep_h": round(asleep_h, 2),
            "in_bed_h": round(in_bed_h, 2),
            "deep_h": round(merge_intervals(ivs["deep"]), 2),
            "rem_h": round(merge_intervals(ivs["rem"]), 2),
            "awake_h": round(merge_intervals(ivs["awake"]), 2),
            "efficiency": round(min(asleep_h / in_bed_h, 1.0), 3) if in_bed_h else np.nan,
            # bedtime as hours after midnight of the night's date; 23:30 -> 23.5,
            # 01:00 next day -> 25.0 (monotonic across midnight)
            "bed_hour": (starts - night).total_seconds() / 3600,
            "wake_hour": ends.hour + ends.minute / 60,
            "stages_recorded": stages,
        })
    sleep = pd.DataFrame(rows).set_index("night").sort_index()
    # Drop implausible nights (bad/merged data): keep 0.5h..16h asleep
    return sleep[(sleep["asleep_h"] >= 0.5) & (sleep["asleep_h"] <= 16)]


def build_cycles(records: pd.DataFrame) -> dict:
    """Detect menstrual cycles from flow records.

    Cycle start = flow day flagged HKMenstrualCycleStart=1 in metadata, or a
    flow day >= 10 days after the previous flow day (fallback).
    Returns {} when no flow data exists (e.g., male users).
    """
    fl = records[records["type"] == FLOW_TYPE].copy()
    if fl.empty:
        return {}
    # exclude explicit 'no flow' entries
    fl = fl[~fl["value"].astype(str).str.endswith("FlowNone")]
    if fl.empty:
        return {}
    fl["date"] = fl["start"].dt.normalize()
    fl = fl.sort_values("date").drop_duplicates("date")
    days = list(fl["date"])
    meta_start = list(fl["metadata"].astype(str).str.contains("MenstrualCycleStart=1"))

    starts, prev = [], None
    for i, d in enumerate(days):
        if meta_start[i] or prev is None or (d - prev).days >= 10:
            starts.append(d)
        prev = d
    cycles = []
    for i, s in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else None
        period_days = [d for d in days if s <= d and (nxt is None or d < nxt)
                       and (d - s).days < 10]
        cycles.append({
            "start": s,
            "cycle_len": (nxt - s).days if nxt is not None else None,
            "period_len": ((max(period_days) - s).days + 1) if period_days else 1,
        })
    complete = [c for c in cycles if c["cycle_len"]]
    return {"flow_days": days, "cycles": cycles,
            "median_cycle_len": (int(np.median([c["cycle_len"] for c in complete]))
                                 if complete else None)}


def add_cycle_phase(daily: pd.DataFrame, cycle_info: dict) -> pd.DataFrame:
    """Annotate each day with cycle_day and phase (menstrual/follicular/luteal)."""
    if not cycle_info or daily.empty:
        return daily
    daily = daily.copy()
    daily["cycle_day"] = np.nan
    daily["phase"] = None
    med = cycle_info["median_cycle_len"] or 28
    for c in cycle_info["cycles"]:
        length = c["cycle_len"] or med
        end = c["start"] + pd.Timedelta(days=length - 1)
        mask = (daily.index >= c["start"]) & (daily.index <= end)
        if not mask.any():
            continue
        cd = (daily.index[mask] - c["start"]).days + 1
        daily.loc[mask, "cycle_day"] = cd
        # Phases: menstrual = period days; luteal = last 14 days; rest = follicular
        luteal_start = max(length - 14 + 1, c["period_len"] + 1)
        daily.loc[mask, "phase"] = np.where(
            cd <= c["period_len"], "menstrual",
            np.where(cd >= luteal_start, "luteal", "follicular"))
    return daily


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def safe_corr(x: pd.Series, y: pd.Series):
    """Spearman correlation with minimum-n and variance guards.
    Returns (r, n) or None when the correlation would be meaningless."""
    df = pd.concat([x, y], axis=1).dropna()
    if len(df) < MIN_CORR_N or df.iloc[:, 0].nunique() < 3 or df.iloc[:, 1].nunique() < 3:
        return None
    # Spearman = Pearson on ranks (avoids the scipy dependency)
    r = df.iloc[:, 0].rank().corr(df.iloc[:, 1].rank())
    return (round(float(r), 3), len(df)) if pd.notna(r) else None


def monthly_table(daily: pd.DataFrame, cols) -> pd.DataFrame:
    cols = [c for c in cols if c in daily.columns]
    if not cols:
        return pd.DataFrame()
    return daily[cols].resample("MS").mean().round(1)


# ---------------------------------------------------------------------------
# Figure builder: emits plotly.js JSON (no Python plotting dependency)
# ---------------------------------------------------------------------------

def _clean(vals):
    """Convert pandas/numpy values into JSON-safe python (NaN -> None)."""
    out = []
    for v in vals:
        if isinstance(v, (pd.Timestamp, np.datetime64)):
            out.append(pd.Timestamp(v).strftime("%Y-%m-%d"))
        elif v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT:
            out.append(None)
        elif isinstance(v, (np.integer,)):
            out.append(int(v))
        elif isinstance(v, (np.floating, float)):
            out.append(round(float(v), 4))
        else:
            out.append(v)
    return out


def trace(kind, x=None, y=None, name=None, color=None, **kw):
    t = {"type": kind}
    if x is not None:
        t["x"] = _clean(x)
    if y is not None:
        t["y"] = _clean(y)
    if name:
        t["name"] = name
    if color:
        if kind == "scatter":
            t.setdefault("line", {})["color"] = color
            t.setdefault("marker", {})["color"] = color
        else:
            t.setdefault("marker", {})["color"] = color
    t.update(kw)
    return t


def fig_html(traces_, title, height=420, caption=None, **layout_kw):
    layout = {
        "title": {"text": title, "font": {"size": 16}},
        "template": None,
        "height": height,
        "margin": {"l": 55, "r": 30, "t": 55, "b": 50},
        "paper_bgcolor": "white", "plot_bgcolor": "white",
        "font": {"family": "Inter, -apple-system, sans-serif", "size": 13},
        "xaxis": {"gridcolor": "#eef1f6", "zeroline": False},
        "yaxis": {"gridcolor": "#eef1f6", "zeroline": False},
        "legend": {"orientation": "h", "y": -0.18},
    }
    layout.update(layout_kw)
    div = f"fig-{uuid.uuid4().hex[:10]}"
    payload = json.dumps({"data": traces_, "layout": layout},
                         default=str, allow_nan=True)
    cap = f"<p class='cap'>{caption}</p>" if caption else ""
    return (f'<div id="{div}" class="fig"></div>'
            f'<script>Plotly.newPlot("{div}", {payload}.data, {payload}.layout,'
            '{displaylogo:false,responsive:true});</script>' + cap)


def norm_index(mt: pd.DataFrame) -> pd.DataFrame:
    """Index each column to 100 at its first non-null value, so metrics on very
    different scales (steps vs flights) can share one axis as relative change."""
    out = mt.astype(float).copy()
    for c in out.columns:
        valid = out[c].dropna()
        base = valid.iloc[0] if not valid.empty else np.nan
        out[c] = out[c] / base * 100 if base else np.nan
    return out


def norm_trend_fig(mt: pd.DataFrame, title: str, caption: str) -> str:
    """Normalized (indexed-to-100) multi-line monthly chart for panels whose
    metrics have clashing scales (Activity, Heart, Body)."""
    idx = norm_index(mt)
    traces_ = [trace("scatter", idx.index, idx[c], c.replace("_", " "),
                     PALETTE[i % 8], mode="lines+markers",
                     line={"color": PALETTE[i % 8], "width": 2.5})
               for i, c in enumerate(idx.columns)]
    traces_.append({"type": "scatter", "x": _clean(list(idx.index)),
                    "y": [100] * len(idx), "mode": "lines", "name": "start (100)",
                    "line": {"color": "#b6c0cc", "dash": "dot", "width": 1},
                    "hoverinfo": "skip", "showlegend": False})
    return fig_html(traces_, title, height=360, caption=caption,
                    yaxis={"title": {"text": "relative to first month (=100)"}})


# Soft, comfortable fills for bar charts (easier on the eye than the saturated
# line palette). Diverging poles stay warm/cool so sign is still obvious.
BAR_FILL = "#7ea6d4"    # soft blue — single-series bars
POS_COLOR = "#5b8fc0"   # soft blue — positive / goes with more or better
NEG_COLOR = "#dd9a97"   # soft clay — negative / goes with less or worse
PHASE_FILL = {"menstrual": "#dd9a97", "follicular": "#88bf9c", "luteal": "#7ea6d4"}


def binned_means(xser, yser, edges, labels, min_n=5):
    """Group y by binned x. Returns (labels, means, ns) for bins with >= min_n
    observations — the basis of every dose-response bar."""
    df = pd.concat([xser.rename("x"), yser.rename("y")], axis=1).dropna()
    if df.empty:
        return [], [], []
    df["bin"] = pd.cut(df["x"], bins=edges, labels=labels, right=False)
    g = df.groupby("bin", observed=True)["y"].agg(["mean", "count"])
    g = g[g["count"] >= min_n]
    keep = [l for l in labels if l in g.index]  # preserve edge order
    return (keep,
            [round(float(g.loc[l, "mean"]), 2) for l in keep],
            [int(g.loc[l, "count"]) for l in keep])


def dose_bars(labels, means, ns, title, caption, ytitle, height=340):
    """Single-hue dose-response bars: the value is labelled on each bar and the
    night count is in the hover, so numbers are always readable. Thin bars sit
    in a centred column so they never sprawl across the full width."""
    ymax = max(means) if means else 1
    tr = trace("bar", labels, means, ytitle, BAR_FILL,
               text=[f"{m:g}" for m in means], textposition="outside",
               textfont={"size": 12, "color": "#1c2733"}, cliponaxis=False,
               customdata=ns,
               hovertemplate="%{x}<br>" + ytitle + ": %{y}<br>nights: "
                             "%{customdata}<extra></extra>")
    fig = fig_html([tr], title, height=height, caption=caption, bargap=0.55,
                   yaxis={"title": {"text": ytitle}, "range": [0, ymax * 1.18]})
    return f"<div class='chart-col'>{fig}</div>"


def _short(v):
    """Compact numeric label so it never overflows a small bar (9665.4 -> '9.7k')."""
    if v is None or pd.isna(v):
        return ""
    v = float(v)
    if abs(v) >= 1000:
        return f"{v / 1000:.1f}k"
    if abs(v) >= 100:
        return f"{v:.0f}"
    return f"{v:g}"


def linked_bar(pairs, title, caption):
    """Diverging horizontal bar of correlations. pairs = [(label, r, n), ...];
    sorted by |r|, soft blue for positive, soft clay for negative, r printed at
    the end. Reads by length, not colour — the heatmap replacement."""
    pairs = sorted(pairs, key=lambda p: abs(p[1]))  # weakest first -> longest on top
    labels = [f"{lbl}  (n={n})" for lbl, r, n in pairs]
    rs = [r for _, r, _ in pairs]
    colors = [POS_COLOR if r >= 0 else NEG_COLOR for r in rs]
    tr = trace("bar", rs, labels, "link", orientation="h",
               marker={"color": colors},
               text=[f"{r:+.2f}" for r in rs], textposition="outside",
               textfont={"size": 12, "color": "#1c2733"}, cliponaxis=False,
               hovertemplate="%{y}<br>correlation: %{x:+.2f}<extra></extra>")
    lim = max(0.35, min(1.0, max(abs(r) for r in rs) + 0.15))
    fig = fig_html([tr], title, height=130 + 46 * len(pairs), caption=caption,
                   bargap=0.55, margin={"l": 200, "r": 52, "t": 55, "b": 42},
                   xaxis={"range": [-lim, lim], "zeroline": True,
                          "zerolinecolor": "#c3c2b7",
                          "title": {"text": "← weaker link      stronger link →"}},
                   yaxis={"automargin": True})
    return f"<div class='chart-col-wide'>{fig}</div>"


def rolling_line(series: pd.Series, name, color, window=7):
    r = series.rolling(window, min_periods=max(2, window // 2)).mean()
    return trace("scatter", r.index, r.values, name, color, mode="lines",
                 line={"color": color, "width": 3})


def table_html(df: pd.DataFrame, index_label="") -> str:
    if df.empty:
        return "<p class='muted'>No data.</p>"
    d = df.copy()
    if isinstance(d.index, pd.DatetimeIndex):
        d.index = d.index.strftime("%Y-%m")
    d.index.name = index_label
    return d.to_html(classes="tbl", border=0, na_rep="–", float_format="%.1f")


def kpi(label, value, sub=""):
    return (f"<div class='kpi'><div class='kpi-v'>{value}</div>"
            f"<div class='kpi-l'>{label}</div>"
            f"<div class='kpi-s'>{sub}</div></div>")


def _month_keys(df: pd.DataFrame) -> dict:
    """DataFrame with a DatetimeIndex -> {'2026-01': {col: val, ...}, ...}"""
    out = {}
    for ts_, row in df.iterrows():
        key = pd.Timestamp(ts_).strftime("%Y-%m")
        out[key] = {k: (None if pd.isna(v) else round(float(v), 2))
                    for k, v in row.items()}
    return out


CSS = """
:root { --bg:#f6f7fb; --card:#fff; --ink:#1c2733; --mut:#6b7a8c; --acc:#4C78A8; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font-family:Inter,-apple-system,'Segoe UI',sans-serif; }
header { background:linear-gradient(135deg,#22364d,#4C78A8); color:#fff;
         padding:34px 42px; }
header h1 { margin:0 0 6px; font-size:26px; } header p { margin:0; opacity:.85; }
nav { position:sticky; top:0; background:#fff; border-bottom:1px solid #e3e8ef;
      padding:10px 42px; z-index:5; }
nav a { color:var(--acc); text-decoration:none; margin-right:18px; font-size:14px;
        font-weight:600; }
main { padding:26px 42px 60px; max-width:1240px; margin:auto; }
section { background:var(--card); border-radius:14px; padding:24px 28px;
          margin-bottom:26px; box-shadow:0 1px 4px rgba(20,40,70,.08); }
h2 { margin-top:0; font-size:20px; border-bottom:2px solid #eef1f6;
     padding-bottom:10px; }
h3 { font-size:15px; color:var(--mut); margin:22px 0 8px; }
.fig { margin:10px 0 2px; }
.cap { color:var(--mut); font-size:12.5px; line-height:1.5; margin:0 0 20px;
       max-width:820px; }
.grid2 { display:grid; gap:18px 22px;
         grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); }
.grid2 .fig { margin:4px 0 0; }
.grid2 .cap { margin:0; }
.chart-col { max-width:640px; }
.chart-col-wide { max-width:780px; }
.kpis { display:flex; flex-wrap:wrap; gap:14px; }
.kpi { background:#f2f6fb; border-radius:12px; padding:14px 20px; min-width:150px; }
.kpi-v { font-size:24px; font-weight:700; color:var(--acc); }
.kpi-l { font-size:13px; font-weight:600; margin-top:2px; }
.kpi-s { font-size:12px; color:var(--mut); }
.tbl { border-collapse:collapse; font-size:13px; width:100%; }
.tbl th { background:#eef2f8; padding:7px 10px; text-align:right; }
.tbl th:first-child { text-align:left; }
.tbl td { padding:6px 10px; text-align:right; border-bottom:1px solid #f0f2f6; }
.tbl td:first-child, .tbl tbody th { text-align:left; font-weight:600;
     background:#fafbfd; padding:6px 10px; border-bottom:1px solid #f0f2f6; }
.muted { color:var(--mut); font-size:13px; }
.insight { background:#f0f7ee; border-left:4px solid #54A24B; padding:10px 14px;
           border-radius:0 8px 8px 0; margin:8px 0; font-size:14px; }
.warn { background:#fdf3e7; border-left-color:#F58518; }
footer { text-align:center; color:var(--mut); font-size:12px; padding:20px; }
"""


# ---------------------------------------------------------------------------
# Dashboard sections — each returns (html_fragment, summary_dict)
# ---------------------------------------------------------------------------

def sec_overview(data, daily, sleep):
    p = data["profile"]
    rec = data["records"]
    d0, d1 = rec["start"].min(), rec["start"].max()
    age = f"{d1.year - int(p['birth_year'])} yrs" if p.get("birth_year") else ""
    kpis = [
        kpi("Data span", f"{data['span_days']} days", f"{d0.date()} → {d1.date()}"),
        kpi("Records", f"{len(rec):,}", f"{rec['type'].nunique()} data types"),
        kpi("Workouts", f"{len(data['workouts']):,}"),
        kpi("Profile", p.get("biological_sex", "–"), age),
    ]
    if "steps" in daily.columns:
        kpis.append(kpi("Avg steps/day", f"{daily['steps'].mean():,.0f}"))
    if not sleep.empty:
        kpis.append(kpi("Avg sleep", f"{sleep['asleep_h'].mean():.1f} h",
                        f"{len(sleep)} nights tracked"))

    # Highlight tables (replace the old record-count table with useful summaries).
    highlights = []
    wo = data["workouts"]
    if not wo.empty:
        top = (wo.groupby("activity")
               .agg(sessions=("activity", "size"), total_min=("duration_min", "sum"))
               .sort_values("total_min", ascending=False).head(5))
        tw = pd.DataFrame({"hours": (top["total_min"] / 60).round(1),
                           "sessions": top["sessions"].astype(int)})
        highlights.append("<div><h3>Top workouts by time</h3>"
                          + table_html(tw, "type") + "</div>")

    weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    habits = []  # (label, value) rows, added only when data exists
    if "steps" in daily.columns:
        habits.append(("Avg steps / day", f"{daily['steps'].mean():,.0f}"))
        wd = daily.groupby(daily.index.dayofweek)["steps"].mean()
        habits.append(("Most active day", weekdays[int(wd.idxmax())]))
    if "exercise_min" in daily.columns:
        habits.append(("Avg exercise / day", f"{daily['exercise_min'].mean():.0f} min"))
    if not sleep.empty:
        habits.append(("Avg sleep / night", f"{sleep['asleep_h'].mean():.1f} h"))
        bh = float(sleep["bed_hour"].mean()) % 24
        habits.append(("Typical bedtime", f"{int(bh):02d}:{int(round((bh % 1) * 60)) % 60:02d}"))
        if sleep["efficiency"].notna().any():
            habits.append(("Sleep efficiency", f"{sleep['efficiency'].mean() * 100:.0f}%"))
        is_we = sleep.index.dayofweek >= 5
        if is_we.sum() >= 5 and (~is_we).sum() >= 5:
            gap = float(sleep[is_we]["asleep_h"].mean()
                        - sleep[~is_we]["asleep_h"].mean()) * 60
            habits.append(("Weekend vs weekday sleep",
                           f"{'+' if gap >= 0 else '−'}{abs(gap):.0f} min"))
    if "resting_hr" in daily.columns and daily["resting_hr"].notna().any():
        habits.append(("Resting heart rate", f"{daily['resting_hr'].mean():.0f} bpm"))
    if "hrv" in daily.columns and daily["hrv"].notna().any():
        habits.append(("Heart rate variability", f"{daily['hrv'].mean():.0f} ms"))
    if habits:
        ht = pd.DataFrame({"value": [v for _, v in habits]},
                          index=[k for k, _ in habits])
        highlights.append("<div><h3>Habits at a glance</h3>"
                          + table_html(ht, "") + "</div>")

    hl_html = f"<div class='grid2'>{''.join(highlights)}</div>" if highlights else ""
    html = (f"<section id='overview'><h2>Overview</h2>"
            f"<div class='kpis'>{''.join(kpis)}</div>"
            f"{hl_html}</section>")
    summary = {"span_days": data["span_days"],
               "date_range": [str(d0.date()), str(d1.date())],
               "total_records": int(len(rec)), "profile": p}
    return html, summary


def sec_activity(daily, workouts):
    if daily.empty or "steps" not in daily.columns:
        return "", {}
    parts = ["<section id='activity'><h2>Activity &amp; Exercise</h2>",
             "<p class='muted'>This view shows how your activity metrics move "
             "<i>together</i> over time, so you can see whether your overall "
             "activity is trending up or down.</p>"]
    mcols = ["steps", "distance_km", "active_energy", "exercise_min", "flights"]
    mt = monthly_table(daily, mcols)
    if not mt.empty:
        parts.append(norm_trend_fig(
            mt, "Activity over time (all metrics on one scale)",
            "These metrics use very different units, so each line is shown relative "
            "to your first month (set to 100). A line at 120 means that metric is 20% "
            "higher than when your data began; below 100 means lower. Lines rising "
            "together mean your overall activity is trending up."))
    # weekday_steps kept for the summary (step 3) but no longer charted here.
    wd = daily.groupby(daily.index.dayofweek)["steps"].mean()
    wd.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][:len(wd)]

    wsum = {}
    if not workouts.empty:
        agg = workouts.groupby("activity").agg(
            n=("activity", "size"), total_min=("duration_min", "sum"),
            avg_min=("duration_min", "mean"), kcal=("energy", "sum")).round(1)
        agg = agg.sort_values("total_min", ascending=False)
        wsum = {k: v for k, v in agg.round(1).to_dict(orient="index").items()}
    parts.append("</section>")
    summary = {"monthly_daily_averages": _month_keys(mt) if not mt.empty else {},
               "weekday_steps": {k: round(float(v)) for k, v in wd.items()},
               "workout_types": wsum}
    return "".join(parts), summary


def sec_heart(daily):
    cols = [c for c in ("resting_hr", "hrv", "walking_hr", "vo2max")
            if c in daily.columns and daily[c].notna().sum() >= 5]
    if not cols:
        return "", {}
    parts = ["<section id='heart'><h2>Heart &amp; Recovery</h2>"]
    mt = monthly_table(daily, cols)
    if not mt.empty:
        parts.append(norm_trend_fig(
            mt, "Heart & recovery over time (all metrics on one scale)",
            "Each line is shown relative to your first month (=100) so metrics on "
            "different scales sit together. Watch the direction: a falling resting "
            "heart rate and a rising HRV or VO₂max both usually mean improving fitness "
            "and recovery — the two moving that way together is the encouraging pattern."))
    else:
        parts.append("<p class='muted'>Not enough heart data yet for a trend.</p>")
    parts.append("</section>")
    return "".join(parts), {"monthly_heart": _month_keys(mt) if not mt.empty else {}}


def sec_sleep(sleep):
    if sleep.empty:
        return "", {}
    parts = ["<section id='sleep'><h2>Sleep</h2>",
             "<p class='muted'>These views focus on sleep quality and regularity: "
             "how <i>consistent</i> your schedule is, how weekdays compare with "
             "weekends, and how efficient your nights are.</p>"]
    mt = sleep[["asleep_h", "in_bed_h", "efficiency"]].resample("MS").mean().round(2)

    # Weekday vs weekend duration + bedtime shift (social jetlag) — not in Health.
    is_we = sleep.index.dayofweek >= 5
    wke, wnd = sleep[~is_we], sleep[is_we]
    weekend_gap = None
    if len(wke) >= 5 and len(wnd) >= 5:
        wk_h, we_h = float(wke["asleep_h"].mean()), float(wnd["asleep_h"].mean())
        bed_shift = float(wnd["bed_hour"].mean() - wke["bed_hour"].mean())
        weekend_gap = {"weekday_h": round(wk_h, 2), "weekend_h": round(we_h, 2),
                       "weekend_bed_shift_h": round(bed_shift, 2)}
        shift_txt = (f"On weekends you go to bed about {abs(bed_shift) * 60:.0f} min "
                     + ("later" if bed_shift > 0 else "earlier")
                     + f" and sleep {abs(we_h - wk_h) * 60:.0f} min "
                     + ("more" if we_h >= wk_h else "less") + ".")
        wke_vals = [round(wk_h, 2), round(we_h, 2)]
        parts.append("<div class='chart-col'>" + fig_html([
            trace("bar", ["Weekday", "Weekend"], wke_vals, "hours asleep", BAR_FILL,
                  text=[f"{v:g}" for v in wke_vals], textposition="outside",
                  textfont={"size": 12, "color": "#1c2733"}, cliponaxis=False,
                  hovertemplate="%{x}<br>%{y} h asleep<extra></extra>")],
            "Sleep: weekday vs weekend", height=320, bargap=0.55,
            yaxis={"title": {"text": "hours asleep"},
                   "range": [0, max(wke_vals) * 1.18]},
            caption="Average hours asleep on weeknights vs weekend nights. " + shift_txt
                    + " A large weekend catch-up (“social jet lag”) usually points to "
                    "not getting enough sleep during the week.") + "</div>")

    # Sleep efficiency trend (a marker of sleep quality)
    if not mt.empty and mt["efficiency"].notna().any():
        eff_pct = (mt["efficiency"] * 100).round(1)
        parts.append(fig_html([
            trace("scatter", mt.index, eff_pct.values, "efficiency (%)", PALETTE[2],
                  mode="lines+markers", line={"color": PALETTE[2], "width": 3})],
            "Sleep efficiency by month", height=320,
            yaxis={"title": {"text": "efficiency (%)"}, "range": [60, 100]},
            caption="Sleep efficiency = time asleep ÷ time in bed, averaged per month. "
                    "Higher is better: it means less time lying awake. Below ~85% often "
                    "means trouble falling or staying asleep."))

    bed_sd = float(sleep["bed_hour"].std())
    parts.append(f"<div class='insight{' warn' if bed_sd > 1.5 else ''}'>"
                 f"Bedtime consistency: your bedtime varies by about "
                 f"<b>{bed_sd:.1f} h</b> night to night — "
                 + ("quite variable; a steadier schedule usually improves sleep quality."
                    if bed_sd > 1.5 else "nicely consistent, which supports good sleep.")
                 + "</div></section>")
    summary = {"nights_tracked": int(len(sleep)),
               "avg_sleep_h": round(float(sleep["asleep_h"].mean()), 2),
               "avg_efficiency": (round(float(sleep["efficiency"].mean()), 3)
                                  if sleep["efficiency"].notna().any() else None),
               "bedtime_std_h": round(bed_sd, 2),
               "weekday_vs_weekend": weekend_gap,
               "monthly_sleep": _month_keys(mt)}
    return "".join(parts), summary


def sec_body(daily):
    cols = [c for c in ("weight_kg", "bmi", "body_fat", "body_temp",
                        "basal_temp", "wrist_temp", "resp_rate", "spo2")
            if c in daily.columns and daily[c].notna().sum() >= 3]
    if not cols:
        return "", {}
    parts = ["<section id='body'><h2>Body &amp; Vitals</h2>"]
    mt = monthly_table(daily, cols).round(2)
    if not mt.empty:
        parts.append(norm_trend_fig(
            mt, "Body & vitals over time (all metrics on one scale)",
            "Body metrics use different units, so each line is shown relative to your "
            "first month (=100). This makes it easy to spot which measurements are "
            "drifting up or down — and which move together — regardless of their scale. "
            "A line that stays near 100 has barely changed."))
    else:
        parts.append("<p class='muted'>Not enough body/vitals data yet for a trend.</p>")
    parts.append("</section>")
    return "".join(parts), {"monthly_body": _month_keys(mt) if not mt.empty else {}}


def sec_cycle(daily, cycle_info):
    if not cycle_info:
        return "", {}
    parts = ["<section id='cycle'><h2>Menstrual Cycle</h2>"]
    comp = [c for c in cycle_info["cycles"] if c["cycle_len"]]
    kpis = [kpi("Cycles detected", len(cycle_info["cycles"])),
            kpi("Median cycle", f"{cycle_info['median_cycle_len'] or '–'} days"),
            kpi("Median period",
                f"{int(np.median([c['period_len'] for c in cycle_info['cycles']]))} days")]
    parts.append(f"<div class='kpis'>{''.join(kpis)}</div>")
    if comp:
        parts.append(fig_html([
            trace("bar", [str(c["start"].date()) for c in comp],
                  [c["cycle_len"] for c in comp], "cycle length", BAR_FILL)],
            "Cycle length by cycle start date", height=340,
            shapes=[{"type": "line", "xref": "paper", "x0": 0, "x1": 1,
                     "y0": cycle_info["median_cycle_len"],
                     "y1": cycle_info["median_cycle_len"],
                     "line": {"dash": "dot", "color": "#555"}}],
            caption="Each bar is one completed cycle's length in days; the dotted line "
                    "is your median. Bars of similar height mean regular cycles; large "
                    "swings between them indicate irregularity."))
        lens = [c["cycle_len"] for c in comp]
        irregular = (max(lens) - min(lens)) > 9
        parts.append(f"<div class='insight{' warn' if irregular else ''}'>Cycle lengths "
                     f"range {min(lens)}–{max(lens)} days"
                     + (" — variation above ~9 days is worth discussing with a clinician."
                        if irregular else " — within a typical regularity range.")
                     + "</div>")
    # Basal/wrist temperature by cycle day (classic biphasic pattern check)
    temp_col = next((c for c in ("basal_temp", "wrist_temp", "body_temp")
                     if c in daily.columns and daily[c].notna().sum() >= 10), None)
    if temp_col and "cycle_day" in daily.columns:
        d = daily.dropna(subset=["cycle_day", temp_col])
        if not d.empty:
            bycd = d.groupby("cycle_day")[temp_col].mean()
            parts.append(fig_html([
                trace("scatter", bycd.index, bycd.values, temp_col.replace("_", " "),
                      PALETTE[3], mode="lines+markers")],
                f"{temp_col.replace('_', ' ')} by cycle day (all cycles averaged)",
                height=340, xaxis={"title": {"text": "cycle day"}},
                caption="Your average temperature on each day of the cycle, combining all "
                        "cycles. A sustained rise in the second half is the normal "
                        "post-ovulation (biphasic) pattern."))
    phase_summary = {}
    if "phase" in daily.columns:
        pcols = [c for c in ("asleep_h", "hrv", "resting_hr", "steps",
                             "exercise_min", temp_col or "") if c in daily.columns]
        if pcols:
            pt = daily.dropna(subset=["phase"]).groupby("phase")[pcols].mean().round(2)
            pt = pt.reindex(["menstrual", "follicular", "luteal"]).dropna(how="all")
            phase_summary = {k: {c: (None if pd.isna(v) else float(v))
                                 for c, v in row.items()}
                             for k, row in pt.iterrows()}
            # Small multiples: one mini bar chart per metric, bars = phases.
            phase_order = [p for p in ("menstrual", "follicular", "luteal")
                           if p in pt.index]
            minis = []
            for c in pcols:
                vals = [pt.loc[p, c] if p in pt.index else None for p in phase_order]
                nums = [v for v in vals if v is not None and not pd.isna(v)]
                if not nums:
                    continue
                minis.append(fig_html([
                    trace("bar", phase_order, vals, c.replace("_", " "),
                          marker={"color": [PHASE_FILL[p] for p in phase_order]},
                          text=[_short(v) for v in vals], textposition="outside",
                          textfont={"size": 11, "color": "#1c2733"},
                          cliponaxis=False)],
                    c.replace("_", " "), height=260, bargap=0.5,
                    margin={"l": 48, "r": 30, "t": 44, "b": 35},
                    yaxis={"range": [0, max(nums) * 1.22]},
                    showlegend=False))
            if minis:
                parts.append("<h3>Averages by cycle phase</h3>"
                             f"<div class='grid2'>{''.join(minis)}</div>"
                             "<p class='cap'>Each mini-chart shows one metric averaged "
                             "across the three cycle phases (menstrual, follicular, "
                             "luteal), so you can see how sleep, HRV, activity and "
                             "temperature shift through your cycle.</p>")
    parts.append("</section>")
    summary = {"cycles_detected": len(cycle_info["cycles"]),
               "median_cycle_len": cycle_info["median_cycle_len"],
               "cycle_lengths": [c["cycle_len"] for c in comp],
               "phase_averages": phase_summary}
    return "".join(parts), summary


def sec_interactions(daily, sleep, workouts, cycle_info):
    """Cross-metric analysis — how behaviours interact. The analytical heart of
    the dashboard. Everything here is length/position based (bars), in plain
    language, so no stats background is needed."""
    parts = ["<section id='interactions'><h2>How your metrics interact</h2>",
             "<p class='muted'>This section examines how your behaviours line up "
             "with one another — how exercise relates to your sleep, and how your "
             "sleep relates to next-day recovery. These are patterns in <i>your "
             "own</i> data: they show what tends to occur together, not proof that "
             "one causes the other.</p>"]
    findings, correlations = [], {}

    def note(text, warn=False):
        findings.append(text.replace("<b>", "").replace("</b>", ""))
        parts.append(f"<div class='insight{' warn' if warn else ''}'>{text}</div>")

    # Day D metrics joined with the night STARTING on day D.
    j = (daily.join(sleep[["asleep_h", "efficiency"]], how="inner")
         if not sleep.empty and not daily.empty else pd.DataFrame())

    # --- 1) What's linked to better SLEEP (diverging bar of correlations) ---
    if not j.empty:
        # bedtime lives on the sleep frame; add it to j for the same night
        if "bed_hour" not in j.columns and not sleep.empty:
            j = j.join(sleep[["bed_hour"]])
        pairs = []
        for label, col in [("More exercise", "exercise_min"), ("More steps", "steps"),
                           ("More active energy", "active_energy"),
                           ("Later bedtime", "bed_hour")]:
            if col in j.columns:
                r = safe_corr(j[col], j["asleep_h"])
                if r:
                    pairs.append((label, r[0], r[1]))
                    correlations[f"sleep_vs_{col}"] = {"r": r[0], "n": r[1]}
        if len(pairs) >= 2:
            parts.append(linked_bar(
                pairs, "What's linked to your sleep",
                "Each bar is how strongly a daily habit tracks with that night's sleep. "
                "Longer bar = stronger link. Blue points right = goes with MORE sleep; "
                "red points left = goes with LESS. Associations from your own data, not "
                "proof of cause."))
            correlations["linked_to_sleep"] = {lbl: r for lbl, r, _ in pairs}

    # --- 2) Dose-response: sleep by how much you exercised ---
    if not j.empty and "exercise_min" in j.columns:
        labels, means, ns = binned_means(
            j["exercise_min"], j["asleep_h"],
            edges=[0, 1, 20, 40, 60, np.inf],
            labels=["0", "1–19", "20–39", "40–59", "60+"])
        if len(labels) >= 2:
            parts.append(dose_bars(
                labels, means, ns, "Sleep by how much you exercised",
                "Your average sleep grouped by that day's exercise minutes. If the bars "
                "rise from left to right, more exercise tends to go with more sleep. "
                "n = number of nights in each group.",
                "hours asleep"))
            correlations["sleep_by_exercise_bin"] = dict(zip(labels, means))

    # --- Workout-based interactions (need workouts + sleep) ---
    if not sleep.empty and not workouts.empty:
        wo_days = set(workouts["date"])
        sl = sleep.copy()
        sl["workout_day"] = [d.date() in wo_days for d in sl.index]
        grp = sl.groupby("workout_day")["asleep_h"].agg(["mean", "count"]).round(2)
        if set(grp.index) == {True, False} and grp["count"].min() >= 5:
            diff = grp.loc[True, "mean"] - grp.loc[False, "mean"]
            note(f"Nights after workout days: <b>{grp.loc[True, 'mean']:.2f} h</b> sleep "
                 f"vs <b>{grp.loc[False, 'mean']:.2f} h</b> on rest days "
                 f"({'+' if diff >= 0 else ''}{diff:.2f} h).")
            correlations["sleep_workout_vs_rest_day_h"] = {
                "workout_day": float(grp.loc[True, "mean"]),
                "rest_day": float(grp.loc[False, "mean"])}

        # 3) Sleep by workout TIME OF DAY (bars, not a box plot)
        wd = workouts.copy()
        wd["tod"] = pd.cut(wd["start_hour"], [0, 12, 17, 24],
                           labels=["morning", "afternoon", "evening"], right=False)
        last_wo = wd.sort_values("start").groupby("date")["tod"].last()
        sl["tod"] = [last_wo.get(d.date()) for d in sl.index]
        tod = sl.dropna(subset=["tod"])
        if len(tod) >= 15:
            g = tod.groupby("tod", observed=True)["asleep_h"].agg(["mean", "count"])
            order = [t for t in ["morning", "afternoon", "evening"] if t in g.index
                     and g.loc[t, "count"] >= 5]
            if len(order) >= 2:
                means = [round(float(g.loc[t, "mean"]), 2) for t in order]
                ns = [int(g.loc[t, "count"]) for t in order]
                parts.append(dose_bars(
                    order, means, ns, "Sleep by when you worked out",
                    "Average sleep on nights after a morning, afternoon, or evening "
                    "workout. Taller bar = more sleep after workouts at that time. "
                    "n = nights.", "hours asleep"))
                correlations["sleep_by_workout_time_of_day"] = dict(zip(order, means))
                todm = pd.Series(means, index=order)
                if todm.max() - todm.min() >= 0.3:
                    note(f"You sleep longest after <b>{todm.idxmax()}</b> workouts "
                         f"({todm.max():.2f} h) and shortest after <b>{todm.idxmin()}</b> "
                         f"({todm.min():.2f} h).",
                         warn=str(todm.idxmin()) == "evening")

        # 4) Sleep by workout TYPE (single-hue bars)
        last_type = wd.sort_values("start").groupby("date")["activity"].last()
        sl["wtype"] = [last_type.get(d.date()) for d in sl.index]
        ty = sl.dropna(subset=["wtype"])
        ty_counts = ty["wtype"].value_counts()
        ty = ty[ty["wtype"].isin(ty_counts[ty_counts >= 5].index)]
        if not ty.empty and ty["wtype"].nunique() > 1:
            g = ty.groupby("wtype")["asleep_h"].agg(["mean", "count"]).sort_values(
                "mean", ascending=False)
            means = [round(float(v), 2) for v in g["mean"]]
            ns = [int(v) for v in g["count"]]
            parts.append(dose_bars(
                list(g.index), means, ns, "Sleep after each workout type",
                "Average sleep on nights following each workout type (types with at "
                "least 5 nights). Compare the bars to see which activities line up with "
                "your best sleep. n = nights.", "hours asleep"))
            correlations["sleep_by_workout_type"] = dict(zip(list(g.index), means))

    # --- 5) Recovery: what's linked to next-day HRV, and sleep dose-response ---
    if not sleep.empty and "hrv" in daily.columns:
        hrv_next = daily["hrv"].copy()
        hrv_next.index = hrv_next.index - pd.Timedelta(days=1)  # D+1 value -> row D
        rec = pd.DataFrame({"asleep_h": sleep["asleep_h"]})
        for c in ("exercise_min", "steps", "resting_hr"):
            if c in daily.columns:
                rec[c] = daily[c]
        rec["hrv_next"] = hrv_next.reindex(rec.index)
        rpairs = []
        for label, col in [("More sleep", "asleep_h"), ("More exercise", "exercise_min"),
                           ("More steps", "steps"), ("Higher resting HR", "resting_hr")]:
            if col in rec.columns:
                r = safe_corr(rec[col], rec["hrv_next"])
                if r:
                    rpairs.append((label, r[0], r[1]))
                    correlations[f"next_hrv_vs_{col}"] = {"r": r[0], "n": r[1]}
        if len(rpairs) >= 2:
            parts.append(linked_bar(
                rpairs, "What's linked to your next-day recovery (HRV)",
                "HRV the next morning is a recovery signal — higher usually means better "
                "recovered. Each bar shows how strongly a habit tracks with it. Blue "
                "right = goes with better recovery; red left = worse. Association, not "
                "cause."))
            correlations["linked_to_recovery"] = {lbl: r for lbl, r, _ in rpairs}
        labels, means, ns = binned_means(
            rec["asleep_h"], rec["hrv_next"],
            edges=[0, 6, 7, 8, np.inf], labels=["<6h", "6–7h", "7–8h", "8h+"])
        if len(labels) >= 2:
            parts.append(dose_bars(
                labels, means, ns, "Next-day recovery by last night's sleep",
                "Your average next-morning HRV grouped by how long you slept the night "
                "before. Rising bars mean more sleep tends to go with better next-day "
                "recovery. n = nights.", "next-day HRV (ms)"))
            correlations["next_hrv_by_sleep_bin"] = dict(zip(labels, means))

    # --- 6) Weekly activity vs resting HR (slow-moving; kept as a plain finding) ---
    if "steps" in daily.columns and "resting_hr" in daily.columns:
        wk = daily[["steps", "resting_hr"]].resample("W").mean()
        r = safe_corr(wk["steps"], wk["resting_hr"])
        if r:
            correlations["steps_vs_resting_hr_weekly"] = {"r": r[0], "n": r[1]}
            trend = ("more active weeks tend to have a LOWER resting heart rate"
                     if r[0] < -0.15 else
                     "more active weeks tend to have a HIGHER resting heart rate"
                     if r[0] > 0.15 else "little week-to-week link")
            note(f"Week-to-week, steps vs resting heart rate: {trend} "
                 f"(r = {r[0]}, n = {r[1]} weeks).")

    # --- 7) Cycle phase interactions (female users) ---
    if cycle_info and "phase" in daily.columns and not sleep.empty:
        sl_phase = daily[["phase"]].join(sleep["asleep_h"], how="inner").dropna()
        if len(sl_phase) >= 15 and sl_phase["phase"].nunique() > 1:
            pm = sl_phase.groupby("phase")["asleep_h"].mean().round(2)
            correlations["sleep_by_cycle_phase"] = {k: float(v) for k, v in pm.items()}
            note("Sleep by cycle phase: "
                 + ", ".join(f"{k} {v:.2f} h" for k, v in pm.items())
                 + " (see the Menstrual Cycle section for more).")
        if "exercise_min" in daily.columns:
            em = (daily.dropna(subset=["phase"])
                  .groupby("phase")["exercise_min"].mean().round(1))
            if len(em) > 1:
                correlations["exercise_by_cycle_phase"] = {
                    k: float(v) for k, v in em.items()}

    if len(parts) <= 2 and not findings:
        parts.append("<p class='muted'>Not enough overlapping data yet for "
                     "cross-metric findings — they appear as more data accumulates "
                     "(you need sleep plus activity/heart data on the same days).</p>")
    parts.append("</section>")
    return "".join(parts), {"correlations": correlations, "findings": findings}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def analyze(input_dir: str, output_dir: str, min_days: int = MIN_DAYS) -> dict:
    os.makedirs(output_dir, exist_ok=True)

    data = load_data(input_dir, min_days)
    daily = build_daily(data["records"])
    sleep = build_sleep(data["records"])
    cycle_info = build_cycles(data["records"])
    daily = add_cycle_phase(daily, cycle_info)

    sections, summary = [], {}
    for name, (html, s) in {
        "overview": sec_overview(data, daily, sleep),
        "activity": sec_activity(daily, data["workouts"]),
        "heart": sec_heart(daily),
        "sleep": sec_sleep(sleep),
        "body": sec_body(daily),
        "cycle": sec_cycle(daily, cycle_info),
        "interactions": sec_interactions(daily, sleep, data["workouts"], cycle_info),
    }.items():
        if html:
            sections.append((name, html))
        if s:
            summary[name] = s

    nav = "".join(f"<a href='#{n}'>{n.capitalize()}</a>" for n, _ in sections)
    body = "".join(h for _, h in sections)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Apple Health Dashboard</title><style>{CSS}</style>
<script src="{PLOTLY_CDN}" charset="utf-8"></script></head><body>
<header><h1>Your Health Dashboard</h1>
<p>De-identified Apple Health analysis · {data['span_days']} days of data
· generated by apple-health-skill</p></header>
<nav>{nav}</nav><main>{body}</main>
<footer>All analysis ran locally on this computer (charts library loads from
cdn.plot.ly). This dashboard is informational and not medical advice.</footer>
</body></html>"""

    dash_path = os.path.join(output_dir, "dashboard.html")
    with open(dash_path, "w", encoding="utf-8") as f:
        f.write(page)

    summary["_meta"] = {"generated_from": input_dir,
                        "min_days_threshold": min_days,
                        "biological_sex": data["profile"].get("biological_sex", "")}
    sum_path = os.path.join(output_dir, "analysis_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    return {"dashboard": dash_path, "summary": sum_path,
            "sections": [n for n, _ in sections]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Analyze de-identified Apple Health data")
    ap.add_argument("--input", default="deidentified",
                    help="folder produced by step1_deidentify.py")
    ap.add_argument("--output", default="analysis", help="output folder")
    ap.add_argument("--min-days", type=int, default=MIN_DAYS,
                    help=f"minimum days of data required (default {MIN_DAYS})")
    args = ap.parse_args(argv)
    try:
        out = analyze(args.input, args.output, args.min_days)
    except InsufficientDataError as e:
        raise SystemExit(f"ERROR: {e}")
    print(f"Analysis complete. Sections: {', '.join(out['sections'])}")
    print(f"Open the dashboard: {os.path.abspath(out['dashboard'])}")


if __name__ == "__main__":
    main()
