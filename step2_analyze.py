#!/usr/bin/env python3
"""
Step 2 — Data cleaning (clean_data.py) + comprehensive analysis + local dashboard.

Reads ONLY the output of step 1 (identifiers already removed) and produces:

    <output>/dashboard.html          interactive local dashboard (open in browser)
    <output>/analysis_summary.json   compact stats used by step 3 (LLM suggestions)

Requires >= MIN_DAYS (90) days between first and last record so the analysis
is meaningful; otherwise it exits with a clear message.

Analysis domains (each only rendered when data exists):
  - Activity   : steps, distance, active energy, exercise minutes, trends,
                 weekday patterns, workout types & times
  - Heart      : resting HR, HRV (SDNN), walking HR, VO2max
  - Sleep      : nightly duration, stages, efficiency/continuity, bed/wake times,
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

Charts are rendered with plotly.js loaded from its CDN, so the figure JSON is
built here with pandas/numpy only — no plotting library needed in Python.
(Viewing the dashboard needs an internet connection the first time so the
browser can fetch plotly.js; your health data itself never leaves the file.)

Usage:
    python step2_analyze.py --input deidentified/ --output analysis/
"""

import argparse
import html as html_mod
import json
import os
import uuid

import numpy as np
import pandas as pd

import clean_data
import stats_helpers as sh
from clean_data import QUANTITY_TYPES  # noqa: F401  (re-exported)

MIN_DAYS = 90    # minimum data span (days) required for a meaningful analysis
PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"
# Subresource-integrity hash of that exact file: the browser refuses to run it if
# the CDN ever serves anything different. (Regenerate if you change the version:
#   curl -s <url> | openssl dgst -sha384 -binary | openssl base64 -A)
PLOTLY_SRI = "sha384-cCVCZkAjYNxaYKbM8lsArLznDF/SvMFr1jcZrvOpSTCa0W40ZAdLzHCEulnUa5i7"

# Raw HK identifiers -> short metric names (defined with the cleaning rules).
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
    """Local wall-clock time of an Apple timestamp ('2026-01-05 07:30:00 -0800'),
    offset stripped. Kept for callers that only need the local time."""
    return clean_data.parse_times(series)[0]


RECORD_COLUMNS = ["type", "unit", "value", "startDate", "endDate", "source", "metadata"]
CHUNK_ROWS = 400_000


def load_records(rec_path: str, quality: dict):
    """Read records.csv in chunks, keeping memory low on multi-million-row exports.

    Each chunk is reduced as soon as it is read: record types the analysis never
    uses are dropped (they are still counted), timestamps are parsed once and the
    raw date strings discarded, `value` is blanked for numeric records (the number
    lives in num_value) and repeated text columns become categories. The old
    version held every column of every row as a Python string.
    Returns (records, total_rows, type_counts, invalid_dates).
    """
    keep_types = set(QUANTITY_TYPES) | {SLEEP_TYPE, FLOW_TYPE}
    chunks, total, invalid = [], 0, 0
    type_counts = {}
    reader = pd.read_csv(rec_path, dtype=str, keep_default_na=False, chunksize=CHUNK_ROWS,
                         usecols=lambda c: c in RECORD_COLUMNS)
    for ch in reader:
        total += len(ch)
        for t, n in ch["type"].value_counts().items():
            type_counts[t] = type_counts.get(t, 0) + int(n)
        ch = ch[ch["type"].isin(keep_types)].copy()
        if ch.empty:
            continue
        ch["start"], ch["start_utc"] = clean_data.parse_times(ch["startDate"])
        ch["end"], ch["end_utc"] = clean_data.parse_times(ch["endDate"])
        bad = ch["start"].isna()
        invalid += int(bad.sum())
        ch = ch[~bad]
        no_end = ch["end"].isna()
        ch.loc[no_end, "end"] = ch.loc[no_end, "start"]
        ch.loc[no_end, "end_utc"] = ch.loc[no_end, "start_utc"]
        ch["num_value"] = pd.to_numeric(ch["value"], errors="coerce")
        quantity = ch["type"].isin(QUANTITY_TYPES)
        ch.loc[quantity, "value"] = ""                     # the number is in num_value
        ch.loc[ch["type"] != FLOW_TYPE, "metadata"] = ""   # only cycle flags use it
        chunks.append(ch.drop(columns=["startDate", "endDate"]))
    if not chunks:
        return pd.DataFrame(), total, type_counts, invalid
    for col in ("type", "unit", "value", "source", "metadata"):
        cats = pd.api.types.union_categoricals(
            [c[col].astype("category") for c in chunks]).categories
        for c in chunks:
            c[col] = pd.Categorical(c[col], categories=cats)
    return pd.concat(chunks, ignore_index=True), total, type_counts, invalid


def load_data(input_dir: str, min_days: int = MIN_DAYS) -> dict:
    """Load step-1 outputs into typed, CLEANED DataFrames. Enforces the day
    threshold. Everything the cleaning layer changed is described in
    data["quality"] (also written to data_quality.json)."""
    rec_path = os.path.join(input_dir, "records.csv")
    if not os.path.exists(rec_path):
        raise SystemExit(f"ERROR: {rec_path} not found. Run step1_deidentify.py first "
                         "and point --input at its output folder.")
    quality = clean_data.new_report()
    records, total_rows, type_counts, invalid = load_records(rec_path, quality)
    if total_rows == 0:
        raise InsufficientDataError("records.csv is empty — nothing to analyze.")
    quality["records"]["invalid_dates_removed"] = invalid
    if records.empty:
        raise InsufficientDataError("no records with valid dates found.")

    records = clean_data.clean_records(records, quality)
    if records.empty:
        raise InsufficientDataError("no usable records remain after cleaning.")
    # Report against the file as exported, not just the types the analysis uses.
    quality["records"]["read"] = total_rows
    quality["records"]["types_not_analysed"] = int(sum(
        n for t, n in type_counts.items()
        if t not in QUANTITY_TYPES and t not in (SLEEP_TYPE, FLOW_TYPE)))

    span_days = (records["start"].max() - records["start"].min()).days
    if span_days < min_days:
        raise InsufficientDataError(
            f"Your export spans only {span_days} days of data; at least {min_days} days "
            "(~3 months) are required for a meaningful analysis. Keep collecting "
            "data and re-run later.")
    # One stray old record must not satisfy the span on its own.
    days_with_data = int(records["start"].dt.normalize().nunique())
    if days_with_data < min_days // 2:
        raise InsufficientDataError(
            f"Only {days_with_data} distinct days contain data (over a {span_days}-day "
            f"span); at least {min_days // 2} are needed for a meaningful analysis.")
    quality["records"]["kept"] = int(len(records))
    quality["records"]["days_with_data"] = days_with_data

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
            workouts["start"], workouts["start_utc"] = clean_data.parse_times(workouts["startDate"])
            workouts["end"], workouts["end_utc"] = clean_data.parse_times(workouts["endDate"])
            workouts = workouts.dropna(subset=["start"]).copy()
            workouts["activity"] = (workouts["workoutActivityType"]
                                    .str.replace("HKWorkoutActivityType", "", regex=False))
            workouts = clean_data.clean_workouts(workouts, quality)
            if not workouts.empty:
                workouts["date"] = workouts["start"].dt.date
                workouts["start_hour"] = workouts["start"].dt.hour

    return {"records": records, "workouts": workouts, "profile": profile,
            "span_days": span_days, "quality": quality,
            "record_total": total_rows, "record_types": len(type_counts)}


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

    Duplicate handling: 'sum' metrics (steps etc.) are logged by several sources
    (iPhone + Watch + apps); summing everything double counts. Within every
    clock HOUR we keep the source reporting the most, then add the hours up:
    two devices worn at once count once, while hours covered by only one
    device are still counted. (Picking one source per whole DAY, as this used
    to do, throws away real activity whenever the best source changes during
    the day.) 'mean' metrics simply average across sources.

    Expects cleaned records (see clean_data): values already in standard units
    and free of impossible readings.
    """
    df = records[records["type"].isin(QUANTITY_TYPES)].copy()
    if df.empty:
        return pd.DataFrame()
    df = df.dropna(subset=["num_value"])
    # Plain strings, not the category column: on pandas < 3 a groupby over a
    # category also yields categories with no rows left (for example a weight
    # whose only records were removed as implausible), creating empty columns.
    df["metric"] = df["type"].astype(str).map(QUANTITY_TYPES)
    df["date"] = df["start"].dt.normalize()
    df["hour"] = df["start"].dt.floor("h")

    frames = []
    for metric, grp in df.groupby("metric", observed=True):
        if DAILY_AGG[metric] == "sum":
            per_src = (grp.assign(source=grp["source"].astype(str))
                       .groupby(["hour", "source"])["num_value"].sum().reset_index())
            best_per_hour = per_src.groupby("hour")["num_value"].max()
            daily = best_per_hour.groupby(best_per_hour.index.normalize()).sum()
            daily.index.name = "date"
        else:
            daily = grp.groupby("date")["num_value"].mean()
        frames.append(daily.rename(metric))
    daily = pd.concat(frames, axis=1, sort=True)
    daily.index.name = "date"
    # Safety net for callers that skip cleaning: SpO2 exported as a fraction (0.97)
    if "spo2" in daily and daily["spo2"].max() <= 1.5:
        daily["spo2"] = daily["spo2"] * 100
    return daily


def weekend_nights(sleep_index) -> np.ndarray:
    """True for the nights before a day off.

    Nights are labelled by the evening they start, so the nights that precede a
    free morning are Friday and Saturday (Mon=0 ... Sun=6 -> 4 and 5), not
    Saturday and Sunday: sleeping in on Saturday morning is the end of Friday
    night. This is the usual convention in sleep research.
    """
    return np.isin(sleep_index.dayofweek, (4, 5))


SESSION_GAP = pd.Timedelta(hours=3)   # silence longer than this ends a sleep session
MIN_NIGHT_H = 2.0                     # shorter sessions are naps, not a night
MAX_NIGHT_H = 16.0


def _merge_list(intervals):
    """Union of (start, end) intervals as a sorted list of merged intervals."""
    out = []
    for s_, e_ in sorted(intervals):
        if out and s_ <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e_)
        else:
            out.append([s_, e_])
    return out


def _length_h(merged):
    return sum((e_ - s_).total_seconds() for s_, e_ in merged) / 3600.0


def _subtract(merged_a, merged_b):
    """Parts of merged_a not covered by merged_b (both merged & sorted)."""
    out = []
    for s_, e_ in merged_a:
        cur = s_
        for bs, be in merged_b:
            if be <= cur or bs >= e_:
                continue
            if bs > cur:
                out.append([cur, bs])
            cur = max(cur, be)
            if cur >= e_:
                break
        if cur < e_:
            out.append([cur, e_])
    return out


def _sleep_bucket(v):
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


def fill_inactive_days(daily: pd.DataFrame) -> pd.DataFrame:
    """Exercise minutes and flights are only written while they happen, so a day
    on which the person did none has no row at all, which is "missing", not 0
    (a mean over only the active days is badly inflated). Where the device was
    clearly worn, a missing day is a zero day.

    Deliberately conservative: only from the first day that metric was ever
    recorded (before that there was no Apple Watch to record exercise at all) and
    only on days with heart-rate data (or steps, when there is no heart-rate
    data), i.e. when the device was on the wrist or in a pocket.
    """
    if daily.empty:
        return daily
    d = daily.copy()
    hr = d["heart_rate"].notna() if "heart_rate" in d else None
    worn = hr if hr is not None and hr.sum() >= 14 else (
        d["steps"].notna() if "steps" in d else None)
    if worn is None:
        return d
    for col in ("exercise_min", "flights"):
        if col not in d or d[col].notna().sum() == 0:
            continue
        started = d.index >= d[col].dropna().index.min()
        d.loc[d[col].isna() & worn & started, col] = 0.0
    return d


def build_sleep(records: pd.DataFrame, report: dict = None) -> pd.DataFrame:
    """One row per NIGHT (noon-to-noon buckets, so a session starting 23:00 Jan 1
    and one starting 01:30 Jan 2 both belong to 'night of Jan 1').

    Cleaning rules applied here:
      * durations use UTC, so a daylight-saving night is its true length;
      * records are grouped into sessions (silence > 3 h splits them); the
        longest is the night and anything else is a NAP, kept out of the
        night's duration, bedtime and wake time;
      * time marked Awake is subtracted from time asleep;
      * EFFICIENCY (asleep / time in bed) is only reported for nights with an
        actual time-in-bed record (iPhone InBed). Apple Watch data alone has no
        such record, and treating the sleep period as "time in bed" ignores time
        lying awake before sleep, which made Watch-only nights read ~98%;
      * CONTINUITY (asleep / the span from first sleep to last waking, so
        awakenings lower it) is the Watch-only measure. It needs Awake or stage
        records; without them it is left blank instead of a perfect 100%;
      * phone-only InBed nights get an ESTIMATED sleep duration (90% of time
        in bed), flagged in `asleep_estimated` and excluded from efficiency.
    """
    sl = records[records["type"] == SLEEP_TYPE].copy()
    if sl.empty:
        return pd.DataFrame()
    su = "start_utc" if "start_utc" in sl.columns else "start"
    eu = "end_utc" if "end_utc" in sl.columns else "end"
    sl["night"] = (sl["start"] - pd.Timedelta(hours=12)).dt.normalize()
    sl["bucket"] = sl["value"].map(_sleep_bucket)
    sl = sl[sl[eu] > sl[su]]

    rows, dropped, naps_total = [], 0, 0
    for night, grp in sl.groupby("night"):
        # (start_utc, end_utc, start_local, end_local, bucket) per interval
        ivs = sorted(zip(grp[su], grp[eu], grp["start"], grp["end"], grp["bucket"]),
                     key=lambda t: t[0])
        sessions, cur = [], [ivs[0]]
        cur_end = ivs[0][1]
        for iv in ivs[1:]:
            if iv[0] - cur_end > SESSION_GAP:
                sessions.append(cur)
                cur = [iv]
                cur_end = iv[1]
            else:
                cur.append(iv)
                cur_end = max(cur_end, iv[1])
        sessions.append(cur)

        def stats(sess):
            by = {b: _merge_list([(a, b_) for a, b_, _, _, bk in sess if bk == b])
                  for b in ("in_bed", "asleep", "deep", "rem", "awake")}
            asleep = _merge_list([tuple(x) for k in ("asleep", "deep", "rem")
                                  for x in by[k]])
            awake = by["awake"]
            asleep_net = _subtract(asleep, awake)
            return by, asleep, asleep_net, awake

        scored = []
        for sess in sessions:
            by, asleep, asleep_net, awake = stats(sess)
            hours = _length_h(asleep_net) or 0.9 * _length_h(by["in_bed"])
            scored.append((hours, sess))
        hours, main = max(scored, key=lambda t: t[0])
        if hours < MIN_NIGHT_H:                     # nothing but naps this bucket
            naps_total += len(sessions)
            dropped += 1
            continue
        naps = [(h, s_) for h, s_ in scored if s_ is not main and h > 0]
        naps_total += len(naps)

        by, asleep, asleep_net, awake = stats(main)
        asleep_h = _length_h(asleep_net)
        in_bed_all = _merge_list([tuple(x) for k in ("in_bed", "asleep", "deep", "rem", "awake")
                                  for x in by[k]])
        in_bed_h = _length_h(in_bed_all)
        has_in_bed = bool(by["in_bed"])
        estimated = asleep_h == 0 and has_in_bed
        if estimated:
            asleep_h = _length_h(by["in_bed"]) * 0.9
            in_bed_h = _length_h(by["in_bed"])
        # true efficiency: needs a real time-in-bed record
        efficiency = (round(min(asleep_h / in_bed_h, 1.0), 3)
                      if has_in_bed and not estimated and in_bed_h else np.nan)
        # continuity: asleep time over the span from first sleep to last waking
        continuity = np.nan
        if (by["awake"] or by["deep"] or by["rem"]) and not estimated:
            period = _merge_list([tuple(x) for x in asleep] + [tuple(x) for x in awake])
            span_h = (period[-1][1] - period[0][0]).total_seconds() / 3600 if period else 0
            if span_h > 0:
                continuity = round(min(asleep_h / span_h, 1.0), 3)
        start_local, end_local = main[0][2], max(m[3] for m in main)
        rows.append({
            "night": night,
            "asleep_h": round(asleep_h, 2),
            "in_bed_h": round(in_bed_h, 2),
            "deep_h": round(_length_h(_subtract(by["deep"], awake)), 2),
            "rem_h": round(_length_h(_subtract(by["rem"], awake)), 2),
            "awake_h": round(_length_h(awake), 2),
            "efficiency": efficiency,
            "continuity": continuity,
            # bedtime as hours after midnight of the night's date; 23:30 -> 23.5,
            # 01:00 next day -> 25.0 (monotonic across midnight)
            "bed_hour": (start_local - night).total_seconds() / 3600,
            "wake_hour": end_local.hour + end_local.minute / 60,
            "stages_recorded": bool(by["deep"] or by["rem"]),
            "asleep_estimated": estimated,
            "nap_h": round(sum(h for h, _ in naps), 2),
        })
    sleep = pd.DataFrame(rows)
    if sleep.empty:
        return pd.DataFrame()
    sleep = sleep.set_index("night").sort_index()
    ok = (sleep["asleep_h"] >= 0.5) & (sleep["asleep_h"] <= MAX_NIGHT_H)
    if report is not None:
        rep = report["sleep"]
        rep.update(nights_used=int(ok.sum()),
                   nights_dropped=int(dropped + (~ok).sum()),
                   naps_excluded=int(naps_total),
                   nights_estimated=int(sleep.loc[ok, "asleep_estimated"].sum()),
                   nights_without_efficiency=int(sleep.loc[ok, "efficiency"].isna().sum()),
                   nights_with_efficiency=int(sleep.loc[ok, "efficiency"].notna().sum()),
                   nights_with_continuity=int(sleep.loc[ok, "continuity"].notna().sum()))
        if rep["naps_excluded"]:
            clean_data.warn(report, f"sleep: {rep['naps_excluded']} nap(s) were kept "
                                    "out of the nightly sleep figures.")
    return sleep[ok]


MIN_CYCLE_DAYS, MAX_CYCLE_DAYS = 15, 60   # outside this a "cycle" is almost surely missed logging


MIN_MEASURED_NIGHTS = 30    # measured nights needed before estimates are left out
MIN_EFFICIENCY_NIGHTS = 20  # nights needed before an efficiency/continuity figure is reported


def select_sleep_basis(sleep: pd.DataFrame, report: dict):
    """Decide which nights feed every sleep statistic. Returns (frame, basis).

    A night with only a phone "in bed" record has no measured sleep: its duration
    is a guess (90% of time in bed). Mixing guesses with measured Watch nights is
    not harmless. On a real export every night before the Watch was a guess
    (~6.3 h) and every night after was measured (~7.8 h), which made "sleep"
    jump when the Watch arrived and made anything that happened on Watch-era days
    (workouts!) look like it improved sleep by over an hour. So whenever there are
    enough measured nights, estimates are left out of ALL sleep statistics and
    reported separately. Only a person with (almost) no measured nights falls
    back to the estimates, and that is stated.
    """
    rep = report["sleep"]
    if sleep.empty:
        rep["basis"] = "none"
        return sleep, "none"
    estimated = sleep["asleep_estimated"]
    measured = sleep[~estimated]
    rep["estimated_nights_excluded"] = 0
    if len(measured) >= MIN_MEASURED_NIGHTS:
        rep["basis"] = "measured"
        rep["estimated_nights_excluded"] = int(estimated.sum())
        if estimated.any():
            clean_data.warn(report, f"sleep: {int(estimated.sum())} night(s) had only phone "
                                    "'in bed' data, so their sleep duration can only be "
                                    "guessed. They are left out of every sleep statistic "
                                    f"(which uses the {len(measured)} measured nights).")
        return measured, "measured"
    rep["basis"] = "estimated"
    if estimated.any():
        clean_data.warn(report, f"sleep: fewer than {MIN_MEASURED_NIGHTS} nights have measured "
                                "sleep, so ALL nights are used, including "
                                f"{int(estimated.sum())} whose duration is an estimate "
                                "(90% of time in bed). Treat sleep figures as rough.")
    return sleep, "estimated"


def build_cycles(records: pd.DataFrame) -> dict:
    """Detect menstrual cycles from flow records.

    Cycle start = flow day flagged HKMenstrualCycleStart=1 in metadata, or a
    flow day >= 10 days after the previous flow day (fallback).
    A gap longer than MAX_CYCLE_DAYS almost always means periods were not
    logged, not a 90-day cycle, so such cycles are kept but marked invalid and
    left out of the cycle statistics and phase estimates.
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
        length = (nxt - s).days if nxt is not None else None
        cycles.append({
            "start": s,
            "cycle_len": length,
            "valid": length is not None and MIN_CYCLE_DAYS <= length <= MAX_CYCLE_DAYS,
            "period_len": ((max(period_days) - s).days + 1) if period_days else 1,
        })
    complete = [c for c in cycles if c["valid"]]
    return {"flow_days": days, "cycles": cycles,
            "median_cycle_len": (int(np.median([c["cycle_len"] for c in complete]))
                                 if complete else None),
            "skipped_long_gaps": sum(1 for c in cycles
                                     if c["cycle_len"] and c["cycle_len"] > MAX_CYCLE_DAYS)}


def add_cycle_phase(daily: pd.DataFrame, cycle_info: dict) -> pd.DataFrame:
    """Annotate each day with an ESTIMATED cycle_day and phase. Phases come from the
    calendar alone (period days = menstrual, roughly the last 14 days = luteal,
    the rest follicular), not from a confirmed ovulation."""
    if not cycle_info or daily.empty:
        return daily
    daily = daily.copy()
    daily["cycle_day"] = np.nan
    daily["phase"] = None
    med = cycle_info["median_cycle_len"] or 28
    for c in cycle_info["cycles"]:
        if c["cycle_len"] and not c["valid"]:
            continue                      # likely unlogged periods: no phase estimate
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
    # The figure is written once. "</" is escaped so text from the data can never
    # close the <script> element early.
    payload = json.dumps({"data": traces_, "layout": layout},
                         default=str, allow_nan=True).replace("</", "<\\/")
    cap = f"<p class='cap'>{caption}</p>" if caption else ""
    return (f'<div id="{div}" class="fig"></div>'
            f'<script>(function(){{var f={payload};'
            f'Plotly.newPlot("{div}",f.data,f.layout,'
            '{displaylogo:false,responsive:true});})();</script>' + cap)


def norm_index(mt: pd.DataFrame) -> pd.DataFrame:
    """Index each column to 100 at the average of its first three non-null months,
    so metrics on very different scales (steps vs flights) can share one axis as
    relative change. (A single first month is too noisy to be a baseline.)"""
    out = mt.astype(float).copy()
    for c in out.columns:
        valid = out[c].dropna()
        base = valid.iloc[:3].mean() if not valid.empty else np.nan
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
                    yaxis={"title": {"text": "relative to first three months (=100)"}})


# Soft, comfortable fills for bar charts (easier on the eye than the saturated
# line palette). Diverging poles stay warm/cool so sign is still obvious.
BAR_FILL = "#7ea6d4"    # soft blue — single-series bars
POS_COLOR = "#5b8fc0"   # soft blue — positive / goes with more or better
NEG_COLOR = "#dd9a97"   # soft clay — negative / goes with less or worse
GREY_FILL = "#cfd6df"   # "not clearly different from chance"
PHASE_FILL = {"menstrual": "#dd9a97", "follicular": "#88bf9c", "luteal": "#7ea6d4"}


def binned_groups(xser, yser, edges, labels):
    """Group y by binned x. Returns {label: values} in edge order (empty bins
    included; group_test discards groups that are too small)."""
    df = pd.concat([xser.rename("x"), yser.rename("y")], axis=1).dropna()
    if df.empty:
        return {}
    df["bin"] = pd.cut(df["x"], bins=edges, labels=labels, right=False)
    return {l: df.loc[df["bin"] == l, "y"].to_numpy() for l in labels}


def dose_bars(res, title, caption, ytitle, significant, height=340):
    """Bars of group means with 95% confidence intervals. `res` comes from
    stats_helpers.group_test. Grey bars mean the groups are not clearly
    different; the n for each bar is in the label and the hover."""
    groups = res["groups"]
    labels = [f"{k}  (n={g['n']})" for k, g in groups.items()]
    means = [round(g["mean"], 2) for g in groups.values()]
    err = [0 if np.isnan(g["ci_half"]) else round(g["ci_half"], 2) for g in groups.values()]
    ymax = max((m + e for m, e in zip(means, err)), default=1)
    verdict = ("The difference between bars is larger than chance alone would usually "
               f"produce (p = {res['p']:.3f})." if significant else
               "These groups are not clearly different — gaps this size are common by "
               f"chance (p = {res['p']:.2f}).")
    tr = trace("bar", labels, means, ytitle, BAR_FILL if significant else GREY_FILL,
               text=[f"{m:g}" for m in means], textposition="inside",
               insidetextanchor="start",             # label at the base, clear of the whisker
               textfont={"size": 12, "color": "#1c2733"}, cliponaxis=False,
               error_y={"type": "data", "array": err, "visible": True,
                        "color": "#6b7a8c", "thickness": 1.4},
               hovertemplate="%{x}<br>" + ytitle + ": %{y} (95% CI ± %{error_y.array})"
                             "<extra></extra>")
    fig = fig_html([tr], title, height=height,
                   caption=f"{caption} Group means are adjusted for day of week. Error bars: "
                           f"95% confidence interval. {verdict}",
                   bargap=0.55, yaxis={"title": {"text": ytitle}, "range": [0, ymax * 1.18]})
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


def linked_bar(items, title, caption):
    """Diverging horizontal bar of correlations with 95% CIs. items = dicts with
    label, r, n, ci, sig. Sorted by |r|; blue = goes with more, clay = goes with
    less, grey = not distinguishable from chance. Reads by length, not colour."""
    items = sorted(items, key=lambda it: abs(it["r"]))     # weakest first -> longest on top
    # r goes in the label: text drawn on the bar gets cut through by the CI whisker
    labels = [f"{it['label']}  (r {it['r']:+.2f}, n={it['n']}{'' if it['sig'] else ', not clear'})"
              for it in items]
    rs = [it["r"] for it in items]
    colors = [(POS_COLOR if it["r"] >= 0 else NEG_COLOR) if it["sig"] else GREY_FILL
              for it in items]
    tr = trace("bar", rs, labels, "link", orientation="h",
               marker={"color": colors},
               error_x={"type": "data", "symmetric": False,
                        "array": [round(it["ci"][1] - it["r"], 3) for it in items],
                        "arrayminus": [round(it["r"] - it["ci"][0], 3) for it in items],
                        "color": "#6b7a8c", "thickness": 1.4},
               hovertemplate="%{y}<br>correlation: %{x:+.2f}<extra></extra>")
    lim = max(0.35, min(1.0, max(max(abs(it["ci"][0]), abs(it["ci"][1])) for it in items) + 0.1))
    fig = fig_html([tr], title, height=130 + 46 * len(items), caption=caption,
                   bargap=0.55, margin={"l": 290, "r": 40, "t": 55, "b": 42},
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


def clock_label(hours_after_midnight: float) -> str:
    """'HH:MM' for a time given as hours (may exceed 24). Minutes carry into the
    hour: 23.995 h is 00:00, not 23:00."""
    total = int(round(hours_after_midnight * 60)) % (24 * 60)
    return f"{total // 60:02d}:{total % 60:02d}"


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
    if p.get("age_at_export") is not None:
        age = f"{p['age_at_export']} yrs"
    elif p.get("birth_year"):
        age = f"{d1.year - int(p['birth_year'])} yrs"
    else:
        age = ""
    kpis = [
        kpi("Data span", f"{data['span_days']} days", f"{d0.date()} → {d1.date()}"),
        kpi("Records", f"{data['record_total']:,}", f"{data['record_types']} data types"),
        kpi("Workouts", f"{len(data['workouts']):,}"),
        kpi("Profile", html_mod.escape(str(p.get("biological_sex", "–"))), age),
    ]
    if "steps" in daily.columns and daily["steps"].notna().any():
        kpis.append(kpi("Avg steps/day", f"{daily['steps'].mean():,.0f}"))
    if not sleep.empty:
        slq = data["quality"]["sleep"]
        left_out = slq.get("estimated_nights_excluded", 0)
        kpis.append(kpi("Avg sleep", f"{sleep['asleep_h'].mean():.1f} h",
                        f"{len(sleep)} nights measured"
                        + (f" · {left_out} phone-only left out" if left_out else
                           " (estimates included)" if slq.get("basis") == "estimated" else "")))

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
    if "steps" in daily.columns and daily["steps"].notna().any():
        habits.append(("Avg steps / day", f"{daily['steps'].mean():,.0f}"))
        wd = daily.groupby(daily.index.dayofweek)["steps"].mean()
        habits.append(("Most active day", weekdays[int(wd.idxmax())]))
    if "exercise_min" in daily.columns:
        habits.append(("Avg exercise / day", f"{daily['exercise_min'].mean():.0f} min"))
    if not sleep.empty:
        habits.append(("Avg sleep / night", f"{sleep['asleep_h'].mean():.1f} h"))
        bh = float(sleep["bed_hour"].mean()) % 24
        habits.append(("Typical bedtime", clock_label(bh)))
        if sleep["efficiency"].notna().sum() >= MIN_EFFICIENCY_NIGHTS:
            habits.append((f"Sleep efficiency ({int(sleep['efficiency'].notna().sum())} nights)",
                           f"{sleep['efficiency'].mean() * 100:.0f}%"))
        if sleep["continuity"].notna().sum() >= MIN_EFFICIENCY_NIGHTS:
            habits.append((f"Sleep continuity ({int(sleep['continuity'].notna().sum())} nights)",
                           f"{sleep['continuity'].mean() * 100:.0f}%"))
        is_we = weekend_nights(sleep.index)
        if is_we.sum() >= 5 and (~is_we).sum() >= 5:
            gap = float(sleep[is_we]["asleep_h"].mean()
                        - sleep[~is_we]["asleep_h"].mean()) * 60
            habits.append(("Weekend (Fri/Sat) vs other nights",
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
               "total_records": int(data["record_total"]), "profile": p}
    return html, summary


STRENGTH_TYPES = {"TraditionalStrengthTraining", "FunctionalStrengthTraining",
                  "CoreTraining"}


def weekly_guideline(daily: pd.DataFrame, workouts: pd.DataFrame, weeks: int = 12) -> dict:
    """Precomputed weekly figures for the activity guidelines (150 min/week
    aerobic, strength on 2+ days), so the LLM does not have to estimate them from
    monthly averages. Uses complete weeks (Mon-Sun) with data on at least 5 days,
    scaled to 7 days; the most recent `weeks` of them."""
    if daily.empty or "exercise_min" not in daily.columns:
        return {}
    ex = daily["exercise_min"].dropna()
    if ex.empty:
        return {}
    wk = daily["exercise_min"].resample("W-SUN").agg(["sum", "count"])
    wk = wk[(wk["count"] >= 5) & (wk.index <= ex.index.max())]
    wk["minutes"] = wk["sum"] * 7.0 / wk["count"]
    recent = wk.tail(weeks)
    if recent.empty:
        return {}
    out = {
        "weeks_used": int(len(recent)),
        "avg_weekly_exercise_min": round(float(recent["minutes"].mean()), 0),
        "median_weekly_exercise_min": round(float(recent["minutes"].median()), 0),
        "weeks_meeting_150_min_pct": round(float((recent["minutes"] >= 150).mean() * 100), 0),
        "all_weeks_meeting_150_min_pct": round(float((wk["minutes"] >= 150).mean() * 100), 0),
        "definitions": ("Exercise minutes are Apple's brisk-activity minutes (roughly "
                        "moderate-intensity equivalent). Weeks are complete Mon-Sun weeks "
                        "with at least 5 days of data, scaled to 7 days."),
    }
    if not workouts.empty:
        st = workouts[workouts["activity"].isin(STRENGTH_TYPES)]
        days = pd.to_datetime(st["date"]).dt.normalize().drop_duplicates()
        counts = [int(((days > end - pd.Timedelta(days=7)) & (days <= end)).sum())
                  for end in recent.index]
        out["avg_strength_days_per_week"] = round(float(np.mean(counts)), 1)
        out["weeks_with_2plus_strength_days_pct"] = round(
            float(np.mean([c >= 2 for c in counts]) * 100), 0)
        out["strength_definition"] = ("days with a workout recorded as traditional or "
                                      "functional strength training, or core training")
    return out


def sec_activity(daily, workouts):
    if daily.empty or "steps" not in daily.columns or not daily["steps"].notna().any():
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
            "to your first three months (set to 100). A line at 120 means that metric is 20% "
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
               "workout_types": wsum,
               "weekly_guideline_metrics": weekly_guideline(daily, workouts)}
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
            "Each line is shown relative to your first three months (=100) so metrics on "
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
    mt = sleep[["asleep_h", "in_bed_h", "efficiency", "continuity"]].resample("MS").mean().round(3)

    # Weekday vs weekend duration + bedtime shift (social jetlag) — not in Health.
    is_we = weekend_nights(sleep.index)
    wke, wnd = sleep[~is_we], sleep[is_we]
    weekend_gap = None
    if len(wke) >= 5 and len(wnd) >= 5:
        wk_h, we_h = float(wke["asleep_h"].mean()), float(wnd["asleep_h"].mean())
        bed_shift = float(wnd["bed_hour"].mean() - wke["bed_hour"].mean())
        weekend_gap = {"weekday_h": round(wk_h, 2), "weekend_h": round(we_h, 2),
                       "weekend_bed_shift_h": round(bed_shift, 2),
                       "definition": "weekend nights = Friday and Saturday nights "
                                     "(the nights before a day off); weekday = Sun-Thu"}
        shift_txt = (f"On weekend nights you go to bed about {abs(bed_shift) * 60:.0f} min "
                     + ("later" if bed_shift > 0 else "earlier")
                     + f" and sleep {abs(we_h - wk_h) * 60:.0f} min "
                     + ("more" if we_h >= wk_h else "less") + ".")
        wke_vals = [round(wk_h, 2), round(we_h, 2)]
        parts.append("<div class='chart-col'>" + fig_html([
            trace("bar", ["Weekday", "Weekend"], wke_vals, "hours asleep", BAR_FILL,
                  text=[f"{v:g}" for v in wke_vals], textposition="outside",
                  textfont={"size": 12, "color": "#1c2733"}, cliponaxis=False,
                  hovertemplate="%{x}<br>%{y} h asleep<extra></extra>")],
            "Sleep: weeknights vs weekend nights", height=320, bargap=0.55,
            yaxis={"title": {"text": "hours asleep"},
                   "range": [0, max(wke_vals) * 1.18]},
            caption="Average hours asleep on weeknights (Sun–Thu) vs weekend nights (Fri and "
                    "Sat, the nights before a day off). " + shift_txt
                    + " A large weekend catch-up (“social jet lag”) usually points to "
                    "not getting enough sleep during the week.") + "</div>")

    # Efficiency and continuity are different measures with different data needs:
    # draw each only when there are enough nights behind it (and say which nights).
    n_eff, n_cont = int(sleep["efficiency"].notna().sum()), int(sleep["continuity"].notna().sum())
    for col, label, n, caption in (
            ("efficiency", "Sleep efficiency", n_eff,
             "Sleep efficiency = time asleep ÷ time in bed, averaged per month, using only "
             f"the {n_eff} nights with an iPhone “in bed” record. Higher is better: it "
             "means less time lying awake. Below ~85% often means trouble falling or "
             "staying asleep."),
            ("continuity", "Sleep continuity (Apple Watch)", n_cont,
             "Sleep continuity = time asleep ÷ the span from first falling asleep to last "
             f"waking, averaged per month over {n_cont} nights with awake or stage data, so "
             "wake-ups during the night lower it. It leaves out time lying awake BEFORE "
             "falling asleep, which the Watch does not record, so it reads higher than true "
             "sleep efficiency and the 85% rule of thumb does not apply to it.")):
        if n >= MIN_EFFICIENCY_NIGHTS and mt[col].notna().any():
            pct = (mt[col] * 100).round(1)
            parts.append(fig_html([
                trace("scatter", mt.index, pct.values, f"{label.lower()} (%)", PALETTE[2],
                      mode="lines+markers", line={"color": PALETTE[2], "width": 3})],
                f"{label} by month", height=320,
                yaxis={"title": {"text": f"{col} (%)"}, "range": [60, 100]},
                caption=caption))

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
                                  if n_eff >= MIN_EFFICIENCY_NIGHTS else None),
               "efficiency_nights": n_eff,
               "avg_continuity": (round(float(sleep["continuity"].mean()), 3)
                                  if n_cont >= MIN_EFFICIENCY_NIGHTS else None),
               "continuity_nights": n_cont,
               "efficiency_note": ("efficiency = asleep / time in bed, only for nights with "
                                   "an iPhone in-bed record. continuity = asleep / sleep "
                                   "period (no time awake before sleep onset), so it reads "
                                   "higher; never apply the 85% efficiency threshold to it."),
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
            "first three months (=100). This makes it easy to spot which measurements are "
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
    comp = [c for c in cycle_info["cycles"] if c["valid"]]
    skipped = cycle_info.get("skipped_long_gaps", 0)
    periods = [c["period_len"] for c in cycle_info["cycles"]]
    kpis = [kpi("Cycles detected", len(cycle_info["cycles"])),
            kpi("Median cycle", f"{cycle_info['median_cycle_len'] or '–'} days"),
            kpi("Median period", f"{int(np.median(periods))} days")]
    parts.append(f"<div class='kpis'>{''.join(kpis)}</div>")
    if skipped:
        parts.append(f"<div class='insight'>{skipped} gap(s) longer than "
                     f"{MAX_CYCLE_DAYS} days were treated as periods that were not "
                     "logged, not as real cycles, and are left out of the cycle "
                     "statistics and phase estimates.</div>")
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
        if len(comp) < 3:
            parts.append("<div class='insight'>Cycle lengths range "
                         f"{min(lens)}–{max(lens)} days. Three or more completed cycles "
                         "are needed before regularity can be judged.</div>")
        else:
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
        phased = daily.dropna(subset=["phase"])
        order = [p for p in ("menstrual", "follicular", "luteal") if p in set(phased["phase"])]
        if pcols and order:
            minis = []
            for c in pcols:
                stats_ = {p: sh.mean_ci(phased.loc[phased["phase"] == p, c]) for p in order}
                stats_ = {p: v for p, v in stats_.items() if v["n"] >= 5}
                if not stats_:
                    continue
                phase_summary[c] = {p: {"mean": round(v["mean"], 2), "n": v["n"]}
                                    for p, v in stats_.items()}
                # Dots with confidence intervals on an automatic axis: bars from zero
                # would hide differences like 36.4 vs 36.7 degrees.
                minis.append(fig_html([trace(
                    "scatter", list(stats_), [round(v["mean"], 2) for v in stats_.values()],
                    c.replace("_", " "), mode="markers",
                    marker={"size": 12, "color": [PHASE_FILL[p] for p in stats_],
                            "line": {"width": 1, "color": "#6b7a8c"}},
                    error_y={"type": "data", "visible": True, "color": "#6b7a8c",
                             "array": [0 if np.isnan(v["ci_half"]) else round(v["ci_half"], 2)
                                       for v in stats_.values()]})],
                    c.replace("_", " "), height=260,
                    margin={"l": 48, "r": 30, "t": 44, "b": 35}, showlegend=False))
            if minis:
                parts.append("<h3>Averages by estimated cycle phase</h3>"
                             f"<div class='grid2'>{''.join(minis)}</div>"
                             "<p class='cap'>Each dot is a phase average with its 95% confidence "
                             "interval (the axis does not start at zero, so small shifts are "
                             "visible). Phases are estimated from the calendar alone: period "
                             "days, then roughly the last 14 days of the cycle as luteal. They "
                             "are not confirmed ovulation, and overlapping intervals mean no "
                             "clear difference.</p>")
    parts.append("</section>")
    summary = {"cycles_detected": len(cycle_info["cycles"]),
               "median_cycle_len": cycle_info["median_cycle_len"],
               "cycle_lengths": [c["cycle_len"] for c in comp],
               "long_gaps_excluded": skipped,
               "phase_averages": phase_summary,
               "phase_note": "phases are calendar estimates, not confirmed ovulation"}
    return "".join(parts), summary


def _group_summary(res, q, sig):
    return {"means": {k: round(g["mean"], 2) for k, g in res["groups"].items()},
            "n": {k: g["n"] for k, g in res["groups"].items()},
            "p": res["p"], "q": q, "significant": sig}


def sec_interactions(daily, sleep, workouts, cycle_info):
    """Cross-metric analysis: how behaviours interact.

    Every comparison is first computed and tested; ALL p-values are then
    adjusted together (Benjamini-Hochberg), and only comparisons that survive are
    called patterns. The rest are drawn grey and described as "not clear", so
    looking at many things cannot manufacture findings.
    """
    intro = ("<section id='interactions'><h2>How your metrics interact</h2>"
             "<p class='muted'>This section examines how your behaviours line up with one "
             "another — how exercise relates to your sleep, and how your sleep relates to "
             "next-day recovery. These are patterns in <i>your own</i> data: they show what "
             "tends to occur together, not proof that one causes the other. Because so many "
             "comparisons are possible, each one is tested against chance and only the "
             "ones that clear that bar are called patterns; grey means \"not clear\". "
             "Weekday effects are removed first, and the tests respect that consecutive days "
             "resemble each other, so neither weekends nor slow drifts create false links.</p>")
    jobs = []           # computed first, rendered after false-discovery control
    refs = []           # every comparison made; each is a dict carrying its own "p"

    def add(kind, key, res, **extra):
        if res is None:
            return
        job = {"kind": kind, "key": key, "res": res, "p": res["p"], **extra}
        jobs.append(job)
        refs.append(job)

    # Day D metrics joined with the night STARTING on day D.
    j = (daily.join(sleep[["asleep_h", "efficiency"]], how="inner")
         if not sleep.empty and not daily.empty else pd.DataFrame())

    # --- 1) daily habits vs that night's sleep ---
    sleep_links = []
    if not j.empty:
        for label, col in [("More exercise", "exercise_min"), ("More steps", "steps")]:
            if col in j.columns:
                res = sh.corr_test(j[col], j["asleep_h"])
                if res:
                    sleep_links.append({"label": label, "col": col, **res})
        refs.extend(sleep_links)

    # Group comparisons use the outcome with day-of-week effects removed (so a weekend
    # pattern cannot create a difference between groups) and block permutations
    # (so streaks and slow drifts cannot either). Bars show the adjusted means.
    asleep_adj = sh.adjust_weekday(sleep["asleep_h"]) if not sleep.empty else None
    gt = sh.group_test_aligned

    # --- 2) sleep by how much you exercised ---
    if not j.empty and "exercise_min" in j.columns:
        labels = ["0", "1–19", "20–39", "40–59", "60+"]
        grp = pd.cut(j["exercise_min"], [0, 1, 20, 40, 60, np.inf], labels=labels,
                     right=False).astype(object)
        add("bins", "sleep_by_exercise_bin", gt(asleep_adj.reindex(j.index), grp, order=labels),
            title="Sleep by how much you exercised", ytitle="hours asleep",
            caption="Your average sleep grouped by that day's exercise minutes. "
                    "n = number of nights in each group.")

    # --- workout-based interactions (need workouts + sleep) ---
    sl = None
    if not sleep.empty and not workouts.empty:
        wo_days = set(workouts["date"])
        sl = sleep.copy()
        sl["workout_day"] = [d.date() in wo_days for d in sl.index]
        lab = pd.Series(np.where(sl["workout_day"], "workout day", "rest day"), index=sl.index)
        add("workout_rest", "sleep_workout_vs_rest_day_h",
            gt(asleep_adj, lab, order=["workout day", "rest day"]))

        wd = workouts.copy()
        wd["tod"] = pd.cut(wd["start_hour"], [0, 12, 17, 24],
                           labels=["morning", "afternoon", "evening"], right=False)
        last_wo = wd.sort_values("start").groupby("date")["tod"].last()
        sl["tod"] = pd.Series([last_wo.get(d.date()) for d in sl.index],
                              index=sl.index).astype(object)
        add("bins", "sleep_by_workout_time_of_day",
            gt(asleep_adj, sl["tod"], order=["morning", "afternoon", "evening"]),
            title="Sleep by when you worked out", ytitle="hours asleep",
            caption="Average sleep on nights after a morning, afternoon, or evening "
                    "workout. n = nights.")

        last_type = wd.sort_values("start").groupby("date")["activity"].last()
        sl["wtype"] = pd.Series([last_type.get(d.date()) for d in sl.index],
                                index=sl.index).astype(object)
        g = gt(asleep_adj, sl["wtype"])
        if g:
            g["groups"] = dict(sorted(g["groups"].items(), key=lambda kv: -kv[1]["mean"]))
        add("bins", "sleep_by_workout_type", g,
            title="Sleep after each workout type", ytitle="hours asleep",
            caption="Average sleep on nights following each workout type (types with at "
                    "least 10 nights). n = nights.")

    # --- 5) recovery: what's linked to next-day HRV ---
    rec_links = []
    if not sleep.empty and "hrv" in daily.columns:
        hrv_next = daily["hrv"].copy()
        hrv_next.index = hrv_next.index - pd.Timedelta(days=1)   # D+1 value -> row D
        rec = pd.DataFrame({"asleep_h": sleep["asleep_h"]})
        for c in ("exercise_min", "steps"):
            if c in daily.columns:
                rec[c] = daily[c]
        rec["hrv_next"] = hrv_next.reindex(rec.index)
        for label, col in [("More sleep", "asleep_h"), ("More exercise", "exercise_min"),
                           ("More steps", "steps")]:
            if col in rec.columns:
                res = sh.corr_test(rec[col], rec["hrv_next"])
                if res:
                    rec_links.append({"label": label, "col": col, **res})
        refs.extend(rec_links)
        hlabels = ["<6h", "6–7h", "7–8h", "8h+"]
        hgrp = pd.cut(rec["asleep_h"], [0, 6, 7, 8, np.inf], labels=hlabels,
                      right=False).astype(object)
        add("bins", "next_hrv_by_sleep_bin",
            gt(sh.adjust_weekday(rec["hrv_next"]), hgrp, order=hlabels),
            title="Next-day recovery by last night's sleep", ytitle="next-day HRV (ms)",
            caption="Your average next-morning HRV grouped by how long you slept the night "
                    "before. n = nights.")

    # --- 6) weekly activity vs resting HR (slow-moving) ---
    weekly = None
    if ("steps" in daily.columns and "resting_hr" in daily.columns
            and daily["steps"].notna().any()):
        wk = daily[["steps", "resting_hr"]].resample("W").mean()
        weekly = sh.corr_test(wk["steps"], wk["resting_hr"], min_n=sh.MIN_WEEKLY_N,
                              adjust_weekday=False, block=sh.BLOCK_WEEKS)
        if weekly:
            refs.append(weekly)

    # --- 7) cycle phase interactions (calendar-estimated phases) ---
    if cycle_info and "phase" in daily.columns and not sleep.empty:
        phases = ["menstrual", "follicular", "luteal"]
        phase_series = daily["phase"].astype(object)
        add("cycle_sleep", "sleep_by_cycle_phase",
            gt(asleep_adj.reindex(daily.index), phase_series, order=phases))
        if "exercise_min" in daily.columns:
            add("cycle_ex", "exercise_by_cycle_phase",
                gt(sh.adjust_weekday(daily["exercise_min"]), phase_series, order=phases))

    # --- false-discovery control across EVERYTHING above ---
    for ref, q in zip(refs, sh.bh_adjust([r["p"] for r in refs])):
        ref["q"] = q
        ref["sig"] = q < sh.ALPHA_Q

    # ------------------------------ render ------------------------------
    parts, findings, correlations = [intro], [], {}

    def note(text, warn=False):
        findings.append(text.replace("<b>", "").replace("</b>", ""))
        parts.append(f"<div class='insight{' warn' if warn else ''}'>{text}</div>")

    def links_chart(items, title, caption, family, what):
        if len(items) < 2:
            return
        parts.append(linked_bar(items, title, caption))
        correlations[family] = {it["label"]: {**{k: it[k] for k in ("r", "n", "p", "ci", "q")},
                                              "significant": it["sig"]} for it in items}
        if not any(it["sig"] for it in items):
            note(f"None of the links to {what} stands out from chance in your data yet — "
                 "more days of data may change that.")

    links_chart(sleep_links, "What's linked to your sleep",
                "Each bar is how strongly a daily habit tracks with that night's sleep, "
                "with its 95% confidence interval. Blue points right = goes with MORE "
                "sleep; red left = LESS; grey = not distinguishable from chance.",
                "linked_to_sleep", "your sleep")

    by_key = {job["key"]: job for job in jobs}

    def render_bins(key):
        job = by_key.get(key)
        if not job:
            return
        parts.append(dose_bars(job["res"], job["title"], job["caption"], job["ytitle"],
                               job["sig"]))
        correlations[key] = _group_summary(job["res"], job["q"], job["sig"])
        if job["sig"] and key == "sleep_by_workout_time_of_day":
            means = pd.Series({k: g["mean"] for k, g in job["res"]["groups"].items()})
            note(f"You sleep longest after <b>{means.idxmax()}</b> workouts "
                 f"({means.max():.2f} h) and shortest after <b>{means.idxmin()}</b> "
                 f"({means.min():.2f} h).", warn=str(means.idxmin()) == "evening")

    render_bins("sleep_by_exercise_bin")
    job = by_key.get("sleep_workout_vs_rest_day_h")
    if job:
        gs = job["res"]["groups"]
        a, b = gs["workout day"]["mean"], gs["rest day"]["mean"]
        verdict = ("" if job["sig"] else " — no clear difference (gaps this size are common "
                                         "by chance)")
        note(f"Nights after workout days: <b>{a:.2f} h</b> sleep vs <b>{b:.2f} h</b> on "
             f"rest days ({'+' if a >= b else ''}{a - b:.2f} h){verdict}.")
        correlations[job["key"]] = _group_summary(job["res"], job["q"], job["sig"])
        correlations[job["key"]].update({"workout_day": round(a, 2), "rest_day": round(b, 2)})
    render_bins("sleep_by_workout_time_of_day")
    render_bins("sleep_by_workout_type")

    links_chart(rec_links, "What's linked to your next-day recovery (HRV)",
                "HRV the next morning is a recovery signal — higher usually means better "
                "recovered. Each bar shows how strongly a habit tracks with it, with its 95% "
                "confidence interval. Blue right = better recovery; red left = worse; grey = "
                "not distinguishable from chance. Association, not cause.",
                "linked_to_recovery", "your next-day recovery")
    render_bins("next_hrv_by_sleep_bin")

    if weekly:
        correlations["steps_vs_resting_hr_weekly"] = {
            **{k: weekly[k] for k in ("r", "n", "p", "ci", "q")}, "significant": weekly["sig"]}
        if weekly["sig"]:
            trend = ("more active weeks tend to have a LOWER resting heart rate"
                     if weekly["r"] < 0 else
                     "more active weeks tend to have a HIGHER resting heart rate")
        else:
            trend = "no clear link"
        note(f"Week-to-week, steps vs resting heart rate: {trend} "
             f"(r = {weekly['r']}, n = {weekly['n']} weeks).")

    job = by_key.get("sleep_by_cycle_phase")
    if job:
        pm = {k: g["mean"] for k, g in job["res"]["groups"].items()}
        correlations[job["key"]] = _group_summary(job["res"], job["q"], job["sig"])
        note("Sleep by estimated cycle phase: "
             + ", ".join(f"{k} {v:.2f} h" for k, v in pm.items())
             + (" (see the Menstrual Cycle section)." if job["sig"] else
                " — no clear difference between phases."))
    job = by_key.get("exercise_by_cycle_phase")
    if job:
        correlations[job["key"]] = _group_summary(job["res"], job["q"], job["sig"])

    if len(parts) <= 1 and not findings:
        parts.append("<p class='muted'>Not enough overlapping data yet for "
                     "cross-metric findings — they appear as more data accumulates "
                     "(this needs sleep plus activity/heart data on at least "
                     f"{sh.MIN_CORR_N} shared days).</p>")
    parts.append("</section>")
    return "".join(parts), {"correlations": correlations, "findings": findings,
                            "method": ("Spearman correlations and group comparisons with "
                                       "block-permutation p-values (blocks of consecutive days, "
                                       "so day-to-day autocorrelation is respected); weekday "
                                       "effects removed from every comparison; "
                                       f"Benjamini-Hochberg false-discovery control at "
                                       f"q < {sh.ALPHA_Q}; 'significant' marks comparisons "
                                       "that survive. Minimum n: "
                                       f"{sh.MIN_CORR_N} days, {sh.MIN_GROUP_N} nights per group.")}


def sec_quality(quality: dict):
    """Dashboard section: what the cleaning layer changed, so nothing is silent."""
    rec, wo, dly, slp = (quality[k] for k in ("records", "workouts", "daily", "sleep"))
    edge = dly.get("edge_days_excluded", [])
    nowear = dly.get("no_wear_days_excluded", {})
    rows = [
        ("Records read", rec.get("read", 0)),
        ("Exact duplicate records removed", rec.get("exact_duplicates_removed", 0)),
        ("Records with unreadable dates removed", rec.get("invalid_dates_removed", 0)),
        ("Records with non-numeric values removed", rec.get("non_numeric_removed", 0)),
        ("Implausible readings removed (sensor glitches, typos)", rec.get("implausible_removed", 0)),
        ("Readings converted to standard units", rec.get("unit_conversions", 0)
         + wo.get("unit_conversions", 0)),
        ("Duplicate workouts merged", wo.get("duplicates_merged", 0)),
        ("Workouts removed (impossible duration)", wo.get("invalid_duration_removed", 0)),
        ("Partial days excluded from totals (first / last day)", len(edge)),
        ("Days excluded as device not worn", max(nowear.values()) if nowear else 0),
        ("Naps kept out of nightly sleep", slp.get("naps_excluded", 0)),
        ("Nights with only a phone 'in bed' record (duration guessed)", slp.get("nights_estimated", 0)),
        ("…of which left out of every sleep statistic", slp.get("estimated_nights_excluded", 0)),
        ("Nights without an efficiency figure (no in-bed signal)",
         slp.get("nights_without_efficiency", 0)),
    ]
    esc = html_mod.escape       # warnings and unit names come from the export itself
    body = "".join(f"<tr><th>{esc(label)}</th><td>{n:,}</td></tr>" for label, n in rows)
    metrics = []
    for name, m in sorted(quality["metrics"].items()):
        if "days_with_data" not in m:
            continue
        units = esc(", ".join(f"{u} ({n:,})" for u, n in m.get("units_seen", {}).items())) or "–"
        metrics.append(
            f"<tr><th>{esc(name.replace('_', ' '))}</th><td>{m['days_with_data']:,}</td>"
            f"<td>{m['coverage_pct']:.0f}%</td><td>{m['first']} → {m['last']}</td>"
            f"<td>{units}</td><td>{m.get('implausible_removed', 0):,}</td></tr>")
    warns = "".join(f"<div class='insight warn'>{esc(w)}</div>" for w in quality["warnings"])
    cov = ("<h3>Coverage by metric</h3><table class='tbl'><thead><tr><th>metric</th>"
           "<th>days with data</th><th>coverage</th><th>first → last</th>"
           "<th>units as exported (records)</th><th>outliers removed</th></tr></thead>"
           f"<tbody>{''.join(metrics)}</tbody></table>") if metrics else ""
    html = ("<section id='quality'><h2>Data quality</h2>"
            "<p class='muted'>Apple exports raw samples in your own units, from every "
            "device and app you use. Before any analysis the data is cleaned: units are "
            "standardised, impossible readings and duplicates are removed, and partial "
            "or not-worn days are left out of totals. This is exactly what changed.</p>"
            + (f"<h3>Things worth knowing</h3>{warns}" if warns else "")
            + f"<h3>What was cleaned</h3><table class='tbl'><tbody>{body}</tbody></table>"
            + cov + "</section>")
    return html, {}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def compact_quality(quality: dict) -> dict:
    """Counts-only digest of the cleaning report, for the LLM to caveat its advice
    (for example: most sleep nights are estimates)."""
    sl, wo, dly, rec = quality["sleep"], quality["workouts"], quality["daily"], quality["records"]
    return {
        "sleep_nights_used": sl.get("nights_used"),
        "sleep_nights_estimated_from_phone_only": sl.get("nights_estimated"),
        "sleep_estimated_nights_excluded_from_statistics": sl.get("estimated_nights_excluded"),
        "sleep_statistics_basis": sl.get("basis"),
        "sleep_nights_without_efficiency": sl.get("nights_without_efficiency"),
        "sleep_nights_with_true_efficiency": sl.get("nights_with_efficiency"),
        "sleep_nights_with_continuity": sl.get("nights_with_continuity"),
        "naps_kept_out_of_nights": sl.get("naps_excluded"),
        "days_excluded_as_not_worn": max(dly.get("no_wear_days_excluded", {}).values(), default=0),
        "duplicate_workouts_merged": wo.get("duplicates_merged"),
        "implausible_readings_removed": rec.get("implausible_removed"),
    }


def analyze(input_dir: str, output_dir: str, min_days: int = MIN_DAYS) -> dict:
    os.makedirs(output_dir, exist_ok=True)

    data = load_data(input_dir, min_days)
    quality = data["quality"]
    records = data["records"]
    daily = fill_inactive_days(build_daily(records))
    daily = clean_data.clean_daily(daily, records["start"].min(),
                                   records["start"].max(), quality)
    clean_data.coverage(daily, quality)
    sleep, sleep_basis = select_sleep_basis(build_sleep(records, quality), quality)
    cycle_info = build_cycles(records)
    daily = add_cycle_phase(daily, cycle_info)

    sections, summary = [], {}
    for name, (html, s) in {
        "overview": sec_overview(data, daily, sleep),
        "quality": sec_quality(quality),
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
<script src="{PLOTLY_CDN}" integrity="{PLOTLY_SRI}" crossorigin="anonymous" charset="utf-8"></script></head><body>
<header><h1>Your Health Dashboard</h1>
<p>Apple Health analysis (identifiers removed) · {data['span_days']} days of data
· generated by apple-health-insights</p></header>
<nav>{nav}</nav><main>{body}</main>
<footer>All analysis ran locally on this computer (charts library loads from
cdn.plot.ly). This dashboard is informational and not medical advice.</footer>
<script>
/* Charts are drawn before the grid has its final width, which left some small
   panels clipped (points cut off). Re-measure every chart once layout is done. */
window.addEventListener("load", function () {{
  document.querySelectorAll(".fig").forEach(function (el) {{
    try {{ Plotly.Plots.resize(el); }} catch (e) {{}}
  }});
}});
</script>
</body></html>"""

    dash_path = os.path.join(output_dir, "dashboard.html")
    with open(dash_path, "w", encoding="utf-8") as f:
        f.write(page)

    qual_path = os.path.join(output_dir, "data_quality.json")
    with open(qual_path, "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2, default=str)

    if "sleep" in summary:
        summary["sleep"]["basis"] = sleep_basis
        summary["sleep"]["estimated_nights_excluded"] = quality["sleep"].get(
            "estimated_nights_excluded", 0)
        summary["sleep"]["basis_note"] = (
            "all sleep statistics use nights with MEASURED sleep only; nights with only a "
            "phone 'in bed' record are left out because their duration can only be guessed"
            if sleep_basis == "measured" else
            "fewer than 30 measured nights, so estimated nights are included: treat sleep "
            "figures as rough")
    summary["data_quality"] = compact_quality(quality)
    # NB: no input path here - a path like /Users/<name>/... would end up in the
    # summary file and, from there, in what step 3 sends to an LLM.
    summary["_meta"] = {"min_days_threshold": min_days,
                        "biological_sex": data["profile"].get("biological_sex", "")}
    sum_path = os.path.join(output_dir, "analysis_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    return {"dashboard": dash_path, "summary": sum_path, "quality": qual_path,
            "sections": [n for n, _ in sections]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Clean and analyze Apple Health data (output of step 1)")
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
