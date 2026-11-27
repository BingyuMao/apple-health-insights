#!/usr/bin/env python3
"""
Step 2a — data cleaning (runs first inside step 2, before any analysis).

Step 1 only de-identifies: it copies values through exactly as Apple exported
them. Apple exports in the user's own units and keeps every raw sample, so an
analysis that trusts the export inherits its quirks. This module is the layer
that fixes them, and it records everything it did so nothing is silent:

  * UNITS      lb/mi/degF/kJ/... are converted to kg/km/degC/kcal/... per record
               (percentages exported as fractions are scaled to %).
  * VALUES     physiologically impossible readings (a resting HR of 0, a 700 kg
               weight) are dropped, with per-metric counts.
  * DUPLICATES exact duplicate records, and the same workout logged by two
               sources, are merged.
  * TIME       timestamps keep their UTC offset so durations are real elapsed
               time (a daylight-saving night is not off by an hour) while days
               are still bucketed by the local clock.
  * DAYS       the first and last calendar day of an export are partial by
               construction, and days when the phone/watch was clearly not worn
               are not real zero-activity days; both are excluded from totals.

Everything is summarised in a quality report (written to data_quality.json and
shown on the dashboard).

The ranges below are deliberately wide: they exist to catch sensor glitches and
typos, not to judge anyone's health.
"""

import numpy as np
import pandas as pd

# Map raw HK identifiers -> the short metric names used throughout step 2.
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

# Metrics that accumulate over the day (everything else is averaged).
SUM_METRICS = ("steps", "distance_km", "active_energy", "basal_energy",
               "exercise_min", "flights")

# ---------------------------------------------------------------------------
# Unit conversion tables (target unit is the metric's canonical unit)
# ---------------------------------------------------------------------------
_ENERGY = {"kcal": 1.0, "Cal": 1.0, "kJ": 1 / 4.184, "J": 1 / 4184.0, "cal": 0.001}
LINEAR = {
    "weight_kg": {"kg": 1.0, "lb": 0.45359237, "g": 0.001, "st": 6.35029318,
                  "oz": 0.028349523125},
    "distance_km": {"km": 1.0, "mi": 1.609344, "m": 0.001, "ft": 0.0003048,
                    "yd": 0.0009144},
    "active_energy": _ENERGY,
    "basal_energy": _ENERGY,
    "exercise_min": {"min": 1.0, "s": 1 / 60.0, "hr": 60.0, "h": 60.0},
    "hrv": {"ms": 1.0, "s": 1000.0},
}
TEMPERATURE = {
    "degC": lambda v: v,
    "degF": lambda v: (v - 32.0) * 5.0 / 9.0,
    "K": lambda v: v - 273.15,
}
TEMPERATURE_METRICS = ("body_temp", "basal_temp", "wrist_temp")
# Apple exports these as fractions (0.97) labelled "%". Scale per record.
PERCENT_METRICS = ("spo2", "body_fat")

# Wide plausibility ranges, applied AFTER unit conversion (inclusive).
RECORD_RANGES = {
    "heart_rate": (25, 250), "resting_hr": (30, 150), "walking_hr": (40, 220),
    "hrv": (5, 300), "weight_kg": (20, 400), "bmi": (10, 80),
    "body_fat": (3, 70), "body_temp": (30, 43), "basal_temp": (34, 40),
    "wrist_temp": (28, 40), "resp_rate": (4, 60), "spo2": (70, 100),
    "vo2max": (10, 90),
    # per-record caps for accumulating metrics (a single sample, not a day)
    "steps": (0, 50_000), "distance_km": (0, 300), "active_energy": (0, 10_000),
    "basal_energy": (0, 10_000), "exercise_min": (0, 1_440), "flights": (0, 1_500),
}
# Whole-day caps for accumulating metrics.
DAILY_RANGES = {
    "steps": 100_000, "distance_km": 400, "active_energy": 10_000,
    "basal_energy": 8_000, "exercise_min": 1_440, "flights": 1_500,
}
# Metrics where a near-zero day almost always means "device not worn".
NO_WEAR_METRICS = ("steps", "distance_km", "active_energy")
NO_WEAR_FRACTION = 0.05      # of the metric's median day

WORKOUT_MAX_MIN = 24 * 60
WORKOUT_MAX_KCAL = 10_000
WORKOUT_MAX_KM = 1_000
WORKOUT_OVERLAP = 0.8        # overlap share that makes two workouts "the same"


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------

def parse_times(series: pd.Series):
    """Parse Apple timestamps ('2026-01-05 07:30:00 -0800').

    Returns (local, utc): `local` is the wall-clock time with the offset
    stripped (right for day bucketing, bedtimes and time-of-day), `utc` is the
    same instant in UTC (right for durations and overlap, and the only way to
    get a daylight-saving night right). A timestamp with no offset is treated
    as UTC, i.e. local == utc.
    """
    s = series.astype(str)
    local = pd.to_datetime(s.str.slice(0, 19), format="%Y-%m-%d %H:%M:%S",
                           errors="coerce")
    off = s.str.extract(r"([+-])(\d{2})(\d{2})\s*$")
    sign = off[0].map({"+": 1, "-": -1})
    minutes = pd.to_numeric(off[1]) * 60 + pd.to_numeric(off[2])
    delta = pd.to_timedelta((sign * minutes).fillna(0), unit="m")
    return local, local - delta


# ---------------------------------------------------------------------------
# Quality report helpers
# ---------------------------------------------------------------------------

def new_report() -> dict:
    return {"records": {}, "metrics": {}, "workouts": {}, "daily": {},
            "sleep": {}, "warnings": []}


def warn(report: dict, text: str):
    if text not in report["warnings"]:
        report["warnings"].append(text)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

def _convert(metric: str, values: pd.Series, units: pd.Series):
    """Convert one metric's values to its canonical unit.

    Returns (values, n_converted, unknown) where `unknown` maps a unit we do
    not recognise to its record count (those values are left as exported).
    """
    out = values.astype(float).copy()
    converted, unknown = 0, {}
    table = LINEAR.get(metric)
    for unit, idx in units.groupby(units).groups.items():
        if metric in PERCENT_METRICS:
            # Apple writes these as fractions (0.97) labelled "%". That is a
            # format quirk shared by every export, not a unit mismatch, so it
            # is rescaled quietly and not counted as a conversion.
            fraction = out.loc[idx] <= 1.0
            out.loc[idx] = out.loc[idx].where(~fraction, out.loc[idx] * 100.0)
        elif metric in TEMPERATURE_METRICS:
            fn = TEMPERATURE.get(unit)
            if fn is None:
                unknown[unit] = len(idx)
            elif unit != "degC":
                out.loc[idx] = fn(out.loc[idx])
                converted += len(idx)
        elif table is not None:
            factor = table.get(unit)
            if factor is None:
                unknown[unit] = len(idx)
            elif factor != 1.0:
                out.loc[idx] = out.loc[idx] * factor
                converted += len(idx)
    return out, converted, unknown


def clean_records(records: pd.DataFrame, report: dict, ranges: dict = None):
    """Clean the de-identified records table. Returns the cleaned frame."""
    ranges = {**RECORD_RANGES, **(ranges or {})}
    rep = report["records"]
    rep["read"] = int(len(records))

    # 1) exact duplicates (same sample exported twice)
    # num_value is part of the key: quantity rows keep their number there, not in `value`
    key = [c for c in ("type", "start_utc", "end_utc", "num_value", "value", "unit", "source")
           if c in records.columns]
    if "start_utc" not in key:                       # callers that skipped time parsing
        key = [c for c in ("type", "startDate", "endDate", "value", "unit", "source")
               if c in records.columns]
    before = len(records)
    records = records.drop_duplicates(subset=key).copy()      # our own copy: edited below
    rep["exact_duplicates_removed"] = int(before - len(records))

    qmask = records["type"].isin(QUANTITY_TYPES)
    q = records[qmask]
    if q.empty:
        rep.update(non_numeric_removed=0, implausible_removed=0,
                   unit_conversions=0)
        return records

    metric = q["type"].astype(str).map(QUANTITY_TYPES)
    new_vals = q["num_value"].copy()
    drop = pd.Series(False, index=q.index)
    total_conv = total_bad = total_nonnum = 0

    for m in sorted(metric.unique()):
        sel = metric == m
        v = q.loc[sel, "num_value"]
        u = q.loc[sel, "unit"].astype(str)
        info = {"records": int(sel.sum()),
                "units_seen": {k or "(none)": int(n)
                               for k, n in u.value_counts().items()},
                "converted": 0, "implausible_removed": 0,
                "non_numeric_removed": int(v.isna().sum())}
        nonnum = v.isna()
        conv_v, n_conv, unknown = _convert(m, v, u)
        new_vals.loc[conv_v.index] = conv_v
        info["converted"] = n_conv
        lo, hi = ranges[m]
        bad = (~nonnum) & ((conv_v < lo) | (conv_v > hi))
        info["implausible_removed"] = int(bad.sum())
        drop.loc[conv_v.index] = nonnum | bad
        total_conv += n_conv
        total_bad += int(bad.sum())
        total_nonnum += int(nonnum.sum())
        if n_conv:
            seen = ", ".join(f"{k} ({n})" for k, n in info["units_seen"].items()
                             if k not in ("(none)",))
            warn(report, f"{m}: converted {n_conv:,} records to the standard unit "
                         f"(units seen: {seen}).")
        for unit, n in unknown.items():
            warn(report, f"{m}: {n:,} records use the unrecognised unit "
                         f"'{unit or '(none)'}' and were left as exported.")
        if info["implausible_removed"]:
            warn(report, f"{m}: removed {info['implausible_removed']:,} implausible "
                         f"values outside {lo:g}–{hi:g}.")
        report["metrics"][m] = info

    # `records` is already our own (de-duplicated) copy, so edit it in place
    # rather than duplicating a multi-million-row table again.
    records.loc[new_vals.index, "num_value"] = new_vals
    out = records.drop(index=drop[drop].index)
    rep["non_numeric_removed"] = total_nonnum
    rep["implausible_removed"] = total_bad
    rep["unit_conversions"] = total_conv
    return out


# ---------------------------------------------------------------------------
# Workouts
# ---------------------------------------------------------------------------

_DUR = {"min": 1.0, "s": 1 / 60.0, "sec": 1 / 60.0, "hr": 60.0, "h": 60.0}
_DIST = LINEAR["distance_km"]
_KCAL = LINEAR["active_energy"]


def _to_unit(values: pd.Series, units: pd.Series, table: dict, default: float = 1.0):
    """Multiply by a per-row factor chosen from `table`; blank/unknown -> default.
    Returns (converted values, number actually converted, number unrecognised)."""
    factor = units.map(table)
    unknown = int(factor.isna().sum() - ((units == "") & values.isna()).sum())
    factor = factor.fillna(default)
    converted = int(((factor != 1.0) & values.notna()).sum())
    return values * factor, converted, max(unknown, 0)


def clean_workouts(workouts: pd.DataFrame, report: dict):
    """Convert units, drop impossible workouts and merge duplicates."""
    rep = report["workouts"]
    rep["read"] = int(len(workouts))
    if workouts.empty:
        return workouts
    w = workouts.copy()
    unit = lambda col: (w[col].fillna("") if col in w else pd.Series("", index=w.index))

    w["duration_min"], c1, u1 = _to_unit(
        pd.to_numeric(w["duration"], errors="coerce"), unit("durationUnit"), _DUR)
    w["distance"], c2, u2 = _to_unit(
        pd.to_numeric(w.get("totalDistance"), errors="coerce"),
        unit("totalDistanceUnit"), _DIST)
    w["energy"], c3, u3 = _to_unit(
        pd.to_numeric(w.get("totalEnergyBurned"), errors="coerce"),
        unit("totalEnergyBurnedUnit"), _KCAL)
    rep["unit_conversions"] = c1 + c2 + c3
    if c1 + c2 + c3:
        warn(report, f"workouts: converted {c1 + c2 + c3:,} duration/distance/energy "
                     "values to minutes, km and kcal.")
    if u1 + u2 + u3:
        warn(report, f"workouts: {u1 + u2 + u3:,} values had an unrecognised unit "
                     "and were left as exported.")

    # implausible values: bad energy/distance become 'unknown', bad duration drops the row
    bad_e = w["energy"] > WORKOUT_MAX_KCAL
    bad_d = w["distance"] > WORKOUT_MAX_KM
    w.loc[bad_e, "energy"] = np.nan
    w.loc[bad_d, "distance"] = np.nan
    rep["implausible_values_blanked"] = int(bad_e.sum() + bad_d.sum())
    bad_dur = ~(w["duration_min"] > 0) | (w["duration_min"] > WORKOUT_MAX_MIN)
    rep["invalid_duration_removed"] = int(bad_dur.sum())
    w = w[~bad_dur]

    w, merged = _merge_duplicate_workouts(w)
    rep["duplicates_merged"] = merged
    if merged:
        warn(report, f"workouts: merged {merged:,} duplicate workouts logged by more "
                     "than one app or device.")
    rep["kept"] = int(len(w))
    return w


def _completeness(row) -> int:
    return int(pd.notna(row["energy"])) + int(pd.notna(row["distance"]))


def _merge_duplicate_workouts(w: pd.DataFrame):
    """Drop workouts of the same type that overlap by >= WORKOUT_OVERLAP of the
    shorter one (Watch + a third-party app logging one session). The more
    complete record (energy/distance present, then longer) is kept."""
    if w.empty or "start_utc" not in w.columns:
        return w, 0
    w = w.sort_values("start_utc")
    keep, merged = [], 0
    recent = {}                                  # activity -> indices into `keep`
    for pos, row in enumerate(w.itertuples(index=True)):
        act = row.workoutActivityType
        s = row.start_utc
        e = row.end_utc if pd.notna(row.end_utc) else s + pd.Timedelta(minutes=row.duration_min)
        dup_of = None
        for k in recent.get(act, [])[-6:]:
            ks, ke = keep[k][1], keep[k][2]
            overlap = (min(e, ke) - max(s, ks)).total_seconds()
            shorter = min((e - s).total_seconds(), (ke - ks).total_seconds())
            if shorter > 0 and overlap / shorter >= WORKOUT_OVERLAP:
                dup_of = k
                break
        if dup_of is None:
            keep.append([row.Index, s, e, _completeness(w.loc[row.Index]),
                         row.duration_min])
            recent.setdefault(act, []).append(len(keep) - 1)
        else:
            merged += 1
            cur = keep[dup_of]
            cand = (_completeness(w.loc[row.Index]), row.duration_min)
            if cand > (cur[3], cur[4]):
                keep[dup_of] = [row.Index, s, e, cand[0], cand[1]]
    return w.loc[[k[0] for k in keep]], merged


# ---------------------------------------------------------------------------
# Daily totals
# ---------------------------------------------------------------------------

def clean_daily(daily: pd.DataFrame, first_day, last_day, report: dict):
    """Blank accumulated totals that are not real days. Returns the new frame.

    * first/last calendar day of the export: partial by construction
    * days beyond a physically possible total
    * 'no-wear' days: a tiny fraction of the person's median day, i.e. the
      device was not carried, not a genuine zero-activity day
    """
    rep = report["daily"]
    rep.update(edge_days_excluded=[], no_wear_days_excluded={},
               implausible_days_blanked={})
    if daily.empty:
        return daily
    d = daily.copy()
    sums = [c for c in SUM_METRICS if c in d.columns]

    for day in {pd.Timestamp(first_day).normalize(), pd.Timestamp(last_day).normalize()}:
        if day in d.index:
            d.loc[day, sums] = np.nan
            rep["edge_days_excluded"].append(str(day.date()))
    rep["edge_days_excluded"].sort()

    for c in sums:
        cap = DAILY_RANGES[c]
        bad = d[c] > cap
        if bad.any():
            rep["implausible_days_blanked"][c] = int(bad.sum())
            warn(report, f"{c}: {int(bad.sum())} day(s) above {cap:,} were treated as "
                         "errors and excluded.")
            d.loc[bad, c] = np.nan
    for c in NO_WEAR_METRICS:
        if c not in d.columns or d[c].notna().sum() < 14:
            continue
        floor = max(1.0, NO_WEAR_FRACTION * float(d[c].median()))
        low = d[c] < floor
        if low.any():
            rep["no_wear_days_excluded"][c] = int(low.sum())
            d.loc[low, c] = np.nan
    if rep["no_wear_days_excluded"]:
        n = max(rep["no_wear_days_excluded"].values())
        warn(report, f"{n} day(s) with almost no recorded movement look like the "
                     "device was not worn and were excluded rather than counted as "
                     "zero-activity days.")
    return d


def coverage(daily: pd.DataFrame, report: dict):
    """Per-metric data coverage over the analysed span."""
    if daily.empty:
        return
    span = max(1, (daily.index.max() - daily.index.min()).days + 1)
    for c in daily.columns:
        if c in ("cycle_day", "phase"):
            continue
        s = daily[c].dropna()
        if s.empty:
            continue
        info = report["metrics"].setdefault(c, {})
        info.update(days_with_data=int(len(s)),
                    coverage_pct=round(100.0 * len(s) / span, 1),
                    first=str(s.index.min().date()), last=str(s.index.max().date()))
