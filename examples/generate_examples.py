#!/usr/bin/env python3
"""
Generate two realistic example Apple Health exports for testing the skill:

    examples/male/export.xml     "Jörg"  — 6 months, activity/heart/sleep/workouts
    examples/female/export.xml   "María" — 8 months, everything + cycle tracking

The files mimic a real Health-app export (same element/attribute structure,
'<Me>' element, local timestamps with UTC offsets, multiple overlapping
sources) and deliberately bake in edge cases the pipeline must survive:

  * PII everywhere it appears in real exports: owner names in sourceName
    (with unicode: 'Jörg', 'María'), device strings, an email + phone in
    metadata, a ClinicalRecord, GPS WorkoutRoute elements
  * duplicate/overlapping data from iPhone + Watch (step double counting,
    overlapping sleep intervals)
  * data gaps (vacation weeks), sparse metrics (weight only ~weekly)
  * a DST transition (UTC offset changes mid-dataset)
  * outlier days (a 45k-step hiking day), an empty value="" record,
    a zero-duration workout, workouts using WorkoutStatistics children
    instead of attributes (newer export format)
  * naps in addition to night sleep; phone-only 'InBed' nights without stages
  * female: irregular cycle (one 40-day cycle), biphasic basal temperature,
    SpO2 stored as fractions (0.97), mindfulness sessions

Usage:  python examples/generate_examples.py
"""

import os
import random
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# XML helpers
# ---------------------------------------------------------------------------

def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def ts(dt: datetime) -> str:
    """Apple Health timestamp with a fake DST-aware offset (edge case)."""
    offset = "-0700" if 3 < dt.month < 11 else "-0800"  # US Pacific-ish DST
    return dt.strftime("%Y-%m-%d %H:%M:%S ") + offset


def record(rtype, unit, value, start, end=None, source="", device="", meta=None):
    end = end or start
    m = "".join(f'<MetadataEntry key="{esc(k)}" value="{esc(v)}"/>'
                for k, v in (meta or {}).items())
    body = f">{m}</Record>" if m else "/>"
    return (f'<Record type="{rtype}" sourceName="{esc(source)}" sourceVersion="10.0" '
            f'device="{esc(device)}" unit="{unit}" creationDate="{ts(end)}" '
            f'startDate="{ts(start)}" endDate="{ts(end)}" value="{value}"{body}')


def workout(activity, dur_min, start, source, dist_km=None, kcal=None,
            use_stats_children=False, with_route=False):
    end = start + timedelta(minutes=dur_min or 0)
    attrs = (f'workoutActivityType="HKWorkoutActivityType{activity}" '
             f'duration="{dur_min}" durationUnit="min" '
             f'sourceName="{esc(source)}" startDate="{ts(start)}" endDate="{ts(end)}"')
    children = []
    if use_stats_children:  # newer exports put totals in WorkoutStatistics
        if dist_km is not None:
            children.append(
                f'<WorkoutStatistics type="HKQuantityTypeIdentifierDistanceWalkingRunning" '
                f'startDate="{ts(start)}" endDate="{ts(end)}" sum="{dist_km}" unit="km"/>')
        if kcal is not None:
            children.append(
                f'<WorkoutStatistics type="HKQuantityTypeIdentifierActiveEnergyBurned" '
                f'startDate="{ts(start)}" endDate="{ts(end)}" sum="{kcal}" unit="kcal"/>')
    else:
        if dist_km is not None:
            attrs += f' totalDistance="{dist_km}" totalDistanceUnit="km"'
        if kcal is not None:
            attrs += f' totalEnergyBurned="{kcal}" totalEnergyBurnedUnit="kcal"'
    if with_route:  # GPS route — must be stripped by step 1
        children.append('<WorkoutRoute sourceName="Watch">'
                        '<FileReference path="/workout-routes/route_2026.gpx"/>'
                        '</WorkoutRoute>')
    if children:
        return f'<Workout {attrs}>{"".join(children)}</Workout>'
    return f'<Workout {attrs}/>'


# ---------------------------------------------------------------------------
# Person simulation
# ---------------------------------------------------------------------------

def simulate(sex, name, dob, start_date, months, seed):
    """Return list of XML fragments simulating `months` of realistic data."""
    rng = random.Random(seed)
    phone = f"{name}’s iPhone"
    watch = f"{name}’s Apple Watch"
    phone_dev = f"<<HKDevice>, name:{name}'s iPhone, manufacturer:Apple, model:iPhone, hardware:iPhone15,2, software:19.5>"
    watch_dev = f"<<HKDevice>, name:{name}'s Apple Watch, manufacturer:Apple, model:Watch, hardware:Watch7,1, software:12.5>"
    STEPS = "HKQuantityTypeIdentifierStepCount"
    days = months * 30
    out = []
    # vacation gap: two weeks with phone-only sparse data (watch left home)
    vac_start = 60
    vacation = set(range(vac_start, vac_start + 14))
    # female cycle state
    cycle_starts, cycle_day, cycle_len = [], 0, 28
    if sex == "female":
        cycle_day = rng.randint(1, 20)

    fitness = 0.0  # slowly improves over the period -> visible trends
    for d in range(days):
        date = start_date + timedelta(days=d)
        fitness = min(1.0, d / days * 1.2)
        on_vacation = d in vacation
        weekend = date.weekday() >= 5

        # ---- workouts (drives steps/energy; type & time vary) -------------
        wo_today = None
        if not on_vacation and rng.random() < (0.45 + 0.15 * fitness):
            if sex == "male":
                wo_today = rng.choices(
                    [("Running", 7, 35, True), ("TraditionalStrengthTraining", 18, 50, False),
                     ("Cycling", 15, 60, True)], weights=[5, 4, 2])[0]
            else:
                wo_today = rng.choices(
                    [("Running", 18, 32, True), ("Yoga", 7, 45, False),
                     ("Pilates", 12, 40, False), ("HighIntensityIntervalTraining", 18, 25, False)],
                    weights=[4, 4, 2, 2])[0]
            act, hour, dur, has_dist = wo_today
            hour += rng.randint(-1, 1)
            dur = max(15, int(dur + rng.gauss(0, 8) + fitness * 10))
            st = date.replace(hour=hour, minute=rng.randint(0, 45))
            dist = round(dur / 60 * rng.uniform(8, 11), 2) if has_dist else None
            kcal = int(dur * rng.uniform(6, 9))
            out.append(workout(act, dur, st, watch, dist, kcal,
                               use_stats_children=(d % 3 == 0),
                               with_route=(act in ("Running", "Cycling") and d % 7 == 0)))
            wo_today = (act, hour, dur)

        # ---- steps: watch (full) + phone (~60%, overlapping => dup test) --
        base = 4500 + 4500 * fitness + (2500 if weekend else 0) + rng.gauss(0, 1500)
        if wo_today and wo_today[0] == "Running":
            base += 6000
        if on_vacation:
            base *= 0.5
        if d == 100:
            base = 45000  # hiking-day outlier
        base = max(300, base)
        for h in (8, 10, 12, 14, 16, 18, 20):
            chunk = int(base / 7 * rng.uniform(0.5, 1.5))
            st = date.replace(hour=h, minute=0)
            if not on_vacation:
                out.append(record(STEPS, "count", chunk, st,
                                  st + timedelta(minutes=50), watch, watch_dev))
            if rng.random() < 0.6:  # phone saw ~60% of the same movement
                out.append(record(STEPS, "count", int(chunk * 0.8), st,
                                  st + timedelta(minutes=50), phone, phone_dev))

        if not on_vacation:
            # ---- energy / exercise minutes / flights -----------------------
            out.append(record("HKQuantityTypeIdentifierActiveEnergyBurned", "kcal",
                              int(base * 0.045 + rng.gauss(0, 30)),
                              date.replace(hour=21), source=watch, device=watch_dev))
            ex_min = (wo_today[2] if wo_today else 0) + int(base / 900)
            out.append(record("HKQuantityTypeIdentifierAppleExerciseTime", "min",
                              ex_min, date.replace(hour=21), source=watch, device=watch_dev))
            out.append(record("HKQuantityTypeIdentifierFlightsClimbed", "count",
                              rng.randint(0, 15), date.replace(hour=19), source=watch))

            # ---- heart ------------------------------------------------------
            rhr = 62 - 6 * fitness + rng.gauss(0, 2) + (1.5 if sex == "female" else 0)
            hrv = 38 + 14 * fitness + rng.gauss(0, 6)
            if sex == "female" and cycle_day > cycle_len - 14:
                rhr += 2.0   # luteal phase: higher RHR, lower HRV (realistic)
                hrv -= 4.0
            out.append(record("HKQuantityTypeIdentifierRestingHeartRate", "count/min",
                              round(rhr, 1), date.replace(hour=9), source=watch))
            out.append(record("HKQuantityTypeIdentifierHeartRateVariabilitySDNN", "ms",
                              round(max(12, hrv), 1), date.replace(hour=7), source=watch))
            for h in (6, 12, 18, 22):
                out.append(record("HKQuantityTypeIdentifierHeartRate", "count/min",
                                  int(70 + rng.gauss(0, 12)), date.replace(hour=h),
                                  source=watch, device=watch_dev))

        # ---- sleep (night of `date`) ---------------------------------------
        bed_h = 22 + rng.uniform(0.3, 2.3) - 0.4 * fitness  # earlier when fitter
        if wo_today and wo_today[1] >= 17:
            bed_h += 0.6  # evening workouts push bedtime later (interaction!)
        sleep_len = 7.1 + 0.5 * fitness + rng.gauss(0, 0.7)
        if wo_today:
            sleep_len += 0.35  # workout days sleep a bit longer (interaction!)
        if sex == "female" and cycle_day <= 4:
            sleep_len -= 0.3
        sleep_len = max(3.5, min(sleep_len, 10.5))
        bed = date.replace(hour=int(bed_h) % 24, minute=int(bed_h % 1 * 60))
        if bed_h >= 24:
            bed += timedelta(days=1)
        if rng.random() < 0.93:  # a few nights untracked (edge case)
            if on_vacation or rng.random() < 0.12:
                # phone-only night: single InBed block, no stages
                out.append(record("HKCategoryTypeIdentifierSleepAnalysis", "",
                                  "HKCategoryValueSleepAnalysisInBed", bed,
                                  bed + timedelta(hours=sleep_len + 0.5), phone, phone_dev))
            else:
                # watch night with stages + overlapping phone InBed record
                out.append(record("HKCategoryTypeIdentifierSleepAnalysis", "",
                                  "HKCategoryValueSleepAnalysisInBed", bed,
                                  bed + timedelta(hours=sleep_len + 0.4), phone, phone_dev))
                cur = bed + timedelta(minutes=rng.randint(5, 25))
                remaining = sleep_len
                stages = [("AsleepDeep", 0.18), ("AsleepREM", 0.22), ("AsleepCore", 0.60)]
                for stage, frac in stages:
                    length = sleep_len * frac * rng.uniform(0.8, 1.1)
                    out.append(record("HKCategoryTypeIdentifierSleepAnalysis", "",
                                      f"HKCategoryValueSleepAnalysis{stage}", cur,
                                      cur + timedelta(hours=length), watch, watch_dev))
                    cur += timedelta(hours=length)
                    remaining -= length
                    if rng.random() < 0.5:  # brief awakening
                        out.append(record("HKCategoryTypeIdentifierSleepAnalysis", "",
                                          "HKCategoryValueSleepAnalysisAwake", cur,
                                          cur + timedelta(minutes=4), watch))
                        cur += timedelta(minutes=4)
        if weekend and rng.random() < 0.2:  # afternoon nap edge case
            nap = date.replace(hour=14, minute=30)
            out.append(record("HKCategoryTypeIdentifierSleepAnalysis", "",
                              "HKCategoryValueSleepAnalysisAsleepUnspecified",
                              nap, nap + timedelta(minutes=40), watch))

        # ---- body (sparse) ---------------------------------------------------
        if d % 7 == 2:
            w0 = 82 if sex == "male" else 61
            wkg = w0 - 3.5 * fitness + rng.gauss(0, 0.4)
            if d == 156:
                wkg += 9  # scale glitch outlier
            out.append(record("HKQuantityTypeIdentifierBodyMass", "kg", round(wkg, 1),
                              date.replace(hour=7), source=phone, device=phone_dev))
            out.append(record("HKQuantityTypeIdentifierBodyMassIndex", "count",
                              round(wkg / (1.78 if sex == "male" else 1.65) ** 2, 1),
                              date.replace(hour=7), source=phone))

        # ---- female-specific --------------------------------------------------
        if sex == "female":
            cycle_day += 1
            if cycle_day > cycle_len:
                cycle_day = 1
                cycle_len = 40 if len(cycle_starts) == 3 else rng.randint(26, 31)
            if cycle_day == 1:
                cycle_starts.append(date)
            period_len = 5
            if cycle_day <= period_len:
                flow = ["Heavy", "Medium", "Medium", "Light", "Light"][cycle_day - 1]
                meta = {"HKMenstrualCycleStart": 1 if cycle_day == 1 else 0}
                out.append(record("HKCategoryTypeIdentifierMenstrualFlow", "",
                                  f"HKCategoryValueMenstrualFlow{flow}",
                                  date.replace(hour=8), source=phone, meta=meta))
            # biphasic basal body temperature (rises ~0.35°C in luteal phase)
            luteal = cycle_day > cycle_len - 14
            bbt = 36.35 + (0.35 if luteal else 0) + rng.gauss(0, 0.07)
            out.append(record("HKQuantityTypeIdentifierBasalBodyTemperature", "degC",
                              round(bbt, 2), date.replace(hour=6, minute=30), source=phone))
            if not on_vacation:
                out.append(record("HKQuantityTypeIdentifierAppleSleepingWristTemperature",
                                  "degC", round(bbt + rng.gauss(-0.1, 0.1), 2),
                                  date.replace(hour=6), source=watch, device=watch_dev))
                out.append(record("HKQuantityTypeIdentifierOxygenSaturation", "%",
                                  round(rng.uniform(0.95, 0.99), 3),  # FRACTION edge case
                                  date.replace(hour=6), source=watch))
                out.append(record("HKQuantityTypeIdentifierRespiratoryRate", "count/min",
                                  round(rng.uniform(13, 17), 1),
                                  date.replace(hour=5), source=watch))
            if rng.random() < 0.25:
                m0 = date.replace(hour=19, minute=0)
                out.append(record("HKCategoryTypeIdentifierMindfulSession", "",
                                  "HKCategoryValueNotApplicable", m0,
                                  m0 + timedelta(minutes=10), phone))

    # ---- deliberate PII / malformed edge cases -------------------------------
    mid = start_date + timedelta(days=days // 2)
    out.append(record(STEPS, "count", 500, mid.replace(hour=9), source=phone,
                      device=phone_dev,
                      meta={"HKMetadataKeySyncIdentifier": "A1B2-C3D4-UNIQUE-DEVICE-ID",
                            "HKTimeZone": "America/Los_Angeles",
                            "UserNote": f"shared by {name.lower()}@example.com, "
                                        "call 415-555-0142 if questions"}))
    out.append(record(STEPS, "count", "", mid.replace(hour=10), source=phone))  # empty value
    out.append(workout("Walking", 0, mid.replace(hour=11), phone))  # zero-duration workout
    out.append(  # clinical record: must be stripped entirely by step 1
        f'<ClinicalRecord type="ConditionRecord" identifier="MRN-8675309" '
        f'sourceName="General Hospital" fhirVersion="4.0.1" '
        f'receivedDate="{ts(mid)}" resourceFilePath="/clinical-records/Condition-1.json"/>')
    # daily activity summaries
    for d in range(0, days, 1):
        date = start_date + timedelta(days=d)
        if d in vacation:
            continue
        out.append(f'<ActivitySummary dateComponents="{date:%Y-%m-%d}" '
                   f'activeEnergyBurned="{400 + d}" activeEnergyBurnedGoal="500" '
                   f'appleExerciseTime="{20 + d % 40}" appleExerciseTimeGoal="30" '
                   f'appleStandHours="{rng.randint(6, 14)}" appleStandHoursGoal="12"/>')
    return out, dob


def write_export(folder, sex, name, dob, start, months, seed):
    frags, dob = simulate(sex, name, dob, start, months, seed)
    hk_sex = "HKBiologicalSexMale" if sex == "male" else "HKBiologicalSexFemale"
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "export.xml")
    export_date = start + timedelta(days=months * 30 + 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n'
                '<!DOCTYPE HealthData [\n<!-- simplified example DTD -->\n]>\n'
                '<HealthData locale="en_US">\n')
        f.write(f' <ExportDate value="{ts(export_date)}"/>\n')
        f.write(f' <Me HKCharacteristicTypeIdentifierDateOfBirth="{dob}" '
                f'HKCharacteristicTypeIdentifierBiologicalSex="{hk_sex}" '
                f'HKCharacteristicTypeIdentifierBloodType="HKBloodTypeOPositive" '
                f'HKCharacteristicTypeIdentifierFitzpatrickSkinType="HKFitzpatrickSkinTypeIII"/>\n')
        for fr in frags:
            f.write(" " + fr + "\n")
        f.write("</HealthData>\n")
    size_mb = os.path.getsize(path) / 1e6
    print(f"  {path}  ({size_mb:.1f} MB, {len(frags):,} elements)")


def main():
    print("Generating example exports:")
    write_export(os.path.join(HERE, "male"), "male", "Jörg",
                 "1988-03-14", datetime(2025, 11, 1), months=6, seed=42)
    write_export(os.path.join(HERE, "female"), "female", "María",
                 "1993-07-22", datetime(2025, 9, 1), months=8, seed=7)
    print("Done. Feed these to step1_deidentify.py / run_skill.py.")


if __name__ == "__main__":
    main()
