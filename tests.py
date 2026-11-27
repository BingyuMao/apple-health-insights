#!/usr/bin/env python3
"""
Test suite for apple-health-skill — covers all three steps plus edge cases.

Uses only the standard library test runner (no pytest needed):

    python tests.py -v            # run everything
    python -m unittest tests.TestSleep -v    # run one group

Structure:
    TestDeidentify       step 1: PII removal, input formats, malformed inputs
    TestDailyAggregation step 2: source dedup, unit fixes, bad values
    TestSleep            step 2: interval merging, night bucketing, plausibility
    TestCycles           step 2: cycle detection incl. irregular/absent cycles
    TestAnalyze          step 2: 90-day threshold, dashboards for both sexes
    TestSleepBasis       measured vs guessed nights are never mixed in statistics
    TestCleaning         step 2a: units, outliers, duplicates, DST, naps, partial
                         days, and the data-quality report
    TestPrivacy          what is removed, minimised or shifted, and exactly what
                         step 3 may send
    TestStatistics       significance tests, confidence intervals, false-discovery
                         control, and the interactions they drive
    TestCycleLimits      unlogged cycles, estimated phases
    TestDashboardHtml    one payload per chart, script safety, integrity hash
    TestWeeklyGuideline  precomputed 150-min / strength-day figures
    TestLoaderMemory     chunked loading, category columns, streaming zip input
    TestReviewFixes      regressions found by an independent review
    TestSuggestReliability  cut-off/empty answers, retries, partial saves, provider
                         parameters, citation checks
    TestSuggest          step 3: config validation, cost estimate, markdown,
                         full round-trip against a local mock LLM server
    TestExamples         example generator sanity (PII present in, absent out)
"""

import json
import os
import sys
import tempfile
import threading
import unittest
import zipfile
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step1_deidentify as s1  # noqa: E402
import step2_analyze as s2     # noqa: E402
import stats_helpers as sh     # noqa: E402
import numpy as np             # noqa: E402
from unittest import mock      # noqa: E402
import clean_data as cd        # noqa: E402
import step3_suggest as s3     # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: build tiny synthetic exports quickly
# ---------------------------------------------------------------------------

def rec(rtype, value, start, end=None, unit="count",
        source="Test Person’s Watch", meta=""):
    end = end or start
    return (f'<Record type="{rtype}" sourceName="{source}" unit="{unit}" '
            f'device="&lt;&lt;HKDevice&gt;, name:Test Person, model:Watch, '
            f'hardware:Watch7,1&gt;" '
            f'startDate="{start} -0800" endDate="{end} -0800" '
            f'value="{value}">{meta}</Record>')


def export_xml(fragments, sex="HKBiologicalSexMale", dob="1990-05-05"):
    return ('<?xml version="1.0" encoding="UTF-8"?><HealthData locale="en_US">'
            '<ExportDate value="2026-06-01 10:00:00 -0800"/>'
            f'<Me HKCharacteristicTypeIdentifierDateOfBirth="{dob}" '
            f'HKCharacteristicTypeIdentifierBiologicalSex="{sex}" '
            'HKCharacteristicTypeIdentifierBloodType="HKBloodTypeAPositive" '
            'HKCharacteristicTypeIdentifierFitzpatrickSkinType="HKFitzpatrickSkinTypeII"/>'
            + "".join(fragments) + "</HealthData>")


def days_of_data(n_days, start="2026-01-01", female=False, with_sleep=True,
                 with_workouts=True):
    """Generate n_days of minimal-but-complete synthetic fragments."""
    frags = []
    d0 = datetime.fromisoformat(start)
    for i in range(n_days):
        d = d0 + timedelta(days=i)
        day = d.strftime("%Y-%m-%d")
        frags.append(rec("HKQuantityTypeIdentifierStepCount", 5000 + i * 10,
                         f"{day} 09:00:00", f"{day} 20:00:00"))
        frags.append(rec("HKQuantityTypeIdentifierRestingHeartRate", 60 - i % 5,
                         f"{day} 08:00:00", unit="count/min"))
        frags.append(rec("HKQuantityTypeIdentifierHeartRateVariabilitySDNN",
                         40 + i % 10, f"{day} 07:00:00", unit="ms"))
        frags.append(rec("HKQuantityTypeIdentifierAppleExerciseTime", 20 + i % 30,
                         f"{day} 21:00:00", unit="min"))
        if with_sleep:
            nxt = (d + timedelta(days=1)).strftime("%Y-%m-%d")
            frags.append(rec("HKCategoryTypeIdentifierSleepAnalysis",
                             "HKCategoryValueSleepAnalysisAsleepCore",
                             f"{day} 23:00:00", f"{nxt} 06:30:00", unit=""))
        if with_workouts and i % 2 == 0:
            hour = 7 if i % 4 == 0 else 18  # mix morning/evening workouts
            frags.append(
                f'<Workout workoutActivityType="HKWorkoutActivityTypeRunning" '
                f'duration="35" durationUnit="min" sourceName="W" '
                f'startDate="{day} {hour:02d}:00:00 -0800" '
                f'endDate="{day} {hour:02d}:35:00 -0800" '
                f'totalDistance="5.1" totalDistanceUnit="km"/>')
        if female:
            cd = i % 28
            if cd < 5:  # 5 flow days each 28-day cycle
                meta = ('<MetadataEntry key="HKMenstrualCycleStart" '
                        f'value="{1 if cd == 0 else 0}"/>')
                frags.append(rec("HKCategoryTypeIdentifierMenstrualFlow",
                                 "HKCategoryValueMenstrualFlowMedium",
                                 f"{day} 08:00:00", unit="", meta=meta))
            frags.append(rec("HKQuantityTypeIdentifierBasalBodyTemperature",
                             36.4 + (0.35 if cd > 14 else 0),
                             f"{day} 06:00:00", unit="degC"))
    return frags


class TmpCase(unittest.TestCase):
    """Base: gives every test a fresh temp dir at self.tmp (a Path)."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.addCleanup(self._td.cleanup)

    def run_deid(self, xml_text, name="export.xml"):
        src = self.tmp / name
        src.write_text(xml_text, encoding="utf-8")
        out = self.tmp / "deid"
        s1.deidentify(str(src), str(out))
        return out

    def load_records(self, fragments, **xml_kw):
        out = self.run_deid(export_xml(fragments, **xml_kw))
        return s2.load_data(str(out), min_days=0)["records"]


# ---------------------------------------------------------------------------
# Step 1 — de-identification
# ---------------------------------------------------------------------------

PII_XML = export_xml([
    rec("HKQuantityTypeIdentifierStepCount", 100, "2026-01-01 09:00:00",
        source="Jörg Müller’s iPhone",
        meta='<MetadataEntry key="HKMetadataKeySyncIdentifier" value="UNIQUE-123"/>'
             '<MetadataEntry key="HKTimeZone" value="Europe/Berlin"/>'
             '<MetadataEntry key="Note" value="email joerg@example.com '
             'phone 415-555-0142"/>'),
    '<ClinicalRecord type="Condition" identifier="MRN-42" sourceName="Clinic" '
    'resourceFilePath="/clinical-records/c.json"/>',
    '<Workout workoutActivityType="HKWorkoutActivityTypeRunning" duration="30" '
    'durationUnit="min" sourceName="Jörg Müller’s Watch" '
    'startDate="2026-01-01 07:00:00 -0800" endDate="2026-01-01 07:30:00 -0800">'
    '<WorkoutRoute sourceName="W"><FileReference path="/routes/r.gpx"/>'
    '</WorkoutRoute></Workout>',
])


class TestDeidentify(TmpCase):
    def test_pii_removed_and_demographics_kept(self):
        out = self.run_deid(PII_XML)
        blob = ((out / "records.csv").read_text(encoding="utf-8")
                + (out / "workouts.csv").read_text(encoding="utf-8"))
        # names, unique IDs, timezone, email, phone must all be gone
        for pii in ("Jörg", "Müller", "UNIQUE-123", "Europe/Berlin",
                    "joerg@example.com", "415-555-0142", "MRN-42"):
            self.assertNotIn(pii, blob, f"PII leaked: {pii}")
        # demographics kept, DOB reduced to year
        prof = json.loads((out / "profile.json").read_text())
        self.assertEqual(prof["biological_sex"], "Male")
        self.assertEqual(prof["birth_year"], "1990")
        # blood type / skin type are unused, so they are not carried along
        self.assertNotIn("blood_type", prof)
        self.assertNotIn("skin_type", prof)
        self.assertNotIn("APositive", json.dumps(prof))
        self.assertNotIn("1990-05-05", json.dumps(prof))

    def test_clinical_and_routes_dropped(self):
        out = self.run_deid(PII_XML)
        audit = json.loads((out / "deid_audit.json").read_text())
        self.assertEqual(audit["dropped_elements"].get("ClinicalRecord"), 1)
        self.assertEqual(audit["dropped_elements"].get("WorkoutRoute"), 1)
        self.assertEqual(audit["records_written"], 1)
        self.assertEqual(audit["workouts_written"], 1)

    def test_sources_pseudonymized_stably(self):
        xml = export_xml([rec("HKQuantityTypeIdentifierStepCount", i,
                              f"2026-01-0{i} 09:00:00", source="Alice’s iPhone")
                          for i in range(1, 4)])
        out = self.run_deid(xml)
        df = pd.read_csv(out / "records.csv")
        self.assertEqual(set(df["source"]), {"source-01"})  # stable pseudonym

    def test_device_model_kept_name_dropped(self):
        cleaned = s1.clean_device(
            "<<HKDevice>, name:Bob's Watch, manufacturer:Apple, model:Watch, "
            "hardware:Watch7,1, software:12.5>")
        self.assertNotIn("Bob", cleaned)
        self.assertIn("model:Watch", cleaned)
        self.assertIn("hardware:Watch7", cleaned)

    def test_zip_input(self):
        zpath = self.tmp / "export.zip"
        with zipfile.ZipFile(zpath, "w") as z:
            z.writestr("apple_health_export/export.xml", PII_XML)
        out = self.tmp / "deid"
        s1.deidentify(str(zpath), str(out))
        self.assertTrue((out / "records.csv").exists())

    def test_folder_input(self):
        folder = self.tmp / "apple_health_export"
        folder.mkdir()
        (folder / "export.xml").write_text(PII_XML, encoding="utf-8")
        out = self.tmp / "deid"
        s1.deidentify(str(folder), str(out))
        audit = json.loads((out / "deid_audit.json").read_text())
        self.assertEqual(audit["records_written"], 1)

    def test_missing_input_raises(self):
        with self.assertRaises(FileNotFoundError):
            s1.deidentify(str(self.tmp / "nope.xml"), str(self.tmp / "o"))

    def test_malformed_xml_clear_error(self):
        with self.assertRaisesRegex(SystemExit, "could not parse"):
            self.run_deid("<HealthData><Record broken")

    def test_empty_export_produces_empty_csvs(self):
        out = self.run_deid(export_xml([]))
        df = pd.read_csv(out / "records.csv")
        self.assertTrue(df.empty)
        self.assertEqual(list(df.columns)[0], "type")

    def test_missing_me_element(self):
        xml = ('<?xml version="1.0"?><HealthData>'
               + rec("HKQuantityTypeIdentifierStepCount", 1, "2026-01-01 09:00:00")
               + "</HealthData>")
        out = self.run_deid(xml)
        prof = json.loads((out / "profile.json").read_text())
        self.assertNotIn("birth_year", prof)  # no crash, just absent

    def test_scrub_text_fallback_patterns(self):
        cleaned = s1.scrub_text("mail a@b.com call +1 415 555 0142 ssn 123-45-6789")
        for pii in ("a@b.com", "415 555 0142", "123-45-6789"):
            self.assertNotIn(pii, cleaned)


# ---------------------------------------------------------------------------
# Step 2 — daily aggregation
# ---------------------------------------------------------------------------

class TestDailyAggregation(TmpCase):
    def test_multi_source_steps_not_double_counted(self):
        frags = [rec("HKQuantityTypeIdentifierStepCount", 1000,
                     "2026-01-01 09:00:00", source="Watch"),
                 rec("HKQuantityTypeIdentifierStepCount", 800,
                     "2026-01-01 09:00:00", source="iPhone")]
        daily = s2.build_daily(self.load_records(frags))
        self.assertEqual(daily["steps"].iloc[0], 1000)  # max source, not 1800

    def test_mean_metrics_averaged(self):
        frags = [rec("HKQuantityTypeIdentifierRestingHeartRate", v,
                     f"2026-01-01 {h}:00:00", unit="count/min")
                 for v, h in ((60, "08"), (70, "20"))]
        daily = s2.build_daily(self.load_records(frags))
        self.assertEqual(daily["resting_hr"].iloc[0], 65)

    def test_spo2_fraction_converted_to_percent(self):
        frags = [rec("HKQuantityTypeIdentifierOxygenSaturation", 0.97,
                     "2026-01-01 06:00:00", unit="%")]
        daily = s2.build_daily(self.load_records(frags))
        self.assertAlmostEqual(daily["spo2"].iloc[0], 97)

    def test_empty_and_non_numeric_values_skipped(self):
        frags = [rec("HKQuantityTypeIdentifierStepCount", "", "2026-01-01 09:00:00"),
                 rec("HKQuantityTypeIdentifierStepCount", "abc", "2026-01-01 10:00:00"),
                 rec("HKQuantityTypeIdentifierStepCount", 500, "2026-01-01 11:00:00")]
        daily = s2.build_daily(self.load_records(frags))
        self.assertEqual(daily["steps"].iloc[0], 500)


class TestSleep(TmpCase):
    def test_overlapping_intervals_merged(self):
        t0 = pd.Timestamp("2026-01-01 23:00")
        ivs = [(t0, t0 + pd.Timedelta(hours=4)),
               (t0 + pd.Timedelta(hours=2), t0 + pd.Timedelta(hours=6))]
        self.assertEqual(s2.merge_intervals(ivs), 6.0)  # not 4+4=8

    def test_night_bucketing_across_midnight(self):
        # 23:00 Jan1->2:00 Jan2 and 2:30->6:30 Jan2 = ONE night (of Jan 1)
        frags = [rec("HKCategoryTypeIdentifierSleepAnalysis",
                     "HKCategoryValueSleepAnalysisAsleepCore",
                     "2026-01-01 23:00:00", "2026-01-02 02:00:00", unit=""),
                 rec("HKCategoryTypeIdentifierSleepAnalysis",
                     "HKCategoryValueSleepAnalysisAsleepCore",
                     "2026-01-02 02:30:00", "2026-01-02 06:30:00", unit="")]
        sleep = s2.build_sleep(self.load_records(frags))
        self.assertEqual(len(sleep), 1)
        self.assertEqual(sleep.index[0], pd.Timestamp("2026-01-01"))
        self.assertAlmostEqual(sleep["asleep_h"].iloc[0], 7.0, places=2)

    def test_inbed_only_night_estimated(self):
        frags = [rec("HKCategoryTypeIdentifierSleepAnalysis",
                     "HKCategoryValueSleepAnalysisInBed",
                     "2026-01-01 23:00:00", "2026-01-02 07:00:00", unit="")]
        sleep = s2.build_sleep(self.load_records(frags))
        self.assertFalse(sleep["stages_recorded"].iloc[0])
        self.assertTrue(6 < sleep["asleep_h"].iloc[0] <= 8)

    def test_implausible_nights_dropped(self):
        frags = [rec("HKCategoryTypeIdentifierSleepAnalysis",
                     "HKCategoryValueSleepAnalysisAsleepCore",
                     "2026-01-01 23:00:00", "2026-01-03 23:00:00", unit="")]  # 48 h
        sleep = s2.build_sleep(self.load_records(frags))
        self.assertTrue(sleep.empty)

    def test_no_sleep_data(self):
        frags = [rec("HKQuantityTypeIdentifierStepCount", 1, "2026-01-01 09:00:00")]
        self.assertTrue(s2.build_sleep(self.load_records(frags)).empty)


class TestCycles(TmpCase):
    def test_no_flow_data_returns_empty(self):
        frags = [rec("HKQuantityTypeIdentifierStepCount", 1, "2026-01-01 09:00:00")]
        self.assertEqual(s2.build_cycles(self.load_records(frags)), {})

    def test_cycle_detection_with_gap_fallback(self):
        frags = []
        for start in ("2026-01-01", "2026-01-29", "2026-03-10"):  # 28d, 40d apart
            d0 = datetime.fromisoformat(start)
            for i in range(4):
                day = (d0 + timedelta(days=i)).strftime("%Y-%m-%d")
                frags.append(rec("HKCategoryTypeIdentifierMenstrualFlow",
                                 "HKCategoryValueMenstrualFlowMedium",
                                 f"{day} 08:00:00", unit=""))
        info = s2.build_cycles(self.load_records(frags))
        self.assertEqual(len(info["cycles"]), 3)
        self.assertEqual([c["cycle_len"] for c in info["cycles"]], [28, 40, None])
        self.assertEqual(info["cycles"][0]["period_len"], 4)

    def test_flow_none_records_ignored(self):
        frags = [rec("HKCategoryTypeIdentifierMenstrualFlow",
                     "HKCategoryValueMenstrualFlowNone",
                     "2026-01-01 08:00:00", unit="")]
        self.assertEqual(s2.build_cycles(self.load_records(frags)), {})


class TestAnalyze(TmpCase):
    def test_below_threshold_rejected(self):
        out = self.run_deid(export_xml(days_of_data(60)))
        with self.assertRaisesRegex(s2.InsufficientDataError, "90 days"):
            s2.analyze(str(out), str(self.tmp / "a"))

    def test_at_threshold_accepted(self):
        out = self.run_deid(export_xml(days_of_data(91)))
        res = s2.analyze(str(out), str(self.tmp / "a"))
        self.assertTrue(os.path.exists(res["dashboard"]))

    def test_empty_records_rejected(self):
        out = self.run_deid(export_xml([]))
        with self.assertRaises(s2.InsufficientDataError):
            s2.analyze(str(out), str(self.tmp / "a"))

    def test_custom_min_days(self):
        out = self.run_deid(export_xml(days_of_data(40)))
        res = s2.analyze(str(out), str(self.tmp / "a"), min_days=30)
        self.assertTrue(os.path.exists(res["summary"]))

    def test_male_dashboard_no_cycle_section(self):
        out = self.run_deid(export_xml(days_of_data(100)))
        res = s2.analyze(str(out), str(self.tmp / "a"))
        self.assertNotIn("cycle", res["sections"])
        self.assertLessEqual({"overview", "activity", "heart", "sleep",
                              "interactions"}, set(res["sections"]))

    def test_female_dashboard_with_cycle_and_interactions(self):
        out = self.run_deid(export_xml(days_of_data(120, female=True),
                                       sex="HKBiologicalSexFemale"))
        res = s2.analyze(str(out), str(self.tmp / "a"))
        self.assertIn("cycle", res["sections"])
        with open(res["summary"]) as f:
            summary = json.load(f)
        self.assertGreaterEqual(summary["cycle"]["cycles_detected"], 3)
        self.assertTrue(summary["interactions"]["correlations"])

    def test_sparse_data_still_builds(self):
        # steps only, no sleep/workouts — dashboard must still build
        out = self.run_deid(export_xml(
            days_of_data(100, with_sleep=False, with_workouts=False)))
        res = s2.analyze(str(out), str(self.tmp / "a"))
        self.assertNotIn("sleep", res["sections"])
        self.assertTrue(os.path.exists(res["dashboard"]))


# ---------------------------------------------------------------------------
# Step 2a — data cleaning
# ---------------------------------------------------------------------------

def rec_tz(rtype, value, start, end, offset_start, offset_end, unit="", source="Watch"):
    """Like rec(), but with explicit UTC offsets (for daylight-saving cases)."""
    return (f'<Record type="{rtype}" sourceName="{source}" unit="{unit}" device="" '
            f'startDate="{start} {offset_start}" endDate="{end} {offset_end}" '
            f'value="{value}"/>')


SLEEP = "HKCategoryTypeIdentifierSleepAnalysis"
ASLEEP = "HKCategoryValueSleepAnalysisAsleepCore"


class TestWeekendNights(unittest.TestCase):
    def test_weekend_nights_are_the_nights_before_a_day_off(self):
        nights = pd.date_range("2026-01-05", periods=7)          # Mon .. Sun
        flags = dict(zip(nights.day_name(), s2.weekend_nights(nights)))
        self.assertEqual([d for d, f in flags.items() if f], ["Friday", "Saturday"])

    def test_summary_defines_what_weekend_means(self):
        idx = pd.date_range("2026-01-05", periods=70)
        sleep = pd.DataFrame({"asleep_h": 7.0, "in_bed_h": 7.5, "efficiency": 0.9,
                              "continuity": 0.95, "bed_hour": 23.0, "wake_hour": 7.0, "deep_h": 1.0,
                              "rem_h": 1.0, "awake_h": 0.2, "stages_recorded": True,
                              "asleep_estimated": False, "nap_h": 0.0}, index=idx)
        _, summary = s2.sec_sleep(sleep)
        self.assertIn("Friday and Saturday", summary["weekday_vs_weekend"]["definition"])


class TestSleepBasis(TmpCase):
    """Estimated (phone-only) nights must never be mixed with measured ones."""

    @staticmethod
    def frame(measured, estimated):
        n = measured + estimated
        return pd.DataFrame({"asleep_h": 7.0, "asleep_estimated": [False] * measured + [True] * estimated},
                            index=pd.date_range("2026-01-01", periods=n))

    def test_estimates_are_left_out_when_there_are_enough_measured_nights(self):
        report = cd.new_report()
        out, basis = s2.select_sleep_basis(self.frame(40, 20), report)
        self.assertEqual((len(out), basis), (40, "measured"))
        self.assertFalse(out["asleep_estimated"].any())
        self.assertEqual(report["sleep"]["estimated_nights_excluded"], 20)
        self.assertTrue(any("left out of every sleep statistic" in w for w in report["warnings"]))

    def test_people_without_measured_nights_fall_back_to_estimates_and_are_told(self):
        report = cd.new_report()
        out, basis = s2.select_sleep_basis(self.frame(10, 20), report)
        self.assertEqual((len(out), basis), (30, "estimated"))
        self.assertTrue(any("ALL nights are used" in w for w in report["warnings"]))

    def test_no_estimates_means_no_warning(self):
        report = cd.new_report()
        out, basis = s2.select_sleep_basis(self.frame(50, 0), report)
        self.assertEqual((len(out), basis, report["warnings"]), (50, "measured", []))

    def test_a_measurement_change_over_time_cannot_fake_a_workout_effect(self):
        # Days 0-79: phone-only nights (guessed 5.4 h), no workouts.
        # Days 80-139: Watch nights (7 h) with a workout every other day.
        # Workouts have NO true effect on sleep, so the two groups must come out equal.
        frags = []
        d0 = datetime(2026, 1, 1)
        for i in range(140):
            day = (d0 + timedelta(days=i)).strftime("%Y-%m-%d")
            nxt = (d0 + timedelta(days=i + 1)).strftime("%Y-%m-%d")
            if i < 80:
                frags.append(rec(SLEEP, "HKCategoryValueSleepAnalysisInBed", f"{day} 23:00:00",
                                 f"{nxt} 05:00:00", unit="", source="phone"))
            else:
                frags.append(rec(SLEEP, ASLEEP, f"{day} 23:00:00", f"{nxt} 06:00:00",
                                 unit="", source="watch"))
                if i % 2 == 0:
                    frags.append('<Workout workoutActivityType="HKWorkoutActivityTypeRunning" '
                                 'duration="30" durationUnit="min" sourceName="W" '
                                 f'startDate="{day} 07:00:00 -0800" endDate="{day} 07:30:00 -0800"/>')
            frags.append(rec("HKQuantityTypeIdentifierStepCount", 6000 + (i % 7) * 100,
                             f"{day} 12:00:00"))
        out = self.run_deid(export_xml(frags))
        res = s2.analyze(str(out), str(self.tmp / "a"))
        summary = json.loads(Path(res["summary"]).read_text())
        sl = summary["sleep"]
        self.assertEqual(sl["basis"], "measured")
        self.assertEqual(sl["estimated_nights_excluded"], 80)
        self.assertAlmostEqual(sl["avg_sleep_h"], 7.0, places=1)          # not a 5.4/7.0 blend
        cmp_ = summary["interactions"]["correlations"]["sleep_workout_vs_rest_day_h"]
        self.assertAlmostEqual(cmp_["workout_day"], cmp_["rest_day"], delta=0.05)
        self.assertFalse(cmp_["significant"])
        self.assertIn("MEASURED", sl["basis_note"])
        self.assertEqual(summary["data_quality"]["sleep_statistics_basis"], "measured")

    def test_dashboard_says_how_many_phone_only_nights_were_left_out(self):
        frags = []
        d0 = datetime(2026, 1, 1)
        for i in range(120):
            day = (d0 + timedelta(days=i)).strftime("%Y-%m-%d")
            nxt = (d0 + timedelta(days=i + 1)).strftime("%Y-%m-%d")
            frags.append(rec(SLEEP, "HKCategoryValueSleepAnalysisInBed" if i < 40 else ASLEEP,
                             f"{day} 23:00:00", f"{nxt} 06:30:00", unit=""))
            frags.append(rec("HKQuantityTypeIdentifierStepCount", 6000, f"{day} 12:00:00"))
        out = self.run_deid(export_xml(frags))
        res = s2.analyze(str(out), str(self.tmp / "a"))
        page = Path(res["dashboard"]).read_text(encoding="utf-8")
        self.assertIn("phone-only left out", page)
        self.assertIn("left out of every sleep statistic", page)


class TestCleaning(TmpCase):
    def load(self, fragments):
        # An export that holds only workouts has no records to analyse at all
        # (that is rejected up front), so give those fixtures one ordinary record.
        if not any(f.startswith("<Record") for f in fragments):
            fragments = [rec("HKQuantityTypeIdentifierStepCount", 1,
                             "2026-01-01 06:00:00")] + list(fragments)
        out = self.run_deid(export_xml(fragments))
        return s2.load_data(str(out), min_days=0)

    def daily(self, fragments):
        return s2.build_daily(self.load(fragments)["records"])

    # --- units ---------------------------------------------------------
    def test_imperial_units_converted(self):
        q = "HKQuantityTypeIdentifier"
        daily = self.daily([
            rec(q + "BodyMass", 165, "2026-01-01 08:00:00", unit="lb"),
            rec(q + "DistanceWalkingRunning", 3.1, "2026-01-01 08:00:00", unit="mi"),
            rec(q + "BodyTemperature", 98.6, "2026-01-01 08:00:00", unit="degF"),
            rec(q + "ActiveEnergyBurned", 418.4, "2026-01-01 08:00:00", unit="kJ"),
            rec(q + "OxygenSaturation", 0.97, "2026-01-01 08:00:00", unit="%"),
            rec(q + "BodyFatPercentage", 0.22, "2026-01-01 08:00:00", unit="%"),
        ])
        row = daily.iloc[0]
        self.assertAlmostEqual(row["weight_kg"], 74.84, places=1)
        self.assertAlmostEqual(row["distance_km"], 4.99, places=1)
        self.assertAlmostEqual(row["body_temp"], 37.0, places=1)
        self.assertAlmostEqual(row["active_energy"], 100.0, places=1)
        self.assertAlmostEqual(row["spo2"], 97.0, places=1)
        self.assertAlmostEqual(row["body_fat"], 22.0, places=1)

    def test_metric_units_untouched(self):
        daily = self.daily([rec("HKQuantityTypeIdentifierBodyMass", 80, "2026-01-01 08:00:00",
                                unit="kg")])
        self.assertEqual(daily["weight_kg"].iloc[0], 80)

    def test_unknown_unit_kept_and_reported(self):
        data = self.load([rec("HKQuantityTypeIdentifierBodyMass", 70, "2026-01-01 08:00:00",
                              unit="furlong")])
        self.assertEqual(s2.build_daily(data["records"])["weight_kg"].iloc[0], 70)
        self.assertTrue(any("furlong" in w for w in data["quality"]["warnings"]))

    # --- implausible values / duplicates -----------------------------------
    def test_implausible_readings_removed_and_counted(self):
        q = "HKQuantityTypeIdentifier"
        data = self.load([
            rec(q + "RestingHeartRate", 58, "2026-01-01 08:00:00", unit="count/min"),
            rec(q + "RestingHeartRate", 0, "2026-01-01 09:00:00", unit="count/min"),
            rec(q + "BodyMass", 700, "2026-01-01 09:00:00", unit="kg"),
        ])
        daily = s2.build_daily(data["records"])
        self.assertEqual(daily["resting_hr"].iloc[0], 58)         # not (58+0)/2
        self.assertNotIn("weight_kg", daily.columns)
        self.assertEqual(data["quality"]["records"]["implausible_removed"], 2)
        self.assertEqual(data["quality"]["metrics"]["resting_hr"]["implausible_removed"], 1)

    def test_exact_duplicate_records_removed(self):
        one = rec("HKQuantityTypeIdentifierStepCount", 500, "2026-01-01 09:00:00")
        data = self.load([one, one])
        self.assertEqual(s2.build_daily(data["records"])["steps"].iloc[0], 500)
        self.assertEqual(data["quality"]["records"]["exact_duplicates_removed"], 1)

    def test_cross_source_dedupe_is_per_hour(self):
        q = "HKQuantityTypeIdentifierStepCount"
        # same hour on two devices -> counted once (the larger)
        same = self.daily([rec(q, 600, "2026-01-01 09:00:00", source="Watch"),
                           rec(q, 500, "2026-01-01 09:10:00", source="Phone")])
        self.assertEqual(same["steps"].iloc[0], 600)
        # different hours, different devices -> both are real activity
        split = self.daily([rec(q, 600, "2026-01-01 09:00:00", source="Watch"),
                            rec(q, 400, "2026-01-01 15:00:00", source="Phone")])
        self.assertEqual(split["steps"].iloc[0], 1000)

    # --- workouts ------------------------------------------------------
    @staticmethod
    def workout(start, end, source, extra=""):
        return ('<Workout workoutActivityType="HKWorkoutActivityTypeRunning" '
                f'duration="30" durationUnit="min" sourceName="{source}" '
                f'startDate="{start} -0800" endDate="{end} -0800" {extra}/>')

    def test_duplicate_workouts_merged_keeping_the_complete_one(self):
        w = self.load([
            self.workout("2026-01-01 07:00:00", "2026-01-01 07:30:00", "Watch",
                         'totalEnergyBurned="300" totalEnergyBurnedUnit="kcal"'),
            self.workout("2026-01-01 07:01:00", "2026-01-01 07:31:00", "App"),
            self.workout("2026-01-02 07:00:00", "2026-01-02 07:30:00", "Watch"),
        ])["workouts"]
        self.assertEqual(len(w), 2)
        first = w.sort_values("start").iloc[0]
        self.assertEqual(first["energy"], 300)          # the record with energy won

    def test_workout_units_converted(self):
        w = self.load([
            '<Workout workoutActivityType="HKWorkoutActivityTypeRunning" duration="1800" '
            'durationUnit="s" sourceName="W" startDate="2026-01-01 07:00:00 -0800" '
            'endDate="2026-01-01 07:30:00 -0800" totalDistance="3.1" '
            'totalDistanceUnit="mi" totalEnergyBurned="418.4" '
            'totalEnergyBurnedUnit="kJ"/>'])["workouts"]
        row = w.iloc[0]
        self.assertAlmostEqual(row["duration_min"], 30.0)
        self.assertAlmostEqual(row["distance"], 4.99, places=1)
        self.assertAlmostEqual(row["energy"], 100.0, places=1)

    def test_impossible_workout_dropped(self):
        w = self.load([
            '<Workout workoutActivityType="HKWorkoutActivityTypeRunning" duration="0" '
            'durationUnit="min" sourceName="W" startDate="2026-01-01 07:00:00 -0800" '
            'endDate="2026-01-01 07:00:00 -0800"/>',
            self.workout("2026-01-02 07:00:00", "2026-01-02 07:30:00", "Watch")])["workouts"]
        self.assertEqual(len(w), 1)

    # --- time ----------------------------------------------------------
    def test_parse_times_keeps_local_and_utc(self):
        local, utc = cd.parse_times(pd.Series(["2025-11-02 06:00:00 -0800"]))
        self.assertEqual(local.iloc[0], pd.Timestamp("2025-11-02 06:00"))
        self.assertEqual(utc.iloc[0], pd.Timestamp("2025-11-02 14:00"))

    def test_daylight_saving_night_has_true_length(self):
        # US fall-back: 22:00 PDT (-0700) -> 06:00 PST (-0800) is 9 real hours
        sleep = s2.build_sleep(self.load([rec_tz(
            SLEEP, ASLEEP, "2025-11-01 22:00:00", "2025-11-02 06:00:00",
            "-0700", "-0800")])["records"])
        self.assertAlmostEqual(sleep["asleep_h"].iloc[0], 9.0, places=2)
        self.assertAlmostEqual(sleep["bed_hour"].iloc[0], 22.0, places=2)  # local clock

    # --- sleep ---------------------------------------------------------
    def night(self, *parts):
        return s2.build_sleep(self.load([
            rec(SLEEP, v, a, b, unit="", source=src) for v, a, b, src in parts])["records"])

    def test_nap_kept_out_of_the_night(self):
        sleep = self.night((ASLEEP, "2026-01-01 23:00:00", "2026-01-02 07:00:00", "w"),
                           (ASLEEP, "2026-01-01 13:00:00", "2026-01-01 14:00:00", "w"))
        self.assertAlmostEqual(sleep["asleep_h"].iloc[0], 8.0, places=2)
        self.assertAlmostEqual(sleep["bed_hour"].iloc[0], 23.0, places=2)
        self.assertAlmostEqual(sleep["nap_h"].iloc[0], 1.0, places=2)

    def test_a_bucket_with_only_a_nap_is_not_a_night(self):
        self.assertTrue(self.night(
            (ASLEEP, "2026-01-01 13:00:00", "2026-01-01 14:00:00", "w")).empty)

    def test_awake_time_is_subtracted(self):
        sleep = self.night(
            (ASLEEP, "2026-01-01 23:00:00", "2026-01-02 07:00:00", "w"),
            ("HKCategoryValueSleepAnalysisAwake", "2026-01-02 02:00:00",
             "2026-01-02 03:00:00", "w"))
        self.assertAlmostEqual(sleep["asleep_h"].iloc[0], 7.0, places=2)
        # Watch-only night: awakenings lower CONTINUITY (7 h asleep over the 8 h period)...
        self.assertAlmostEqual(sleep["continuity"].iloc[0], 7 / 8, places=3)
        # ...but there is no time-in-bed record, so there is no true efficiency
        self.assertTrue(pd.isna(sleep["efficiency"].iloc[0]))

    def test_true_efficiency_needs_an_in_bed_record(self):
        sleep = self.night(
            ("HKCategoryValueSleepAnalysisInBed", "2026-01-01 22:30:00", "2026-01-02 07:30:00", "phone"),
            (ASLEEP, "2026-01-01 23:00:00", "2026-01-02 07:00:00", "watch"))
        self.assertAlmostEqual(sleep["efficiency"].iloc[0], 8 / 9, places=3)   # 8 h asleep / 9 h in bed
        self.assertFalse(bool(sleep["asleep_estimated"].iloc[0]))

    def test_continuity_blank_without_awake_or_stage_records(self):
        sleep = self.night((ASLEEP, "2026-01-01 23:00:00", "2026-01-02 07:00:00", "w"))
        self.assertTrue(pd.isna(sleep["continuity"].iloc[0]))     # not a perfect 100%

    def test_stage_records_make_continuity_available(self):
        sleep = self.night(
            ("HKCategoryValueSleepAnalysisAsleepDeep", "2026-01-01 23:00:00", "2026-01-02 02:00:00", "w"),
            ("HKCategoryValueSleepAnalysisAsleepREM", "2026-01-02 02:00:00", "2026-01-02 07:00:00", "w"))
        self.assertAlmostEqual(sleep["continuity"].iloc[0], 1.0, places=3)

    def test_summary_keeps_efficiency_and_continuity_apart(self):
        idx = pd.date_range("2026-01-05", periods=70)
        sleep = pd.DataFrame({"asleep_h": 7.0, "in_bed_h": 7.5, "efficiency": np.nan,
                              "continuity": 0.97, "bed_hour": 23.0, "wake_hour": 7.0,
                              "deep_h": 1.0, "rem_h": 1.0, "awake_h": 0.2,
                              "stages_recorded": True, "asleep_estimated": False,
                              "nap_h": 0.0}, index=idx)
        html, summary = s2.sec_sleep(sleep)
        self.assertIsNone(summary["avg_efficiency"])
        self.assertEqual(summary["efficiency_nights"], 0)
        self.assertEqual(summary["avg_continuity"], 0.97)
        self.assertIn("never apply the 85%", summary["efficiency_note"])
        self.assertIn("Sleep continuity (Apple Watch)", html)
        self.assertNotIn("Sleep efficiency by month", html)         # nothing honest to draw

    def test_efficiency_blank_without_an_in_bed_signal(self):
        sleep = self.night((ASLEEP, "2026-01-01 23:00:00", "2026-01-02 07:00:00", "w"))
        self.assertTrue(pd.isna(sleep["efficiency"].iloc[0]))   # not a perfect 100%

    def test_inbed_only_night_is_flagged_as_estimated(self):
        sleep = self.night(("HKCategoryValueSleepAnalysisInBed", "2026-01-01 23:00:00",
                            "2026-01-02 07:00:00", "phone"))
        self.assertTrue(bool(sleep["asleep_estimated"].iloc[0]))
        self.assertTrue(pd.isna(sleep["efficiency"].iloc[0]))   # not an invented 90%

    # --- days ----------------------------------------------------------
    def steps_frags(self, values, start="2026-01-01"):
        d0 = datetime.fromisoformat(start)
        return [rec("HKQuantityTypeIdentifierStepCount", v,
                    f"{(d0 + timedelta(days=i)):%Y-%m-%d} 12:00:00")
                for i, v in enumerate(values)]

    def clean_days(self, values):
        data = self.load(self.steps_frags(values))
        r = data["records"]
        return cd.clean_daily(s2.build_daily(r), r["start"].min(), r["start"].max(),
                              data["quality"]), data["quality"]

    def test_first_and_last_day_excluded_from_totals(self):
        daily, q = self.clean_days([9000] * 20)
        self.assertTrue(pd.isna(daily["steps"].iloc[0]) and pd.isna(daily["steps"].iloc[-1]))
        self.assertEqual(daily["steps"].iloc[1], 9000)
        self.assertEqual(len(q["daily"]["edge_days_excluded"]), 2)

    def test_not_worn_day_excluded_but_a_quiet_day_is_kept(self):
        values = [8000] * 30
        values[10] = 60          # phone left at home
        values[11] = 3000        # genuinely quiet day
        daily, q = self.clean_days(values)
        self.assertTrue(pd.isna(daily["steps"].iloc[10]))
        self.assertEqual(daily["steps"].iloc[11], 3000)
        self.assertEqual(q["daily"]["no_wear_days_excluded"]["steps"], 1)

    def test_impossible_daily_total_excluded(self):
        # each record is plausible on its own; together they cannot be one day
        frags = self.steps_frags([8000] * 30)
        frags += [rec("HKQuantityTypeIdentifierStepCount", 30_000,
                      f"2026-01-06 {h:02d}:00:00") for h in (8, 10, 12, 14)]
        data = self.load(frags)
        r = data["records"]
        daily = cd.clean_daily(s2.build_daily(r), r["start"].min(), r["start"].max(),
                               data["quality"])
        self.assertTrue(pd.isna(daily.loc["2026-01-06", "steps"]))
        self.assertEqual(daily.loc["2026-01-07", "steps"], 8000)
        self.assertEqual(data["quality"]["daily"]["implausible_days_blanked"]["steps"], 1)

    def test_a_stray_old_record_cannot_satisfy_the_span(self):
        frags = self.steps_frags([5000], start="2025-01-01") \
              + self.steps_frags([5000] * 10, start="2026-01-01")
        out = self.run_deid(export_xml(frags))
        with self.assertRaisesRegex(s2.InsufficientDataError, "distinct days"):
            s2.load_data(str(out), min_days=90)

    # --- report + dashboard --------------------------------------------
    def test_quality_report_and_dashboard_section(self):
        out = self.run_deid(export_xml(days_of_data(100)))
        res = s2.analyze(str(out), str(self.tmp / "a"))
        self.assertIn("quality", res["sections"])
        report = json.loads(Path(res["quality"]).read_text())
        self.assertGreater(report["records"]["read"], 0)
        self.assertGreaterEqual(len(report["daily"]["edge_days_excluded"]), 1)
        self.assertIn("Data quality", Path(res["dashboard"]).read_text(encoding="utf-8"))

    def test_us_export_end_to_end(self):
        frags = days_of_data(100) + [
            rec("HKQuantityTypeIdentifierBodyMass", 165,
                f"{(datetime(2026, 1, 1) + timedelta(days=i)):%Y-%m-%d} 07:30:00", unit="lb")
            for i in range(100)]
        out = self.run_deid(export_xml(frags))
        res = s2.analyze(str(out), str(self.tmp / "a"))
        summary = json.loads(Path(res["summary"]).read_text())
        weights = [m["weight_kg"] for m in summary["body"]["monthly_body"].values()]
        self.assertTrue(all(abs(w - 74.8) < 0.5 for w in weights), weights)


# ---------------------------------------------------------------------------
# Privacy: what is removed, what is minimised, what step 3 sends
# ---------------------------------------------------------------------------

class TestPrivacy(TmpCase):
    def deid(self, xml, **kw):
        src = self.tmp / "export.xml"
        src.write_text(xml, encoding="utf-8")
        out = self.tmp / f"deid{len(list(self.tmp.glob('deid*')))}"
        s1.deidentify(str(src), str(out), **kw)
        return out

    # --- metadata ----------------------------------------------------------
    def test_metadata_is_allow_listed_not_deny_listed(self):
        meta = ('<MetadataEntry key="HKWasUserEntered" value="1"/>'
                '<MetadataEntry key="SomeAppNote" value="met Alice Smith at 12 Oak St"/>'
                '<MetadataEntry key="HKMetadataKeyUnknownNew" value="3"/>'
                '<MetadataEntry key="HKHeartRateMotionContext" value="mail a@b.com"/>')
        out = self.deid(export_xml([rec("HKQuantityTypeIdentifierStepCount", 5,
                                        "2026-01-01 09:00:00", meta=meta)]))
        text = (out / "records.csv").read_text(encoding="utf-8")
        self.assertIn("HKWasUserEntered=1", text)           # allow-listed, safe value
        for leaked in ("Alice", "Oak St", "UnknownNew", "a@b.com"):
            self.assertNotIn(leaked, text)
        audit = json.loads((out / "deid_audit.json").read_text())
        self.assertEqual(audit["dropped_metadata_keys"]["SomeAppNote"], 1)

    def test_cycle_start_flag_survives(self):
        meta = '<MetadataEntry key="HKMenstrualCycleStart" value="1"/>'
        out = self.deid(export_xml([rec("HKCategoryTypeIdentifierMenstrualFlow",
                                        "HKCategoryValueMenstrualFlowMedium",
                                        "2026-01-01 08:00:00", unit="", meta=meta)]))
        self.assertIn("HKMenstrualCycleStart=1",
                      (out / "records.csv").read_text(encoding="utf-8"))

    def test_scrubber_leaves_dates_and_numbers_alone(self):
        for harmless in ("2026-01-05 07:30:00 -0800", "1234567890", "0.123456789",
                         "Run 5.2 miles at 2025-11-01 08:00"):
            self.assertEqual(s1.scrub_text(harmless), harmless)
        # emails and URLs are caught by both the built-in fallback and scrubadub
        for pii in ("a@b.com", "https://www.example.com/me"):
            self.assertNotEqual(s1.scrub_text(pii), pii, pii)

    @unittest.skipIf(hasattr(s1, "_SCRUBBER"), "phone formats differ under scrubadub")
    def test_fallback_scrubber_catches_common_phone_formats(self):
        for pii in ("(415) 555-0142", "415.555.0142", "+1 415 555 0142", "415-555-0142"):
            self.assertIn("REDACTED", s1.scrub_text(pii), pii)

    # --- time zones ----------------------------------------------------------
    def test_utc_offsets_are_relative_not_absolute(self):
        xml = export_xml([rec_tz("HKQuantityTypeIdentifierStepCount", 1,
                                 "2026-07-01 09:00:00", "2026-07-01 09:10:00",
                                 "-0700", "-0700", unit="count"),
                          rec_tz("HKQuantityTypeIdentifierStepCount", 1,
                                 "2026-01-01 09:00:00", "2026-01-01 09:10:00",
                                 "-0800", "-0800", unit="count")])
        text = (self.deid(xml) / "records.csv").read_text(encoding="utf-8")
        self.assertIn("2026-07-01 09:00:00 +0100", text)   # summer, 1 h from home
        self.assertIn("2026-01-01 09:00:00 +0000", text)   # home offset
        self.assertNotIn("-0800", text)
        self.assertNotIn("-0700", text)

    def test_relative_offsets_still_give_true_durations(self):
        out = self.deid(export_xml([rec_tz(SLEEP, ASLEEP, "2025-11-01 22:00:00",
                                           "2025-11-02 06:00:00", "-0700", "-0800")]))
        sleep = s2.build_sleep(s2.load_data(str(out), min_days=0)["records"])
        self.assertAlmostEqual(sleep["asleep_h"].iloc[0], 9.0, places=2)

    # --- minimal profile -------------------------------------------------------
    def test_age_is_exact_at_export_date(self):
        # born 1 July 1990, exported 1 June 2026 -> still 35
        out = self.deid(export_xml([rec("HKQuantityTypeIdentifierStepCount", 1,
                                        "2026-01-01 09:00:00")], dob="1990-07-01"))
        self.assertEqual(json.loads((out / "profile.json").read_text())["age_at_export"], 35)

    # --- optional date shift -----------------------------------------------------
    def test_date_shift_keeps_weekday_and_time_but_not_the_date(self):
        frags = [rec("HKQuantityTypeIdentifierStepCount", i,
                     f"2026-01-{i:02d} {8 + i % 5:02d}:15:00") for i in range(1, 10)]
        xml = export_xml(frags)
        plain, shifted = self.deid(xml), self.deid(xml, date_shift=True)
        a = pd.read_csv(plain / "records.csv")
        b = pd.read_csv(shifted / "records.csv")
        da = pd.to_datetime(a["startDate"].str.slice(0, 19))
        db = pd.to_datetime(b["startDate"].str.slice(0, 19))
        gap = (da - db).dt.days
        self.assertTrue((gap > 0).all() and (gap % 7 == 0).all())
        self.assertEqual(gap.nunique(), 1)                         # one constant shift
        self.assertTrue((da.dt.dayofweek == db.dt.dayofweek).all())
        self.assertTrue((da.dt.time == db.dt.time).all())
        self.assertNotIn("2026-01", b["startDate"].iloc[0])
        prof = json.loads((shifted / "profile.json").read_text())
        self.assertNotIn("birth_year", prof)                       # would give a wrong age
        self.assertEqual(prof["age_at_export"],
                         json.loads((plain / "profile.json").read_text())["age_at_export"])
        audit = json.loads((shifted / "deid_audit.json").read_text())
        self.assertTrue(audit["date_shift_applied"])
        self.assertNotIn("shift_days", json.dumps(audit) + json.dumps(prof))  # amount stays secret

    def test_date_shift_off_by_default(self):
        out = self.deid(export_xml([rec("HKQuantityTypeIdentifierStepCount", 1,
                                        "2026-01-01 09:00:00")]))
        self.assertIn("2026-01-01", (out / "records.csv").read_text(encoding="utf-8"))
        self.assertFalse(json.loads((out / "deid_audit.json").read_text())["date_shift_applied"])

    def test_shifted_data_still_analyses(self):
        out = self.deid(export_xml(days_of_data(100)), date_shift=True)
        res = s2.analyze(str(out), str(self.tmp / "a"))
        self.assertIn("sleep", res["sections"])

    # --- what step 3 sends ---------------------------------------------------------
    def summary(self):
        out = self.deid(export_xml(days_of_data(100)))
        res = s2.analyze(str(out), str(self.tmp / "a"))
        return json.loads(Path(res["summary"]).read_text()), res, out

    def test_summary_file_has_no_local_paths(self):
        summary, res, out = self.summary()
        self.assertNotIn("generated_from", summary["_meta"])
        self.assertNotIn(str(self.tmp), json.dumps(summary))

    def test_llm_payload_is_minimal(self):
        summary, _, _ = self.summary()
        payload = s3.llm_payload(summary)
        text = json.dumps(payload)
        self.assertNotIn("profile", payload["overview"])
        self.assertNotIn("_meta", payload)
        for forbidden in ("birth_year", "1990", "blood", "skin", "export_date", str(self.tmp)):
            self.assertNotIn(forbidden, text)
        first, last = payload["overview"]["date_range"]
        self.assertEqual((len(first), len(last)), (7, 7))          # months, not days
        self.assertIn("monthly_daily_averages", payload["activity"])  # trends survive

    def test_prompts_carry_sex_and_age_band_but_no_identifiers(self):
        summary, _, _ = self.summary()
        for title, prompt in s3._prompts(summary):
            self.assertIn("biological sex Male", prompt)
            self.assertIn("adult (18", prompt)
            for forbidden in ("birth_year", "1990", "blood", str(self.tmp), "export_date"):
                self.assertNotIn(forbidden, prompt)

    def test_dry_run_writes_preview_without_a_provider_or_key(self):
        _, res, _ = self.summary()
        folder = str(Path(res["summary"]).parent)
        s3.main(["--input", folder, "--output", folder, "--dry-run"])
        preview = (Path(folder) / "llm_request_preview.md").read_text(encoding="utf-8")
        self.assertIn("Nothing was sent", preview)
        self.assertIn("## Request: Sleep suggestions", preview)
        self.assertIn("## System prompt", preview)

    def test_provider_required_unless_dry_run(self):
        with self.assertRaisesRegex(SystemExit, "--provider is required"):
            s3.main(["--input", str(self.tmp)])

    def test_notice_says_what_leaves_the_machine(self):
        remote = s3.send_notice({"provider": "anthropic", "model": "m"})
        self.assertIn("No raw records, exact dates, names", remote)
        self.assertIn("--dry-run", remote)
        self.assertIn("only to your own machine",
                      s3.send_notice({"provider": "ollama", "model": "m"}))


# ---------------------------------------------------------------------------
# Statistics: tests, confidence intervals, false-discovery control
# ---------------------------------------------------------------------------

class TestStatistics(unittest.TestCase):
    IDX = pd.date_range("2026-01-01", periods=120)

    def series(self, values):
        return pd.Series(values, index=self.IDX[:len(values)])

    def test_too_little_data_is_not_tested(self):
        rng = np.random.default_rng(0)
        x, y = self.series(rng.normal(size=20)), self.series(rng.normal(size=20))
        self.assertIsNone(sh.corr_test(x, y))                     # below MIN_CORR_N
        self.assertIsNone(sh.corr_test(self.series([1.0] * 60), self.series(rng.normal(size=60))))

    def test_real_link_is_found_with_a_sensible_interval(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=100)
        res = sh.corr_test(self.series(x), self.series(0.6 * x + rng.normal(size=100)))
        self.assertLess(res["p"], 0.01)
        self.assertTrue(res["ci"][0] < res["r"] < res["ci"][1])
        self.assertGreater(res["ci"][0], 0)

    def test_noise_rarely_looks_like_a_link(self):
        rng = np.random.default_rng(2)
        hits = sum(sh.corr_test(self.series(rng.normal(size=60)),
                                self.series(rng.normal(size=60)), n_perm=200)["p"] < 0.05
                   for _ in range(60))
        self.assertLessEqual(hits, 9)             # ~5% expected; generous margin, fixed seed

    def test_weekend_effects_do_not_masquerade_as_a_link(self):
        rng = np.random.default_rng(3)
        weekend = np.array([d.dayofweek >= 5 for d in self.IDX], dtype=float)
        exercise = 30 + 25 * weekend + rng.normal(0, 4, len(self.IDX))   # more on weekends
        sleep = 7 + 1.0 * weekend + rng.normal(0, 0.3, len(self.IDX))    # longer on weekends
        raw = sh.corr_test(self.series(exercise), self.series(sleep), adjust_weekday=False)
        adj = sh.corr_test(self.series(exercise), self.series(sleep), adjust_weekday=True)
        self.assertGreater(raw["r"], 0.5)         # looks like a strong link...
        self.assertLess(abs(adj["r"]), 0.2)       # ...but it is only the weekend
        self.assertGreater(adj["p"], 0.05)

    def test_group_test_needs_enough_nights_per_group(self):
        rng = np.random.default_rng(4)
        self.assertIsNone(sh.group_test({"a": rng.normal(size=9), "b": rng.normal(size=9)}))
        only_one_big = sh.group_test({"a": rng.normal(size=30), "b": rng.normal(size=5)})
        self.assertIsNone(only_one_big)           # a group of 5 is ignored -> one group left

    def test_group_test_separates_real_from_chance(self):
        rng = np.random.default_rng(5)
        real = sh.group_test({"a": rng.normal(7.0, 1, 40), "b": rng.normal(7.9, 1, 40)})
        chance = sh.group_test({"a": rng.normal(7.0, 1, 12), "b": rng.normal(7.0, 1, 12),
                                "c": rng.normal(7.0, 1, 12)})
        self.assertLess(real["p"], 0.01)
        self.assertGreater(chance["p"], 0.05)
        self.assertEqual(real["groups"]["a"]["n"], 40)

    def test_benjamini_hochberg(self):
        self.assertEqual(sh.bh_adjust([0.001, 0.02, 0.04, 0.3, 0.9]),
                         [0.005, 0.05, 0.0667, 0.375, 0.9])
        self.assertEqual(sh.bh_adjust([]), [])

    def test_results_are_reproducible(self):
        rng = np.random.default_rng(6)
        x, y = self.series(rng.normal(size=80)), self.series(rng.normal(size=80))
        self.assertEqual(sh.corr_test(x, y), sh.corr_test(x, y))


class TestInteractions(unittest.TestCase):
    """sec_interactions on hand-built frames with a known planted effect."""

    @staticmethod
    def frames(n=220, seed=11, exercise_drives_sleep=True):
        rng = np.random.default_rng(seed)
        idx = pd.date_range("2026-01-01", periods=n)
        daily = pd.DataFrame({"exercise_min": rng.uniform(0, 70, n),
                              "steps": rng.normal(8000, 1500, n),
                              "hrv": rng.normal(45, 6, n),
                              "resting_hr": rng.normal(60, 3, n)}, index=idx)
        sleep = pd.DataFrame({"asleep_h": 7 + (0.025 * daily["exercise_min"]
                                               if exercise_drives_sleep else 0)
                              + rng.normal(0, 0.4, n),
                              "efficiency": 0.9, "bed_hour": 23.0}, index=idx)
        return daily, sleep

    def run_it(self, **kw):
        daily, sleep = self.frames(**kw)
        html, summary = s2.sec_interactions(daily, sleep, pd.DataFrame(), {})
        return html, summary["correlations"]

    def test_planted_effect_is_flagged_and_unrelated_things_are_not(self):
        html, c = self.run_it()
        self.assertTrue(c["linked_to_sleep"]["More exercise"]["significant"])
        self.assertTrue(c["sleep_by_exercise_bin"]["significant"])
        self.assertFalse(c["linked_to_sleep"]["More steps"]["significant"])
        for entry in c["linked_to_recovery"].values():            # hrv is pure noise
            self.assertFalse(entry["significant"])
        self.assertFalse(c["next_hrv_by_sleep_bin"]["significant"])

    def test_nothing_is_called_a_pattern_in_pure_noise(self):
        html, c = self.run_it(exercise_drives_sleep=False)
        flags = [e["significant"] for e in c["linked_to_sleep"].values()] \
              + [e["significant"] for e in c["linked_to_recovery"].values()] \
              + [c["sleep_by_exercise_bin"]["significant"], c["next_hrv_by_sleep_bin"]["significant"]]
        self.assertFalse(any(flags))
        self.assertIn("not distinguishable from chance", html)
        self.assertIn("#cfd6df", html)                            # grey = not clear

    def test_q_values_stay_attached_to_the_right_comparison(self):
        _, c = self.run_it()
        entries = []
        for v in c.values():
            if isinstance(v, dict) and "q" in v:
                entries.append(v)
            elif isinstance(v, dict):
                entries += [e for e in v.values() if isinstance(e, dict) and "q" in e]
        ps = [e["p"] for e in entries]
        expected = dict(zip(sorted(ps), sh.bh_adjust(sorted(ps))))
        for e in entries:                                          # q is BH of ALL p-values
            self.assertAlmostEqual(e["q"], expected[e["p"]], places=3)
            self.assertEqual(e["significant"], e["q"] < sh.ALPHA_Q)

    def test_summary_documents_the_method(self):
        daily, sleep = self.frames()
        _, summary = s2.sec_interactions(daily, sleep, pd.DataFrame(), {})
        self.assertIn("false-discovery", summary["method"])
        self.assertIn("Spearman", summary["method"])

    def test_too_few_days_reports_nothing(self):
        daily, sleep = self.frames(n=20)
        html, summary = s2.sec_interactions(daily, sleep, pd.DataFrame(), {})
        self.assertEqual(summary["correlations"], {})
        self.assertIn("Not enough overlapping data", html)

    def test_dose_bars_show_intervals_and_say_when_groups_are_not_different(self):
        rng = np.random.default_rng(8)
        res = sh.group_test({"a": rng.normal(7, 1, 30), "b": rng.normal(7, 1, 30)})
        html = s2.dose_bars(res, "t", "cap.", "hours", significant=False)
        self.assertIn("error_y", html)
        self.assertIn("not clearly different", html)
        self.assertIn("#cfd6df", html)


class TestCycleLimits(unittest.TestCase):
    @staticmethod
    def flow_records(starts, length=4):
        rows = []
        for st in starts:
            for i in range(length):
                rows.append({"type": s2.FLOW_TYPE, "value": "HKCategoryValueMenstrualFlowMedium",
                             "start": pd.Timestamp(st) + pd.Timedelta(days=i),
                             "metadata": ""})
        return pd.DataFrame(rows)

    def test_a_90_day_gap_is_unlogged_periods_not_a_cycle(self):
        info = s2.build_cycles(self.flow_records(
            ["2026-01-01", "2026-01-29", "2026-04-29", "2026-05-27"]))   # gaps 28, 90, 28
        self.assertEqual([c["valid"] for c in info["cycles"]], [True, False, True, False])
        self.assertEqual(info["median_cycle_len"], 28)
        self.assertEqual(info["skipped_long_gaps"], 1)

    def test_no_phase_is_estimated_for_an_invalid_cycle(self):
        info = s2.build_cycles(self.flow_records(["2026-01-01", "2026-01-29", "2026-04-29"]))
        daily = pd.DataFrame({"steps": 1.0}, index=pd.date_range("2026-01-01", "2026-04-20"))
        phased = s2.add_cycle_phase(daily, info)
        self.assertTrue(phased.loc["2026-01-02":"2026-01-20", "phase"].notna().all())
        self.assertTrue(phased.loc["2026-02-10":"2026-04-10", "phase"].isna().all())

    def test_section_explains_the_skipped_gap_and_that_phases_are_estimates(self):
        info = s2.build_cycles(self.flow_records(["2026-01-01", "2026-01-29", "2026-04-29",
                                                  "2026-05-27", "2026-06-24"]))
        daily = s2.add_cycle_phase(pd.DataFrame(
            {"hrv": 40.0, "steps": 5000.0}, index=pd.date_range("2026-01-01", "2026-07-20")),
            info)
        html, summary = s2.sec_cycle(daily, info)
        self.assertIn("treated as periods that were not logged", html)
        self.assertIn("not confirmed ovulation", html)
        self.assertEqual(summary["long_gaps_excluded"], 1)

    def test_three_cycles_needed_before_regularity_is_judged(self):
        info = s2.build_cycles(self.flow_records(["2026-01-01", "2026-01-29", "2026-03-10"]))
        html, _ = s2.sec_cycle(pd.DataFrame({"steps": [1.0]}, index=[pd.Timestamp("2026-01-01")]),
                               info)
        self.assertIn("Three or more completed cycles", html)
        self.assertNotIn("worth discussing", html)


class TestDashboardHtml(TmpCase):
    def test_chart_data_is_written_once_and_cannot_close_the_script(self):
        html = s2.fig_html([s2.trace("bar", ["UNIQ123</script><b>x"], [1], "t")], "t")
        self.assertEqual(html.count("UNIQ123"), 1)                # not duplicated any more
        self.assertEqual(html.count("</script>"), 1)              # only the real closing tag
        self.assertIn("<\\/script>", html)

    def test_plotly_script_is_integrity_checked_and_charts_are_remeasured(self):
        out = self.tmp / "deid"
        src = self.tmp / "e.xml"
        src.write_text(export_xml(days_of_data(100)), encoding="utf-8")
        s1.deidentify(str(src), str(out))
        res = s2.analyze(str(out), str(self.tmp / "a"))
        page = Path(res["dashboard"]).read_text(encoding="utf-8")
        self.assertRegex(page, r'integrity="sha384-[A-Za-z0-9+/]{64}"')
        self.assertIn('crossorigin="anonymous"', page)
        self.assertIn("Plotly.Plots.resize", page)
        self.assertIn("generated by apple-health-insights", page)
        self.assertNotIn("apple-health-skill", page)

    def test_trend_baseline_is_the_first_three_months(self):
        idx = pd.date_range("2026-01-01", periods=5, freq="MS")
        out = s2.norm_index(pd.DataFrame({"steps": [10, 20, 30, 40, 50]}, index=idx))
        self.assertEqual(list(out["steps"]), [50.0, 100.0, 150.0, 200.0, 250.0])


# ---------------------------------------------------------------------------
# Weekly guideline figures
# ---------------------------------------------------------------------------

class TestWeeklyGuideline(unittest.TestCase):
    def test_complete_weeks_scaled_and_strength_days_counted(self):
        idx = pd.date_range("2026-01-05", "2026-03-18")           # Mon .. Wed; last week partial
        daily = pd.DataFrame({"exercise_min": 30.0}, index=idx)
        days = [d.date() for d in pd.date_range("2026-01-05", "2026-03-15")
                if d.dayofweek in (1, 3)]                         # Tue + Thu every week
        workouts = pd.DataFrame({"activity": "TraditionalStrengthTraining", "date": days})
        out = s2.weekly_guideline(daily, workouts)
        self.assertEqual(out["weeks_used"], 10)
        self.assertEqual(out["avg_weekly_exercise_min"], 210)
        self.assertEqual(out["weeks_meeting_150_min_pct"], 100)
        self.assertEqual(out["avg_strength_days_per_week"], 2.0)
        self.assertEqual(out["weeks_with_2plus_strength_days_pct"], 100)

    def test_short_weeks_are_scaled_and_sparse_ones_dropped(self):
        idx = list(pd.date_range("2026-01-05", "2026-01-09")) + list(pd.date_range("2026-01-12", "2026-01-13"))
        daily = pd.DataFrame({"exercise_min": 20.0}, index=pd.DatetimeIndex(idx))
        out = s2.weekly_guideline(daily, pd.DataFrame())
        self.assertEqual(out["weeks_used"], 1)                    # the 2-day week is dropped
        self.assertEqual(out["avg_weekly_exercise_min"], 140)     # 5 days x 20 -> scaled to 7
        self.assertNotIn("avg_strength_days_per_week", out)

    def test_no_exercise_data_gives_nothing(self):
        self.assertEqual(s2.weekly_guideline(pd.DataFrame({"steps": [1.0]}), pd.DataFrame()), {})


# ---------------------------------------------------------------------------
# Memory-friendly loading
# ---------------------------------------------------------------------------

class TestLoaderMemory(TmpCase):
    def load(self, fragments):
        out = self.run_deid(export_xml(fragments))
        return s2.load_data(str(out), min_days=0)

    def test_raw_strings_dropped_unused_types_counted(self):
        data = self.load([
            rec("HKQuantityTypeIdentifierStepCount", 500, "2026-01-01 09:00:00"),
            rec("HKQuantityTypeIdentifierEnvironmentalAudioExposure", 60,
                "2026-01-01 09:00:00", unit="dBASPL"),
            rec("HKQuantityTypeIdentifierEnvironmentalAudioExposure", 61,
                "2026-01-01 10:00:00", unit="dBASPL")])
        r = data["records"]
        for gone in ("startDate", "endDate", "device_model"):
            self.assertNotIn(gone, r.columns)
        self.assertEqual(len(r), 1)                                # unused type not kept...
        self.assertEqual(data["record_total"], 3)                  # ...but still counted
        self.assertEqual(data["record_types"], 2)
        self.assertEqual(data["quality"]["records"]["read"], 3)
        self.assertEqual(str(r["type"].dtype), "category")
        self.assertEqual(str(r["source"].dtype), "category")

    def test_records_differing_only_in_value_are_not_merged(self):
        data = self.load([rec("HKQuantityTypeIdentifierStepCount", 500, "2026-01-01 09:00:00"),
                          rec("HKQuantityTypeIdentifierStepCount", 600, "2026-01-01 09:00:00")])
        self.assertEqual(data["quality"]["records"]["exact_duplicates_removed"], 0)
        self.assertEqual(s2.build_daily(data["records"])["steps"].iloc[0], 1100)

    def test_loading_across_chunk_boundaries_matches_one_big_read(self):
        frags = days_of_data(100)
        out = self.run_deid(export_xml(frags))
        whole = s2.load_data(str(out), min_days=0)
        with mock.patch.object(s2, "CHUNK_ROWS", 37):
            chunked = s2.load_data(str(out), min_days=0)
        pd.testing.assert_frame_equal(
            s2.build_daily(whole["records"]).sort_index(),
            s2.build_daily(chunked["records"]).sort_index())
        self.assertEqual(len(whole["records"]), len(chunked["records"]))
        self.assertEqual(whole["record_total"], chunked["record_total"])

    def test_zip_member_is_streamed_not_read_into_memory(self):
        zpath = self.tmp / "export.zip"
        with zipfile.ZipFile(zpath, "w") as z:
            z.writestr("apple_health_export/export.xml", PII_XML)
        handle = s1.open_export_xml(str(zpath))
        try:
            self.assertIsInstance(handle, s1._ZipStream)
            self.assertTrue(handle.read(20).startswith(b"<?xml"))
        finally:
            handle.close()

    def test_large_export_survives_periodic_root_clearing(self):
        n = 25_000                                                  # > the 20,000-row clear interval
        frags = [rec("HKQuantityTypeIdentifierStepCount", i % 50,
                     f"2026-01-{1 + i % 28:02d} {i % 24:02d}:{i % 60:02d}:00") for i in range(n)]
        frags.append(self_workout := ('<Workout workoutActivityType="HKWorkoutActivityTypeRunning" '
                                      'duration="30" durationUnit="min" sourceName="W" '
                                      'startDate="2026-01-01 07:00:00 -0800" '
                                      'endDate="2026-01-01 07:30:00 -0800"/>'))
        out = self.run_deid(export_xml(frags))
        audit = json.loads((out / "deid_audit.json").read_text())
        self.assertEqual(audit["records_written"], n)
        self.assertEqual(audit["workouts_written"], 1)


# ---------------------------------------------------------------------------
# Step 3 reliability
# ---------------------------------------------------------------------------

def reply(text, finish="stop"):
    return (200, {"choices": [{"message": {"content": text}, "finish_reason": finish}]})


def scripted_server(responses):
    """HTTP server that plays back `responses` ((status, json) pairs; the last one
    repeats) and records every request as (path, body, headers)."""
    log = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            log.append((self.path, body, dict(self.headers)))
            status, payload = responses.pop(0) if len(responses) > 1 else responses[0]
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, log


class TestSuggestReliability(TmpCase):
    def setUp(self):
        super().setUp()
        (self.tmp / "analysis_summary.json").write_text(json.dumps(
            {"sleep": {"avg_sleep_h": 6.5, "bedtime_std_h": 1.4}, "_meta": {}}))
        patcher = mock.patch.object(s3, "_sleep", lambda seconds: None)   # no real waiting
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_suggest(self, responses):
        server, log = scripted_server(responses)
        self.addCleanup(server.shutdown)
        cfg = s3.resolve_config("openai-compatible", model="m", api_key="k",
                                base_url=f"http://127.0.0.1:{server.server_port}/v1")
        return s3.suggest(str(self.tmp), str(self.tmp), cfg), log

    # --- cut-off and empty answers ----------------------------------------
    def test_cut_off_answer_is_retried_with_double_the_budget(self):
        md, log = self.run_suggest([reply("part", "length"), reply("Full answer.")])
        self.assertEqual(log[0][1]["max_tokens"], s3.MAX_OUT_TOKENS)
        self.assertEqual(log[1][1]["max_tokens"], 2 * s3.MAX_OUT_TOKENS)
        text = Path(md).read_text(encoding="utf-8")
        self.assertIn("Full answer.", text)
        self.assertNotIn("cut off", text)

    def test_answer_still_cut_off_at_the_cap_is_marked_in_the_report(self):
        md, log = self.run_suggest([reply("partial", "length")])
        self.assertEqual(max(b["max_tokens"] for _, b, _ in log), s3.MAX_OUT_CAP)
        self.assertIn("cut off by the model's output limit", Path(md).read_text(encoding="utf-8"))

    def test_empty_answer_gives_an_actionable_error(self):
        with self.assertRaisesRegex(SystemExit, "no visible text"):
            self.run_suggest([reply("", "stop")])

    # --- transient failures ---------------------------------------------------
    def test_rate_limit_then_success_is_retried(self):
        waits = []
        with mock.patch.object(s3, "_sleep", waits.append):
            md, log = self.run_suggest([(429, {"error": "slow down"}), reply("ok")])
        self.assertIn("ok", Path(md).read_text(encoding="utf-8"))
        self.assertTrue(waits)                                      # it backed off

    def test_persistent_server_error_is_reported_with_its_status(self):
        with self.assertRaisesRegex(SystemExit, "returned 500"):
            self.run_suggest([(500, {"error": "boom"})])

    def test_finished_sections_are_saved_when_a_later_call_fails(self):
        with self.assertRaises(SystemExit):
            self.run_suggest([reply("Sleep part."), reply("Exercise part."),
                              (400, {"error": "bad"})])
        partial = (self.tmp / "report.partial.md").read_text(encoding="utf-8")
        self.assertIn("## Sleep suggestions", partial)
        self.assertIn("Exercise part.", partial)
        self.assertFalse((self.tmp / "report.md").exists())

    def test_partial_file_is_removed_after_a_clean_run(self):
        self.run_suggest([reply("fine")])
        self.assertFalse((self.tmp / "report.partial.md").exists())

    # --- provider parameters ------------------------------------------------------
    def test_openai_parameters_depend_on_the_model_family(self):
        self.assertTrue(s3._is_openai_reasoning("gpt-5.5"))
        self.assertTrue(s3._is_openai_reasoning("o3-mini"))
        self.assertFalse(s3._is_openai_reasoning("gpt-4.1-mini"))
        server, log = scripted_server([reply("x")])
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/v1"
        s3._call_openai("gpt-4.1-mini", "sys", "user", "k", url, 100)
        s3._call_openai("gpt-5.5", "sys", "user", "k", url, 100)
        classic, reasoning = log[0][1], log[1][1]
        self.assertIn("max_tokens", classic)
        self.assertNotIn("reasoning_effort", classic)               # would be rejected
        self.assertIn("max_completion_tokens", reasoning)
        self.assertEqual(reasoning["reasoning_effort"], "low")

    def test_anthropic_adapter_ignores_thinking_blocks_and_detects_truncation(self):
        server, log = scripted_server([(200, {"content": [
            {"type": "thinking", "thinking": "hidden"}, {"type": "text", "text": "hi"}],
            "stop_reason": "max_tokens"})])
        self.addCleanup(server.shutdown)
        text, truncated = s3._call_anthropic("m", "sys", "u", "key",
                                             f"http://127.0.0.1:{server.server_port}", 123)
        self.assertEqual((text, truncated), ("hi", True))
        self.assertEqual(log[0][0], "/v1/messages")
        self.assertEqual(log[0][1]["max_tokens"], 123)
        self.assertEqual(log[0][2].get("x-api-key"), "key")

    def test_anthropic_refusal_is_reported_clearly(self):
        server, _ = scripted_server([(200, {"content": [], "stop_reason": "refusal"})])
        self.addCleanup(server.shutdown)
        with self.assertRaisesRegex(SystemExit, "declined"):
            s3._call_anthropic("m", "s", "u", "k", f"http://127.0.0.1:{server.server_port}", 10)

    def test_gemini_adapter_detects_truncation_and_missing_candidates(self):
        server, log = scripted_server([(200, {"candidates": [{
            "content": {"parts": [{"text": "partial"}]}, "finishReason": "MAX_TOKENS"}]})])
        self.addCleanup(server.shutdown)
        text, truncated = s3._call_gemini("g", "s", "u", "k",
                                          f"http://127.0.0.1:{server.server_port}", 55)
        self.assertEqual((text, truncated), ("partial", True))
        self.assertEqual(log[0][1]["generationConfig"]["maxOutputTokens"], 55)
        empty, _ = scripted_server([(200, {"promptFeedback": {"blockReason": "SAFETY"}})])
        self.addCleanup(empty.shutdown)
        with self.assertRaisesRegex(SystemExit, "blocked: SAFETY"):
            s3._call_gemini("g", "s", "u", "k", f"http://127.0.0.1:{empty.server_port}", 5)

    def test_ollama_asks_for_a_context_window_big_enough_for_the_prompt(self):
        self.assertEqual(s3.ollama_num_ctx("s" * 1000, "u" * 1000, 1000), 8192)
        big = s3.ollama_num_ctx("s" * 10_000, "u" * 150_000, 8000)
        self.assertGreaterEqual(big, 65536)
        with mock.patch.dict(os.environ, {"OLLAMA_NUM_CTX": "20000"}):
            self.assertEqual(s3.ollama_num_ctx("s", "u", 1), 20000)
        server, log = scripted_server([(200, {"message": {"content": "<think>x</think>ok"},
                                              "done_reason": "length"})])
        self.addCleanup(server.shutdown)
        text, truncated = s3._call_ollama("q", "sys", "user", None,
                                          f"http://127.0.0.1:{server.server_port}", 700)
        self.assertEqual((text, truncated), ("ok", True))
        self.assertEqual(log[0][1]["options"]["num_predict"], 700)
        self.assertIn("num_ctx", log[0][1]["options"])

    def test_malformed_provider_response_is_a_clear_error(self):
        server, _ = scripted_server([(200, {"unexpected": True})])
        self.addCleanup(server.shutdown)
        with self.assertRaisesRegex(SystemExit, "unexpected response"):
            s3._call_openai_compat("m", "s", "u", "k",
                                   f"http://127.0.0.1:{server.server_port}/v1", 10)

    # --- citations ------------------------------------------------------------------
    def test_verify_citations(self):
        payload = {"sleep": {"avg_sleep_h": 6.98, "avg_efficiency": 0.86},
                   "interactions": {"a": {"r": 0.34, "n": 62}}}
        checked, bad = s3.verify_citations(
            "_Based on: NSF + sleep → avg_sleep_h = 7.0, r = 0.34, n = 62, made_up = 5_", payload)
        self.assertEqual((checked, bad), (2, []))                 # 7.0 ~ 6.98; r+n pair; made_up unknown
        checked, bad = s3.verify_citations("_Based on: avg_sleep_h = 9.1_", payload)
        self.assertEqual(bad, ["avg_sleep_h = 9.1"])

    def test_citations_are_only_read_from_based_on_lines(self):
        payload = {"sleep": {"avg_sleep_h": 6.98}}
        checked, bad = s3.verify_citations("You sleep avg_sleep_h = 9.9 hours.\n"
                                           "_Based on: avg_sleep_h = 7.0_", payload)
        self.assertEqual((checked, bad), (1, []))                 # the prose line is ignored

    def test_a_quoted_percentage_matches_a_stored_fraction(self):
        payload = {"sleep": {"avg_efficiency": 0.86}}
        self.assertEqual(s3.verify_citations("_Based on: avg_efficiency = 86_", payload), (1, []))
        self.assertEqual(s3.verify_citations("_Based on: avg_efficiency = 0.86_", payload), (1, []))
        self.assertEqual(s3.verify_citations("_Based on: avg_efficiency = 70_", payload)[1],
                         ["avg_efficiency = 70"])

    def test_r_and_n_must_occur_together(self):
        payload = {"interactions": {"a": {"r": 0.34, "n": 62}, "b": {"r": 0.10, "n": 300}}}
        self.assertEqual(s3.verify_citations("_Based on: r = 0.34, n = 62_", payload)[1], [])
        self.assertEqual(s3.verify_citations("_Based on: r = 0.34, n = 300_", payload)[1],
                         ["r = 0.34, n = 300"])             # each exists, but not together

    def test_prompts_send_an_age_band_not_an_exact_age(self):
        summary = {"overview": {"profile": {"biological_sex": "Female", "age_at_export": 32}}}
        for title, prompt in s3._prompts(summary):
            self.assertIn("adult (18", prompt)
            self.assertNotIn("years old", prompt)
            self.assertNotIn("32", prompt.split("Here is my")[0])

    def test_dry_run_needs_no_provider_key(self):
        import run_skill
        out = self.tmp / "e.xml"
        out.write_text(export_xml(days_of_data(40)), encoding="utf-8")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENAI_API_KEY", None)
            run_skill.main(["--input", str(out), "--workdir", str(self.tmp / "w"),
                            "--min-days", "30", "--no-browser", "--dry-run",
                            "--provider", "openai"])
        self.assertTrue((self.tmp / "w" / "analysis" / "llm_request_preview.md").exists())

    def test_report_states_whether_quoted_figures_match(self):
        md, _ = self.run_suggest([reply("Advice. _Based on: sleep → avg_sleep_h = 6.5_")])
        self.assertIn("figures quoted", Path(md).read_text(encoding="utf-8"))
        self.assertIn("match the analysis summary", Path(md).read_text(encoding="utf-8"))
        md, _ = self.run_suggest([reply("Advice. _Based on: sleep → avg_sleep_h = 9.9_")])
        text = Path(md).read_text(encoding="utf-8")
        self.assertIn("do not match", text)
        self.assertIn("avg_sleep_h = 9.9", text)

    # --- prompts and wording -----------------------------------------------------------
    def test_prompts_use_precomputed_figures_and_significance(self):
        prompts = dict(s3._prompts({"overview": {"profile": {}}, "sleep": {}}))
        self.assertIn("weekly_guideline_metrics", prompts["Exercise plan"])
        self.assertIn("significant", prompts["Integrated insights"])
        self.assertIn("estimated nights", prompts["Sleep suggestions"])
        self.assertIn("EVIDENCE RULES", s3.SYSTEM_PROMPT)
        self.assertIn("WRITE FOR A LAY READER", s3.SYSTEM_PROMPT)
        self.assertIn("never print internal field names", s3.SYSTEM_PROMPT)

    def test_guidelines_do_not_cite_unverifiable_sources(self):
        for claim in ("June 2026", "ten-year", "AASM", "3rd ed"):
            self.assertNotIn(claim, s3.SYSTEM_PROMPT)

    def test_cost_estimate_flags_unverified_prices_and_uses_current_claude_models(self):
        text = s3.estimate_cost({"some": "summary"})
        self.assertIn("Claude Sonnet 5.5", text)
        self.assertIn("not re-verified", text)
        self.assertEqual(s3.DEFAULT_MODELS["anthropic"], "claude-sonnet-5-5")


class TestReviewFixes(TmpCase):
    """Regression tests for issues found by an independent review."""

    # --- group comparisons are adjusted for the weekday too ---------------
    def test_weekday_pattern_does_not_create_group_differences(self):
        rng = np.random.default_rng(21)
        n = 260
        idx = pd.date_range("2026-01-01", periods=n)
        weekend = np.isin(idx.dayofweek, (4, 5)).astype(float)       # Fri/Sat
        daily = pd.DataFrame({"exercise_min": 15 + 45 * weekend + rng.normal(0, 4, n),
                              "steps": 8000 + rng.normal(0, 800, n),
                              "hrv": 45 + rng.normal(0, 4, n)}, index=idx)
        sleep = pd.DataFrame({"asleep_h": 7 + 0.9 * weekend + rng.normal(0, 0.3, n),
                              "efficiency": 0.9, "bed_hour": 23.0}, index=idx)
        days = [d for d, w in zip(idx, weekend) if w]                # workouts only Fri/Sat
        wo = pd.DataFrame({"date": [d.date() for d in days],
                           "start": [d + pd.Timedelta(hours=7) for d in days],
                           "start_hour": 7, "activity": "Running"})
        _, summary = s2.sec_interactions(daily, sleep, wo, {})
        c = summary["correlations"]
        self.assertFalse(c["sleep_by_exercise_bin"]["significant"])
        self.assertFalse(c["sleep_workout_vs_rest_day_h"]["significant"])

    def test_group_test_aligned_basics(self):
        rng = np.random.default_rng(22)
        idx = pd.date_range("2026-01-01", periods=120)
        g = pd.Series(np.where(np.arange(120) % 30 < 15, "a", "b"), index=idx)   # clumped in time
        real = pd.Series(7 + 1.2 * (g == "b") + rng.normal(0, 0.4, 120), index=idx)
        self.assertLess(sh.group_test_aligned(real, g)["p"], 0.01)
        # a probabilistic method is tested by its false-positive RATE, not by one draw
        false_hits = sum(
            sh.group_test_aligned(pd.Series(7 + rng.normal(0, 0.4, 120), index=idx), g,
                                  n_perm=300)["p"] < 0.05 for _ in range(60))
        self.assertLessEqual(false_hits, 10)                           # ~5% expected
        tiny = pd.Series(["a"] * 5 + ["b"] * 5, index=idx[:10])
        self.assertIsNone(sh.group_test_aligned(pd.Series(1.0, index=idx[:10]), tiny))

    def test_autocorrelated_noise_is_rarely_called_a_pattern(self):
        def ar1(rng, n, rho):
            e, x = rng.normal(size=n), np.zeros(n)
            for i in range(1, n):
                x[i] = rho * x[i - 1] + np.sqrt(1 - rho * rho) * e[i]
            return x
        flagged = 0
        for seed in range(8):
            rng = np.random.default_rng(seed)
            n, idx = 300, pd.date_range("2026-01-01", periods=300)
            daily = pd.DataFrame({"exercise_min": 30 + 10 * ar1(rng, n, .6),
                                  "steps": 8000 + 1500 * ar1(rng, n, .6),
                                  "hrv": 45 + 6 * ar1(rng, n, .6)}, index=idx)
            sleep = pd.DataFrame({"asleep_h": 7 + 0.4 * ar1(rng, n, .6),
                                  "efficiency": 0.9, "bed_hour": 23.0}, index=idx)
            _, summary = s2.sec_interactions(daily, sleep, pd.DataFrame(), {})
            flags = []
            for v in summary["correlations"].values():
                if isinstance(v, dict) and "significant" in v:
                    flags.append(v["significant"])
                elif isinstance(v, dict):
                    flags += [e["significant"] for e in v.values()
                              if isinstance(e, dict) and "significant" in e]
            flagged += any(flags)
        self.assertLessEqual(flagged, 2)          # before the fix roughly a third of runs

    def test_correlation_interval_is_wider_for_autocorrelated_data(self):
        rng = np.random.default_rng(23)
        idx = pd.date_range("2026-01-01", periods=200)
        white_x, white_y = rng.normal(size=200), rng.normal(size=200)
        slow = lambda: pd.Series(np.cumsum(rng.normal(size=200)), index=idx)
        a = sh.corr_test(pd.Series(white_x, idx), pd.Series(white_y, idx))
        b = sh.corr_test(slow(), slow())
        self.assertGreater(b["ci"][1] - b["ci"][0], a["ci"][1] - a["ci"][0])

    # --- days with no exercise are zero, not missing ------------------------
    def test_days_without_exercise_are_zero_where_the_watch_was_worn(self):
        idx = pd.date_range("2026-01-05", periods=28)
        exercise = pd.Series(np.nan, index=idx)
        exercise.iloc[[3, 10, 17, 24]] = 40.0                         # a few active days
        daily = pd.DataFrame({"exercise_min": exercise, "heart_rate": 70.0,
                              "steps": 6000.0}, index=idx)
        daily.loc[idx[5], "heart_rate"] = np.nan                       # watch not worn that day
        out = s2.fill_inactive_days(daily)
        self.assertEqual(out["exercise_min"].iloc[4], 0.0)
        self.assertTrue(pd.isna(out["exercise_min"].iloc[5]))          # not worn: stays missing
        self.assertAlmostEqual(out["exercise_min"].mean(), 40 * 4 / 24, places=1)   # 24 worn days from day 4

    def test_no_zeros_are_invented_before_exercise_was_ever_recorded(self):
        idx = pd.date_range("2026-01-01", periods=40)
        exercise = pd.Series(np.nan, index=idx)
        exercise.iloc[30:] = 25.0                                      # tracking starts on day 31
        daily = pd.DataFrame({"exercise_min": exercise, "heart_rate": 70.0}, index=idx)
        out = s2.fill_inactive_days(daily)
        self.assertTrue(out["exercise_min"].iloc[:30].isna().all())    # before: no device to record it

    def test_weekly_guideline_works_when_only_some_days_have_exercise(self):
        idx = pd.date_range("2026-01-05", periods=70)
        exercise = pd.Series(np.nan, index=idx)
        exercise[idx.dayofweek.isin([0, 2, 4])] = 40.0                 # 3 active days a week
        daily = s2.fill_inactive_days(pd.DataFrame(
            {"exercise_min": exercise, "heart_rate": 70.0}, index=idx))
        out = s2.weekly_guideline(daily, pd.DataFrame())
        self.assertEqual(out["avg_weekly_exercise_min"], 120)          # 3 x 40, not inflated

    # --- robustness ---------------------------------------------------------
    def test_steps_that_are_all_missing_after_cleaning_do_not_crash(self):
        d0 = datetime(2026, 1, 1)
        frags = []
        for i in range(100):
            day = (d0 + timedelta(days=i)).strftime("%Y-%m-%d")
            nxt = (d0 + timedelta(days=i + 1)).strftime("%Y-%m-%d")
            frags.append(rec(SLEEP, ASLEEP, f"{day} 23:00:00", f"{nxt} 06:30:00", unit=""))
        frags.append(rec("HKQuantityTypeIdentifierStepCount", 5000, "2026-01-01 12:00:00"))  # edge day only
        out = self.run_deid(export_xml(frags))
        res = s2.analyze(str(out), str(self.tmp / "a"))                # used to raise on idxmax
        self.assertIn("sleep", res["sections"])
        self.assertNotIn("activity", res["sections"])

    def test_clock_label_carries_minutes_into_the_hour(self):
        self.assertEqual(s2.clock_label(23.995), "00:00")
        self.assertEqual(s2.clock_label(23.5), "23:30")
        self.assertEqual(s2.clock_label(25.25), "01:15")               # past midnight

    # --- html safety ----------------------------------------------------------
    def test_text_from_the_export_cannot_inject_html(self):
        frags = days_of_data(100)
        frags.append(rec("HKQuantityTypeIdentifierBodyMass", 70, "2026-02-01 08:00:00",
                         unit="&lt;img src=x onerror=alert(1)&gt;"))
        out = self.run_deid(export_xml(frags, sex="HKBiologicalSex&lt;script&gt;alert(2)&lt;/script&gt;"))
        res = s2.analyze(str(out), str(self.tmp / "a"))
        page = Path(res["dashboard"]).read_text(encoding="utf-8")
        self.assertNotIn("<img src=x", page)
        self.assertNotIn("<script>alert(2)", page)
        self.assertIn("&lt;img src=x", page)                           # shown, but as text


# ---------------------------------------------------------------------------
# Step 3 — LLM suggestions
# ---------------------------------------------------------------------------

class _MockLLM(BaseHTTPRequestHandler):
    """Tiny OpenAI-compatible endpoint returning a canned suggestion."""

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n))
        assert body["messages"][0]["role"] == "system"
        resp = {"choices": [{"message": {
            "content": "## Advice\n- **Sleep more**: your data says so.\n"}}]}
        payload = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *a):  # silence test output
        pass


class TestSuggest(TmpCase):
    def test_unknown_provider_rejected(self):
        with self.assertRaisesRegex(SystemExit, "unknown provider"):
            s3.resolve_config("banana")

    def test_missing_key_rejected(self):
        old = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            with self.assertRaisesRegex(SystemExit, "no API key"):
                s3.resolve_config("anthropic")
        finally:
            if old is not None:
                os.environ["ANTHROPIC_API_KEY"] = old

    def test_key_from_env(self):
        os.environ["OPENAI_API_KEY"] = "sk-test"
        try:
            cfg = s3.resolve_config("openai")
            self.assertEqual(cfg["key"], "sk-test")
            self.assertTrue(cfg["model"])  # default model filled in
        finally:
            del os.environ["OPENAI_API_KEY"]

    def test_ollama_needs_no_key(self):
        cfg = s3.resolve_config("ollama")
        self.assertIsNone(cfg["key"])
        self.assertEqual(cfg["model"], "qwen3:8b")

    def test_openai_compatible_requires_base_url(self):
        with self.assertRaisesRegex(SystemExit, "base-url"):
            s3.resolve_config("openai-compatible", model="m", api_key="k")

    def test_cost_estimate_mentions_all_tiers(self):
        text = s3.estimate_cost({"some": "summary"})
        self.assertIn("input", text)
        self.assertIn("$", text)
        self.assertIn("free", text)

    def test_markdown_to_html(self):
        html = s3.markdown_to_html("# T\n- **a**: b\n- c\n\npara *i*")
        self.assertIn("<h3>T</h3>", html)
        self.assertIn("<li><b>a</b>: b</li>", html)
        self.assertIn("<i>i</i>", html)
        self.assertIn("<p>", html)

    def test_full_roundtrip_against_mock_server(self):
        server = HTTPServer(("127.0.0.1", 0), _MockLLM)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            (self.tmp / "analysis_summary.json").write_text(
                json.dumps({"sleep": {"avg_sleep_h": 6.5}, "_meta": {}}))
            cfg = s3.resolve_config(
                "openai-compatible", model="mock-model", api_key="k",
                base_url=f"http://127.0.0.1:{server.server_port}/v1")
            md_path = s3.suggest(str(self.tmp), str(self.tmp), cfg)
            md = Path(md_path).read_text(encoding="utf-8")
            self.assertIn("Sleep more", md)
            self.assertIn("not medical advice", md)  # disclaimer present
            html = (self.tmp / "report.html").read_text()
            self.assertIn("<b>Sleep more</b>", html)
        finally:
            server.shutdown()

    def test_missing_summary_clear_error(self):
        cfg = s3.resolve_config("ollama")
        with self.assertRaisesRegex(SystemExit, "step2"):
            s3.suggest(str(self.tmp / "nope"), str(self.tmp), cfg)


# ---------------------------------------------------------------------------
# Example generator sanity
# ---------------------------------------------------------------------------

class TestExamples(TmpCase):
    def test_examples_parse_and_carry_pii(self):
        """The examples must be valid inputs AND contain the PII that step 1
        is supposed to remove (otherwise they wouldn't exercise the deid)."""
        sys.path.insert(0, os.path.join(os.path.dirname(
            os.path.abspath(__file__)), "examples"))
        import generate_examples as gen
        gen.write_export(str(self.tmp / "m"), "male", "Jörg", "1988-03-14",
                         datetime(2026, 1, 1), months=4, seed=1)
        raw = (self.tmp / "m" / "export.xml").read_text(encoding="utf-8")
        self.assertIn("Jörg", raw)
        self.assertIn("example.com", raw)
        self.assertIn("ClinicalRecord", raw)
        out = self.tmp / "deid"
        s1.deidentify(str(self.tmp / "m"), str(out))
        blob = (out / "records.csv").read_text(encoding="utf-8")
        self.assertNotIn("Jörg", blob)
        self.assertNotIn("example.com", blob)
        # and it passes the full analysis
        res = s2.analyze(str(out), str(self.tmp / "a"))
        self.assertTrue(os.path.exists(res["dashboard"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
