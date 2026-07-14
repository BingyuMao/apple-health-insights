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
        self.assertIn("blood_type", prof)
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
