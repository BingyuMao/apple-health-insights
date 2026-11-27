#!/usr/bin/env python3
"""
Step 1 — Extract & de-identify Apple Health data.

Reads the raw Apple Health export (export.zip, export.xml, or the unzipped
apple_health_export/ folder) and produces analysis-ready files with direct
identifiers removed:

    <output>/profile.json             minimal demographics (sex, birth year / age)
    <output>/records.csv              all quantity/category samples
    <output>/workouts.csv             workouts
    <output>/activity_summaries.csv   daily Apple activity-ring summaries
    <output>/deid_audit.json          audit trail of what was removed/transformed

What "de-identified" means here (see readme.md, "What this does and does not
protect"): direct identifiers are removed or replaced, and the quasi-identifiers
we keep are reduced. It is NOT anonymisation and NOT HIPAA Safe Harbor: exact
timestamps are kept because the analysis needs them, and a long time series of
health measurements can be distinctive on its own. Treat the output as your own
personal health data. Optionally, --date-shift moves every date by a secret
whole number of weeks (weekday and time of day are preserved) for datasets you
intend to share.

  REMOVED     owner/device names (sources are pseudonymised to source-01...),
              clinical records, GPS routes, ECG files, device serials and sync
              IDs, free-text metadata (only a short allow-list of metadata keys
              survives), time-zone names, exact date of birth, blood type, skin
              type.
  TRANSFORMED UTC offsets are stored relative to the export's own offset (so the
              absolute time zone is not revealed but durations and daylight-
              saving changes still come out right); date of birth -> birth year
              and an exact age at export.
  KEPT        biological sex, birth year, and every health measurement with its
              timestamps.

Usage:
    python step1_deidentify.py --input export.zip --output deidentified/
    python step1_deidentify.py --input export.zip --output deidentified/ --date-shift
"""

import argparse
import csv
import datetime as _dt
import io
import json
import os
import random
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

# ---------------------------------------------------------------------------
# Belt-and-braces PII scrubber for the few free-text-ish metadata values we keep
# ---------------------------------------------------------------------------
# Metadata is allow-listed (below), so free text never reaches this function in
# normal use; it is a second line of defence. It removes emails, phone numbers,
# SSNs and URLs. It does NOT detect person names: scrubadub's default detectors
# do not include names either, so no claim is made that names are scrubbed.
# (The phone pattern needs phone-like punctuation, so dates and plain numbers
# such as "2026-01-05" or "1234567890" are left alone.)
try:
    import scrubadub  # noqa: F401
    _SCRUBBER = scrubadub.Scrubber()

    def scrub_text(text: str) -> str:
        return _SCRUBBER.clean(text)
except ImportError:
    _PII_PATTERNS = [
        re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),                    # emails
        re.compile(r"\+\d[\d\s().-]{7,}\d"),                        # +1 415 555 0142
        re.compile(r"\(\d{3}\)[\s.-]?\d{3}[\s.-]?\d{4}"),             # (415) 555-0142
        re.compile(r"\b\d{3}[\s.-]\d{3}[\s.-]\d{4}\b"),               # 415-555-0142
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),                       # SSNs
        re.compile(r"https?://\S+"),                                # URLs
    ]

    def scrub_text(text: str) -> str:
        for pat in _PII_PATTERNS:
            text = pat.sub("{{REDACTED}}", text)
        return text

# ---------------------------------------------------------------------------
# De-identification rules
# ---------------------------------------------------------------------------

# Elements dropped entirely: they contain PHI, raw files, or location data.
DROP_ELEMENTS = {
    "ClinicalRecord",      # FHIR clinical documents (names, MRNs, providers)
    "Audiogram",           # exam metadata may embed clinic info
    "WorkoutRoute",        # GPS traces reveal home/work location
    "FileReference",       # paths to ECG/route files in the export
    "HeartRateVariabilityMetadataList",  # raw beat lists, not needed
    "Vision",              # prescription records may embed provider info
    "SensitiveRecord",     # future-proofing: unknown sensitive payloads
}

# <MetadataEntry> is an open-ended key/value bag: third-party apps put notes,
# names, locations and IDs in it. Rather than try to list every identifying key
# (a deny-list always misses one), keep only keys we know are harmless scalars.
# step2 itself only reads HKMenstrualCycleStart.
ALLOWED_METADATA_KEYS = {
    "HKMenstrualCycleStart",
    "HKWasUserEntered",
    "HKIndoorWorkout",
    "HKHeartRateMotionContext",
    "HKMetadataKeyHeartRateMotionContext",   # the key name real exports use
    "HKAverageMETs",
}
# ...and even for those, only short number/token-like values.
SAFE_METADATA_VALUE = re.compile(r"^[\w.+\-/·° ]{1,40}$")

# <Record> attributes copied through to records.csv.
RECORD_FIELDS = ["type", "unit", "value", "startDate", "endDate"]

# Demographics kept because they power the analysis (sex-specific sections,
# age-based guidelines). Blood type and skin type are NOT used anywhere, so they
# are dropped rather than carried along as extra quasi-identifiers.
ME_KEEP = {
    "HKCharacteristicTypeIdentifierBiologicalSex": "biological_sex",
}
ME_DOB_KEY = "HKCharacteristicTypeIdentifierDateOfBirth"


class SourcePseudonymizer:
    """Stable mapping of real source/device names -> 'source-01', 'source-02'…

    The mapping is deterministic within a run (same input name always maps to
    the same pseudonym) so per-source analysis still works, but the real
    device/owner name ("Alice's iPhone") never leaves this script.
    """

    def __init__(self):
        self._map = {}

    def __call__(self, name: str) -> str:
        if not name:
            return ""
        if name not in self._map:
            self._map[name] = f"source-{len(self._map) + 1:02d}"
        return self._map[name]

    @property
    def count(self):
        return len(self._map)


def clean_device(device_str: str) -> str:
    """Keep only the hardware model from a device string, drop the name.

    Raw form: '<<HKDevice>, name:Apple Watch, manufacturer:Apple,
    model:Watch, hardware:Watch6,2, software:9.5>' — 'name:' may contain the
    owner's name on some sources, so we only keep model/hardware fields.
    """
    if not device_str:
        return ""
    kept = []
    for part in device_str.split(","):
        part = part.strip().rstrip(">")
        for key in ("model:", "hardware:"):
            if part.startswith(key):
                kept.append(part)
    return "; ".join(kept)


def birth_year_only(dob: str) -> str:
    """Reduce a full date of birth to the year (keeps age, drops identifier)."""
    m = re.match(r"(\d{4})", dob or "")
    return m.group(1) if m else ""


_TS = re.compile(r"^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})\s*([+-]\d{4})?$")


class TimeSanitizer:
    """Rewrites Apple timestamps ('2026-01-05 07:30:00 -0800').

    * UTC offsets become offsets RELATIVE to the export's own offset, so the
      absolute time zone is not revealed. Durations and daylight-saving
      changes are preserved, because every timestamp moves by the same constant.
    * With shift_days > 0 the date moves back by that many days. Use a
      multiple of 7 to preserve the weekday; the time of day is never changed.
    """

    def __init__(self, shift_days: int = 0):
        self.shift = _dt.timedelta(days=shift_days)
        self.base = None            # minutes: the export's own UTC offset
        self._dates, self._offsets = {}, {}

    @staticmethod
    def _minutes(off: str) -> int:
        return (-1 if off[0] == "-" else 1) * (int(off[1:3]) * 60 + int(off[3:5]))

    def set_base(self, ts: str):
        m = _TS.match(ts or "")
        if m and m.group(3) and self.base is None:
            self.base = self._minutes(m.group(3))

    def date(self, d: str) -> str:
        if not self.shift:
            return d
        if d not in self._dates:
            try:
                self._dates[d] = (_dt.date.fromisoformat(d) - self.shift).isoformat()
            except ValueError:
                self._dates[d] = ""
        return self._dates[d]

    def _offset(self, off: str) -> str:
        if off not in self._offsets:
            mins = self._minutes(off)
            if self.base is None:
                self.base = mins
            rel = mins - self.base
            self._offsets[off] = f"{'-' if rel < 0 else '+'}{abs(rel) // 60:02d}{abs(rel) % 60:02d}"
        return self._offsets[off]

    def __call__(self, ts: str) -> str:
        m = _TS.match(ts or "")
        if not m:
            # unexpected format: with a date shift on, never pass real dates through
            return "" if self.shift else (ts or "")
        d = self.date(m.group(1))
        if not d:
            return ""
        out = f"{d} {m.group(2)}"
        return f"{out} {self._offset(m.group(3))}" if m.group(3) else out


class _ZipStream:
    """Read an export.xml inside a zip WITHOUT loading it into memory.

    (The old code did zf.read(name), which decompressed the whole file, often
    gigabytes, into RAM before parsing began.) Closing it closes the archive.
    """

    def __init__(self, zf: zipfile.ZipFile, name: str):
        self._zf = zf
        self._fh = zf.open(name)

    def read(self, n: int = -1) -> bytes:
        return self._fh.read(n)

    def close(self):
        self._fh.close()
        self._zf.close()


def open_export_xml(input_path: str):
    """Return a binary file-like handle to export.xml from zip/xml/folder input."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input not found: {input_path}")
    if os.path.isdir(input_path):
        for candidate in ("export.xml", os.path.join("apple_health_export", "export.xml")):
            p = os.path.join(input_path, candidate)
            if os.path.exists(p):
                return open(p, "rb")
        raise FileNotFoundError(f"No export.xml found under folder: {input_path}")
    if input_path.lower().endswith(".zip"):
        zf = zipfile.ZipFile(input_path)
        for name in zf.namelist():
            if name.endswith("export.xml") and "cda" not in name.lower():
                return _ZipStream(zf, name)
        zf.close()
        raise FileNotFoundError("export.zip does not contain export.xml")
    return open(input_path, "rb")


def deidentify(input_path: str, output_dir: str, date_shift: bool = False) -> dict:
    """Stream-parse the export and write de-identified outputs.

    Uses iterparse + element clearing so multi-GB exports fit in memory.
    Returns the audit dictionary (also written to deid_audit.json).
    """
    os.makedirs(output_dir, exist_ok=True)
    pseudo = SourcePseudonymizer()
    # A secret whole number of weeks (1-10 years). The amount is never stored.
    shift_days = 7 * random.SystemRandom().randint(52, 520) if date_shift else 0
    ts_clean = TimeSanitizer(shift_days)
    audit = {
        "dropped_elements": {},        # element tag -> count removed
        "dropped_metadata_keys": {},   # metadata key -> count removed
        "scrubbed_text_fields": 0,     # free-text values that were PII-scrubbed
        "sources_pseudonymized": 0,
        "records_written": 0,
        "workouts_written": 0,
        "activity_summaries_written": 0,
        "dob_reduced_to_year": False,
        "utc_offsets_made_relative": True,
        "date_shift_applied": bool(date_shift),
    }
    profile = {}

    rec_path = os.path.join(output_dir, "records.csv")
    wo_path = os.path.join(output_dir, "workouts.csv")
    act_path = os.path.join(output_dir, "activity_summaries.csv")

    rec_cols = RECORD_FIELDS + ["source", "device_model", "metadata"]
    wo_cols = ["workoutActivityType", "duration", "durationUnit", "totalDistance",
               "totalDistanceUnit", "totalEnergyBurned", "totalEnergyBurnedUnit",
               "startDate", "endDate", "source", "device_model", "metadata"]
    act_cols = ["dateComponents", "activeEnergyBurned", "activeEnergyBurnedGoal",
                "appleExerciseTime", "appleExerciseTimeGoal",
                "appleStandHours", "appleStandHoursGoal"]

    def collect_metadata(elem) -> str:
        """Serialize the allow-listed metadata entries as 'k=v; k=v'."""
        nonlocal audit
        pairs = []
        for me in elem.findall("MetadataEntry"):
            key = me.get("key", "")
            value = me.get("value", "")
            if key not in ALLOWED_METADATA_KEYS or not SAFE_METADATA_VALUE.match(value):
                audit["dropped_metadata_keys"][key] = (
                    audit["dropped_metadata_keys"].get(key, 0) + 1)
                continue
            cleaned = scrub_text(value)
            if cleaned != value:
                audit["scrubbed_text_fields"] += 1
            pairs.append(f"{key}={cleaned}")
        return "; ".join(pairs)

    dob_full, export_true = "", ""
    xml_handle = open_export_xml(input_path)
    try:
        with open(rec_path, "w", newline="", encoding="utf-8") as rec_f, \
             open(wo_path, "w", newline="", encoding="utf-8") as wo_f, \
             open(act_path, "w", newline="", encoding="utf-8") as act_f:

            rec_w = csv.DictWriter(rec_f, fieldnames=rec_cols)
            wo_w = csv.DictWriter(wo_f, fieldnames=wo_cols)
            act_w = csv.DictWriter(act_f, fieldnames=act_cols)
            rec_w.writeheader()
            wo_w.writeheader()
            act_w.writeheader()

            try:
                # "start" events are only used to get hold of the root element.
                # elem.clear() empties each finished element, but the (now empty)
                # shells stay attached to the root and add up to hundreds of MB on
                # a large export, so the root is cleared every few thousand rows.
                context = ET.iterparse(xml_handle, events=("start", "end"))
                root, since_clear = None, 0
                for event, elem in context:
                    if event == "start":
                        if root is None:
                            root = elem
                        continue
                    tag = elem.tag
                    since_clear += 1
                    if since_clear >= 20_000 and root is not None:
                        root.clear()
                        since_clear = 0

                    if tag in DROP_ELEMENTS:
                        audit["dropped_elements"][tag] = (
                            audit["dropped_elements"].get(tag, 0) + 1)
                        elem.clear()
                        continue

                    if tag == "Me":
                        for key, out_key in ME_KEEP.items():
                            val = elem.get(key, "")
                            # Values like 'HKBiologicalSexFemale' -> 'Female'
                            profile[out_key] = re.sub(
                                r"^HK\w*?(Sex|Type)", "", val) or val
                        dob_full = elem.get(ME_DOB_KEY, "")
                        if dob_full:
                            profile["birth_year"] = birth_year_only(dob_full)
                            audit["dob_reduced_to_year"] = True
                        elem.clear()

                    elif tag == "ExportDate":
                        export_true = elem.get("value", "")
                        ts_clean.set_base(export_true)
                        elem.clear()

                    elif tag == "Record":
                        row = {f: elem.get(f, "") for f in RECORD_FIELDS}
                        row["startDate"] = ts_clean(row["startDate"])
                        row["endDate"] = ts_clean(row["endDate"])
                        row["source"] = pseudo(elem.get("sourceName", ""))
                        row["device_model"] = clean_device(elem.get("device", ""))
                        row["metadata"] = collect_metadata(elem)
                        rec_w.writerow(row)
                        audit["records_written"] += 1
                        elem.clear()

                    elif tag == "Workout":
                        row = {c: elem.get(c, "") for c in wo_cols
                               if c not in ("source", "device_model", "metadata")}
                        # Older exports store distance/energy as attributes;
                        # newer ones use WorkoutStatistics children. Handle both.
                        for ws in elem.findall("WorkoutStatistics"):
                            wtype = ws.get("type", "")
                            if "DistanceWalkingRunning" in wtype or "DistanceCycling" in wtype:
                                row.setdefault("totalDistance", "")
                                if not row.get("totalDistance"):
                                    row["totalDistance"] = ws.get("sum", "")
                                    row["totalDistanceUnit"] = ws.get("unit", "")
                            if "ActiveEnergyBurned" in wtype and not row.get("totalEnergyBurned"):
                                row["totalEnergyBurned"] = ws.get("sum", "")
                                row["totalEnergyBurnedUnit"] = ws.get("unit", "")
                        row["startDate"] = ts_clean(row["startDate"])
                        row["endDate"] = ts_clean(row["endDate"])
                        row["source"] = pseudo(elem.get("sourceName", ""))
                        row["device_model"] = clean_device(elem.get("device", ""))
                        row["metadata"] = collect_metadata(elem)
                        wo_w.writerow(row)
                        audit["workouts_written"] += 1
                        elem.clear()

                    elif tag == "ActivitySummary":
                        row = {c: elem.get(c, "") for c in act_cols}
                        row["dateComponents"] = ts_clean.date(row["dateComponents"])
                        act_w.writerow(row)
                        audit["activity_summaries_written"] += 1
                        elem.clear()
            except ET.ParseError as exc:
                raise SystemExit(
                    f"ERROR: could not parse export XML ({exc}). "
                    "Re-export your data from the Health app and try again.")
    finally:
        xml_handle.close()

    audit["sources_pseudonymized"] = pseudo.count

    # Exact age at the (true) export date: more precise than birth year, and
    # still correct when dates have been shifted.
    if dob_full and export_true:
        try:
            exp, born = (_dt.date.fromisoformat(export_true[:10]),
                         _dt.date.fromisoformat(dob_full[:10]))
            profile["age_at_export"] = (exp.year - born.year
                                        - ((exp.month, exp.day) < (born.month, born.day)))
        except ValueError:
            pass
    if export_true:
        profile["export_date"] = ts_clean.date(export_true[:10])
    if date_shift:
        profile.pop("birth_year", None)   # birth year + shifted dates would give a wrong age

    with open(os.path.join(output_dir, "profile.json"), "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    with open(os.path.join(output_dir, "deid_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    return audit


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--input", required=True,
                    help="export.zip, export.xml, or unzipped export folder")
    ap.add_argument("--output", default="deidentified",
                    help="output folder for de-identified files (default: deidentified/)")
    ap.add_argument("--date-shift", action="store_true",
                    help="move every date back by a secret whole number of weeks "
                         "(weekday and time of day preserved) - use this when the "
                         "files will be shared")
    args = ap.parse_args(argv)

    audit = deidentify(args.input, args.output, date_shift=args.date_shift)
    print(f"De-identification complete -> {args.output}/")
    print(f"  records:            {audit['records_written']}")
    print(f"  workouts:           {audit['workouts_written']}")
    print(f"  activity summaries: {audit['activity_summaries_written']}")
    print(f"  sources pseudonymized: {audit['sources_pseudonymized']}")
    dropped = sum(audit["dropped_elements"].values())
    print(f"  sensitive elements removed: {dropped} "
          f"({', '.join(audit['dropped_elements']) or 'none found'})")
    if audit["date_shift_applied"]:
        print("  dates shifted by a secret whole number of weeks (weekday/time of day kept)")
    print("Only use the files in this folder for the next steps.")


if __name__ == "__main__":
    main()
