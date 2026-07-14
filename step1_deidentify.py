#!/usr/bin/env python3
"""
Step 1 — Extract & de-identify Apple Health data.

Reads the raw Apple Health export (export.zip, export.xml, or the unzipped
apple_health_export/ folder) and produces de-identified, analysis-ready files:

    <output>/profile.json             demographics kept for analysis (sex, birth year, ...)
    <output>/records.csv              all quantity/category samples (de-identified)
    <output>/workouts.csv             workouts (de-identified)
    <output>/activity_summaries.csv   daily Apple activity-ring summaries
    <output>/deid_audit.json          audit trail of what was removed/transformed

De-identification policy (see readme.md for details):
  REMOVED  : device/source names (pseudonymized), owner name, clinical records,
             GPS workout routes, ECG waveform files, free-text PII (emails,
             phones, SSNs, URLs, person names), exact date of birth.
  KEPT     : biological sex, birth YEAR (age), blood type, skin type, and all
             health measurements/timestamps — these are needed for analysis.

PII in free text is scrubbed with `scrubadub` when installed (recommended,
`pip install scrubadub`); otherwise a built-in regex fallback removes emails,
phone numbers, SSNs and URLs. Structured identifiers are handled by explicit
rules either way, so the script is safe to run with zero extra dependencies.

Usage:
    python step1_deidentify.py --input export.zip --output deidentified/
"""

import argparse
import csv
import io
import json
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

# ---------------------------------------------------------------------------
# Optional PII scrubber for free-text fields
# ---------------------------------------------------------------------------
try:
    import scrubadub  # noqa: F401
    _SCRUBBER = scrubadub.Scrubber()

    def scrub_text(text: str) -> str:
        return _SCRUBBER.clean(text)
except ImportError:
    _PII_PATTERNS = [
        re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),                    # emails
        re.compile(r"\+?\d[\d\s().-]{7,}\d"),                       # phone numbers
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

# Metadata keys dropped from <MetadataEntry> (identifying or location-bearing).
DROP_METADATA_KEYS = {
    "HKMetadataKeySyncIdentifier",       # device-unique sync IDs
    "HKMetadataKeyExternalUUID",         # external identifiers
    "HKMetadataKeyDeviceSerialNumber",   # hardware serial numbers
    "HKMetadataKeyUDIDeviceIdentifier",  # unique device identifiers
    "HKTimeZone",                        # narrows physical location
    "HKMetadataKeyTimeZone",
}

# <Record> attributes copied through to records.csv.
RECORD_FIELDS = ["type", "unit", "value", "startDate", "endDate"]

# Category types considered demographics — kept because they power the analysis.
ME_KEEP = {
    "HKCharacteristicTypeIdentifierBiologicalSex": "biological_sex",
    "HKCharacteristicTypeIdentifierBloodType": "blood_type",
    "HKCharacteristicTypeIdentifierFitzpatrickSkinType": "skin_type",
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
                return io.BytesIO(zf.read(name))
        raise FileNotFoundError("export.zip does not contain export.xml")
    return open(input_path, "rb")


def deidentify(input_path: str, output_dir: str) -> dict:
    """Stream-parse the export and write de-identified outputs.

    Uses iterparse + element clearing so multi-GB exports fit in memory.
    Returns the audit dictionary (also written to deid_audit.json).
    """
    os.makedirs(output_dir, exist_ok=True)
    pseudo = SourcePseudonymizer()
    audit = {
        "dropped_elements": {},        # element tag -> count removed
        "dropped_metadata_keys": {},   # metadata key -> count removed
        "scrubbed_text_fields": 0,     # free-text values that were PII-scrubbed
        "sources_pseudonymized": 0,
        "records_written": 0,
        "workouts_written": 0,
        "activity_summaries_written": 0,
        "dob_reduced_to_year": False,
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
        """Serialize kept, scrubbed metadata entries as 'k=v; k=v'."""
        nonlocal audit
        pairs = []
        for me in elem.findall("MetadataEntry"):
            key = me.get("key", "")
            if key in DROP_METADATA_KEYS:
                audit["dropped_metadata_keys"][key] = (
                    audit["dropped_metadata_keys"].get(key, 0) + 1)
                continue
            value = me.get("value", "")
            cleaned = scrub_text(value)
            if cleaned != value:
                audit["scrubbed_text_fields"] += 1
            pairs.append(f"{key}={cleaned}")
        return "; ".join(pairs)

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
                context = ET.iterparse(xml_handle, events=("end",))
                for _, elem in context:
                    tag = elem.tag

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
                        dob = elem.get(ME_DOB_KEY, "")
                        if dob:
                            profile["birth_year"] = birth_year_only(dob)
                            audit["dob_reduced_to_year"] = True
                        elem.clear()

                    elif tag == "ExportDate":
                        profile["export_date"] = elem.get("value", "")
                        elem.clear()

                    elif tag == "Record":
                        row = {f: elem.get(f, "") for f in RECORD_FIELDS}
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
                        row["source"] = pseudo(elem.get("sourceName", ""))
                        row["device_model"] = clean_device(elem.get("device", ""))
                        row["metadata"] = collect_metadata(elem)
                        wo_w.writerow(row)
                        audit["workouts_written"] += 1
                        elem.clear()

                    elif tag == "ActivitySummary":
                        act_w.writerow({c: elem.get(c, "") for c in act_cols})
                        audit["activity_summaries_written"] += 1
                        elem.clear()
            except ET.ParseError as exc:
                raise SystemExit(
                    f"ERROR: could not parse export XML ({exc}). "
                    "Re-export your data from the Health app and try again.")
    finally:
        xml_handle.close()

    audit["sources_pseudonymized"] = pseudo.count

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
    args = ap.parse_args(argv)

    audit = deidentify(args.input, args.output)
    print(f"De-identification complete -> {args.output}/")
    print(f"  records:            {audit['records_written']}")
    print(f"  workouts:           {audit['workouts_written']}")
    print(f"  activity summaries: {audit['activity_summaries_written']}")
    print(f"  sources pseudonymized: {audit['sources_pseudonymized']}")
    dropped = sum(audit["dropped_elements"].values())
    print(f"  sensitive elements removed: {dropped} "
          f"({', '.join(audit['dropped_elements']) or 'none found'})")
    print("Only use the files in this folder for the next steps.")


if __name__ == "__main__":
    main()
