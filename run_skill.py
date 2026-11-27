#!/usr/bin/env python3
"""
Run the whole apple-health-skill pipeline with one command.

    Step 1  remove identifiers from the export -> <workdir>/deidentified/
    Step 2  analyze + build local dashboard   -> <workdir>/analysis/dashboard.html
    Step 3  (optional) LLM suggestions        -> <workdir>/analysis/report.html

Step 3 only runs when you pass --provider (and a key where needed) — your
data never leaves this machine otherwise. With --provider ollama it still
never leaves this machine.

Examples:
    python run_skill.py --input export.zip
    python run_skill.py --input export.zip --provider anthropic
    python run_skill.py --input export.zip --provider ollama --model qwen3:8b
    python run_skill.py --input export.zip --provider openai-compatible \
        --base-url https://openrouter.ai/api/v1 --model meta-llama/llama-3.3-70b-instruct
"""

import argparse
import os
import sys
import webbrowser

import step1_deidentify
import step2_analyze
import step3_suggest


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Apple Health analysis pipeline (remove identifiers -> clean + dashboard -> suggestions)")
    ap.add_argument("--input", required=True,
                    help="export.zip / export.xml / unzipped export folder from the Health app")
    ap.add_argument("--workdir", default="health_output",
                    help="where all outputs go (default: health_output/)")
    ap.add_argument("--min-days", type=int, default=step2_analyze.MIN_DAYS,
                    help="minimum days of data required for analysis (default 90)")
    ap.add_argument("--provider", choices=list(step3_suggest.PROVIDERS),
                    help="enable step 3 with this LLM provider (omit to skip step 3)")
    ap.add_argument("--model", help="LLM model name (step 3)")
    ap.add_argument("--api-key", help="LLM API key (step 3; prefer env vars)")
    ap.add_argument("--base-url", help="LLM API base URL (step 3, openai-compatible)")
    ap.add_argument("--date-shift", action="store_true",
                    help="step 1: move every date back by a secret whole number of "
                         "weeks (weekday/time of day kept) - for files you will share")
    ap.add_argument("--dry-run", action="store_true",
                    help="step 3: write llm_request_preview.md with exactly what would "
                         "be sent, and send nothing (no provider or key needed)")
    ap.add_argument("--no-browser", action="store_true",
                    help="do not auto-open the dashboard in a browser")
    args = ap.parse_args(argv)

    deid_dir = os.path.join(args.workdir, "deidentified")
    analysis_dir = os.path.join(args.workdir, "analysis")

    # Validate step-3 config BEFORE doing any work, so a typo'd provider or a
    # missing key fails fast instead of after minutes of parsing.
    cfg = None
    if args.provider and not args.dry_run:        # a dry run sends nothing, so needs no key
        cfg = step3_suggest.resolve_config(args.provider, args.model,
                                           args.api_key, args.base_url)

    print("== Step 1/3: removing identifiers from the raw export ==")
    step1_deidentify.deidentify(args.input, deid_dir, date_shift=args.date_shift)
    print(f"   done -> {deid_dir}/ (raw export is no longer needed)\n")

    print("== Step 2/3: analysis + dashboard ==")
    try:
        out = step2_analyze.analyze(deid_dir, analysis_dir, args.min_days)
    except step2_analyze.InsufficientDataError as e:
        raise SystemExit(f"STOPPED: {e}")
    dash = os.path.abspath(out["dashboard"])
    print(f"   dashboard -> {dash}\n")

    if args.dry_run:
        print("== Step 3/3: dry run (nothing is sent) ==")
        step3_suggest.write_preview(analysis_dir, analysis_dir)
    elif cfg:
        print("== Step 3/3: LLM suggestions ==")
        with open(out["summary"], encoding="utf-8") as f:
            import json
            print(step3_suggest.estimate_cost(json.load(f)))
        step3_suggest.suggest(analysis_dir, analysis_dir, cfg)
        report = os.path.abspath(os.path.join(analysis_dir, "report.html"))
        print(f"   report -> {report}\n")
    else:
        print("== Step 3 skipped (no --provider given). Your data stayed local. ==\n")

    if not args.no_browser:
        webbrowser.open("file://" + dash)
    print("All done. Open dashboard.html (and report.html if generated) in your browser.")


if __name__ == "__main__":
    main()
