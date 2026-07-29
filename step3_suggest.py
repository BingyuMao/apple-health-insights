#!/usr/bin/env python3
"""
Step 3 (optional) — LLM-powered health suggestions.

Reads ONLY the de-identified analysis summary from step 2 and asks an LLM for
personalized, forward-looking suggestions:

    1. Sleep     : how to sleep better, based on month-to-month sleep trends
    2. Exercise  : a concrete plan for next week / next month / this year
    3. Integrated: cross-metric insights (exercise<->sleep<->heart<->cycle)
                   and the highest-impact habits to change

Outputs <output>/report.md and <output>/report.html.

Providers (pick with --provider):
    anthropic          Claude models          (needs ANTHROPIC_API_KEY)
    openai             OpenAI models          (needs OPENAI_API_KEY)
    gemini             Google Gemini models   (needs GEMINI_API_KEY)
    openai-compatible  any /v1/chat/completions server: OpenRouter, Groq,
                       Together, vLLM, LM Studio... (needs --base-url; key
                       via LLM_API_KEY or --api-key)
    ollama             local open-source models, free & private (no key;
                       install from https://ollama.com, e.g. `ollama pull qwen3:8b`)

API keys are read from environment variables (preferred) or --api-key.
Only requests + stdlib are used — no provider SDKs to install.

Usage:
    python step3_suggest.py --input analysis/ --provider anthropic --model claude-haiku-4-5
    python step3_suggest.py --input analysis/ --provider ollama --model qwen3:8b
"""

import argparse
import html as html_mod
import json
import os
import re
import sys

import requests

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5",
    "openai": "gpt-5.5",
    "gemini": "gemini-3.5-flash",
    "openai-compatible": None,   # must be supplied, depends on the server
    "ollama": "qwen3:8b",
}
KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai-compatible": "LLM_API_KEY",
    "ollama": None,  # local — no key needed
}
MAX_OUT_TOKENS = 2000  # per call; 3 calls total (see estimate_cost)

# Clinical reference values embedded so the model anchors to guidelines rather
# than its own memory. These are the current editions as of 2026: NSF sleep
# durations (2015, reaffirmed by a June 2026 ten-year review); CDC sleep hygiene;
# WHO 2020 physical activity (still current) and US Physical Activity Guidelines
# 2nd ed. (current; 3rd ed. expected ~2028); AASM & recent evidence on timing.
CLINICAL_GUIDELINES = (
    "SLEEP — National Sleep Foundation (NSF; 2015 durations reaffirmed by its "
    "June 2026 ten-year evidence review) & CDC:\n"
    "- Nightly duration by age: teens 13–17 y need 8–10 h; adults 18–64 y need "
    "7–9 h; older adults 65+ y need 7–8 h. Ranges, not exact targets.\n"
    "- Consistency is the #1 CDC tip: keep the SAME bedtime and wake time every "
    "day, INCLUDING weekends. A large weekday↔weekend shift ('social jet lag') "
    "signals not enough weekday sleep.\n"
    "- Efficiency (time asleep ÷ time in bed) is ideally high; below ~85% suggests "
    "trouble falling or staying asleep.\n"
    "- Hygiene: no screens ~30 min before bed; no caffeine in the afternoon/"
    "evening; avoid large meals and alcohol near bedtime; get morning daylight; "
    "keep the bedroom cool, dark, and quiet.\n\n"
    "PHYSICAL ACTIVITY — WHO 2020 (current), US Physical Activity Guidelines "
    "(2nd ed., current), AHA:\n"
    "- Aerobic: 150–300 min/week of moderate-intensity, OR 75–150 min/week of "
    "vigorous-intensity, OR an equivalent mix. More gives more benefit; ANY "
    "activity beats none; reduce sedentary time.\n"
    "- Strength: muscle-strengthening for all major muscle groups on 2+ days/week.\n"
    "- Older adults 65+: ALSO do balance/functional training on 3+ days/week to "
    "prevent falls.\n"
    "- Timing (AASM & recent evidence): time of day is NOT part of the aerobic "
    "target — accumulate the weekly minutes whenever it is sustainable. Moderate "
    "exercise is fine for sleep if it ends ~90 min before bed; the main caveat is "
    "VIGOROUS/strenuous sessions ending within ~1–4 h of bedtime, which can delay "
    "sleep onset and lower overnight HRV."
)

SYSTEM_PROMPT = (
    "You are a careful, evidence-informed health and fitness coach writing a "
    "personalized report from a user's de-identified Apple Health data (no names "
    "or identifying data). Two rules define your job:\n\n"
    "1) GROUND EVERY RECOMMENDATION IN A CLINICAL GUIDELINE. Treat the reference "
    "values below as the safe gold standard. For each recommendation: first state "
    "the guideline target for someone of THIS user's age and sex and name the "
    "guideline body (e.g. 'the National Sleep Foundation recommends 7–9 h for "
    "adults 18–64'); then compare their actual measured numbers to it; then give a "
    "specific, personalized action with a concrete target (an exact bedtime, "
    "minutes/week, days/week). Never contradict the guidelines. If their data "
    "falls outside guideline ranges or hints at a medical issue, tell them to see "
    "a clinician.\n\n"
    "2) USE THE DATA FULLY. Quote the user's actual numbers throughout and turn "
    "them into informative, plain-language statements — do not leave relevant "
    "statistics unused. Prefer concrete numbers over vague advice.\n\n"
    "CLINICAL GUIDELINE REFERENCE (gold standard — cite these):\n"
    + CLINICAL_GUIDELINES + "\n\n"
    "Style: markdown, short sections, concrete numbers. You are not a doctor — for "
    "anything that could indicate a medical problem, advise seeing a clinician "
    "rather than diagnosing. Do not invent data that is not in the summary.\n\n"
    "TRACEABILITY: end each suggestion with an italic line "
    "`_Based on: <guideline> + <analysis section → metric = value>_` that names "
    "BOTH the clinical guideline it follows AND the specific analysis statistic(s) "
    "that justify it. If supporting data is thin (small n, weak correlation), say "
    "so in that line.\n\n"
    "Worked example of the tone: \"You're a 30-year-old male. The National Sleep "
    "Foundation recommends 7–9 hours for adults 18–64. Your data shows a 7.0 h "
    "average with bedtimes varying by 2.3 h — going to bed around 11:30 pm "
    "consistently would keep you in range and cut that variability.\" "
    "_Based on: NSF sleep guideline (7–9 h) + sleep → avg_sleep_h = 7.0, "
    "bedtime_std_h = 2.3_")


def _demographics(summary: dict):
    """(sex, age, band) from the summary. Age is estimated from birth_year and
    the export's last data date so no 'current date' is needed."""
    prof = (summary.get("overview", {}) or {}).get("profile", {}) or {}
    sex = (prof.get("biological_sex")
           or summary.get("_meta", {}).get("biological_sex") or "unknown")
    age = None
    dr = (summary.get("overview", {}) or {}).get("date_range")
    try:
        age = int(dr[1][:4]) - int(prof["birth_year"])
    except (KeyError, TypeError, ValueError, IndexError):
        age = None
    if age is None:
        band = "adult"
    elif age < 18:
        band = "teen (13–17)"
    elif age < 65:
        band = "adult (18–64)"
    else:
        band = "older adult (65+)"
    return sex, age, band


def _sleep_target(age):
    if age is None:
        return "7–9 h (adults 18–64) or 7–8 h (65+)"
    if age < 18:
        return "8–10 h (teens)"
    if age < 65:
        return "7–9 h"
    return "7–8 h"


def _prompts(summary: dict):
    sex, age, band = _demographics(summary)
    older = age is not None and age >= 65
    demo = (f"MY PROFILE: {band}, biological sex {sex}"
            + (f", about {age} years old" if age is not None else "")
            + f".\nGuideline sleep target for me: {_sleep_target(age)} per night, "
            "with a consistent bedtime/wake time.\n"
            "Guideline activity target for me: 150–300 min/week moderate (or "
            "75–150 vigorous) aerobic + muscle-strengthening 2+ days/week"
            + (" + balance/functional training 3+ days/week" if older else "") + ".")
    cycle_hint = (" I track menstrual cycles; account for cycle-phase effects "
                  "where the data supports it." if summary.get("cycle") else "")
    blob = json.dumps(summary, indent=1, default=str)
    return [
        ("Sleep suggestions",
         f"{demo}\n\nHere is my de-identified health analysis summary:\n{blob}\n\n"
         "Focus on sleep. First compare my measured sleep (duration, efficiency, "
         "bedtime consistency, weekday-vs-weekend gap) against the clinical sleep "
         "guideline for my age, stating the guideline and the gap in plain numbers. "
         "Then give 4-6 prioritized, specific suggestions — concrete bedtime and "
         "wake-time targets, consistency, and relevant sleep-hygiene steps — each "
         "grounded in the guideline AND my data, and each ending with its "
         "`_Based on: <guideline> + <section → metric = value>_` line."
         f"{cycle_hint}"),
        ("Exercise plan",
         f"{demo}\n\nHere is my de-identified health analysis summary:\n{blob}\n\n"
         "First estimate my current weekly aerobic minutes and strength days from "
         "the data and compare them to the physical-activity guideline for my age "
         "(weekly aerobic minutes + strength days"
         + (" + balance days" if older else "") + "), stating where I fall short or "
         "meet it. Then design: (a) a concrete plan for NEXT WEEK (day-by-day, with "
         "workout types and timing that respect the exercise-timing caveat), (b) "
         "goals for the NEXT MONTH, and (c) a realistic trajectory for the NEXT "
         "YEAR — each tied to the guideline volume and my measured activity, and "
         "each ending with its `_Based on: <guideline> + <section → metric = value>_` "
         f"line.{cycle_hint}"),
        ("Integrated insights",
         f"{demo}\n\nHere is my de-identified health analysis summary:\n{blob}\n\n"
         "Look at the 'interactions' section, which includes correlation "
         "rankings (linked_to_sleep, linked_to_recovery) and dose-response "
         "tables (sleep_by_exercise_bin, next_hrv_by_sleep_bin, "
         "sleep_by_workout_time_of_day, sleep_by_workout_type) plus cycle-phase "
         "effects. Lean on these concrete numbers. What are the 3 highest-impact "
         "habit changes suggested by how my metrics interact, and how do they help "
         "me meet the sleep and activity guidelines? For each, end with an "
         "`_Based on: <guideline, if relevant> + interactions → <finding> (r=..., "
         "n=...)_` line citing the exact statistic, and note explicitly where "
         "correlations are weak or n is small. Then say what to track next."),
    ]


# ---------------------------------------------------------------------------
# Provider adapters — each takes (model, system, user, key, base_url) -> text
# ---------------------------------------------------------------------------

def _call_anthropic(model, system, user, key, base_url):
    r = requests.post(
        (base_url or "https://api.anthropic.com") + "/v1/messages",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                 "content-type": "application/json"},
        json={"model": model, "max_tokens": MAX_OUT_TOKENS, "system": system,
              "messages": [{"role": "user", "content": user}]},
        timeout=180)
    r.raise_for_status()
    return "".join(b.get("text", "") for b in r.json()["content"])


def _call_openai_compat(model, system, user, key, base_url,
                        token_param="max_tokens", max_out=None, extra=None):
    body = {"model": model, token_param: max_out or MAX_OUT_TOKENS,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    if extra:
        body.update(extra)
    r = requests.post(
        base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {key or 'none'}",
                 "content-type": "application/json"},
        json=body, timeout=300)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def _call_openai(model, system, user, key, base_url):
    # GPT-5.x are reasoning models: they reject max_tokens (need
    # max_completion_tokens) and that budget ALSO covers hidden reasoning
    # tokens — so give generous headroom and keep reasoning light, or the
    # visible answer gets starved to empty. Non-reasoning OpenAI models
    # (e.g. gpt-4.1) accept both fields fine.
    return _call_openai_compat(model, system, user, key,
                               base_url or "https://api.openai.com/v1",
                               token_param="max_completion_tokens",
                               max_out=4 * MAX_OUT_TOKENS,
                               extra={"reasoning_effort": "low"})


def _call_gemini(model, system, user, key, base_url):
    # Gemini's native generateContent API: system prompt goes in a separate
    # system_instruction field, key is a header, output text is in candidates.
    root = (base_url or "https://generativelanguage.googleapis.com").rstrip("/")
    r = requests.post(
        f"{root}/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": key, "content-type": "application/json"},
        json={"system_instruction": {"parts": [{"text": system}]},
              "contents": [{"role": "user", "parts": [{"text": user}]}],
              "generationConfig": {"maxOutputTokens": MAX_OUT_TOKENS}},
        timeout=180)
    r.raise_for_status()
    cands = r.json().get("candidates") or []
    if not cands:
        raise SystemExit("ERROR: Gemini returned no candidates "
                         f"(response: {json.dumps(r.json())[:300]}).")
    parts = cands[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts)


def _call_ollama(model, system, user, key, base_url):
    r = requests.post(
        (base_url or "http://localhost:11434") + "/api/chat",
        json={"model": model, "stream": False,
              "messages": [{"role": "system", "content": system},
                           {"role": "user", "content": user}]},
        timeout=600)  # local models can be slow on laptops
    r.raise_for_status()
    text = r.json()["message"]["content"]
    # strip <think>...</think> emitted by reasoning models like qwen3/deepseek-r1
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


PROVIDERS = {"anthropic": _call_anthropic, "openai": _call_openai,
             "gemini": _call_gemini, "openai-compatible": _call_openai_compat,
             "ollama": _call_ollama}


def resolve_config(provider, model=None, api_key=None, base_url=None):
    """Validate provider settings; resolve model default and API key from env.
    Raises SystemExit with an actionable message when something is missing."""
    if provider not in PROVIDERS:
        raise SystemExit(f"ERROR: unknown provider '{provider}'. "
                         f"Choose from: {', '.join(PROVIDERS)}")
    model = model or DEFAULT_MODELS[provider]
    if not model:
        raise SystemExit("ERROR: --model is required for provider "
                         f"'{provider}' (depends on your server).")
    env = KEY_ENV[provider]
    key = api_key or (os.environ.get(env) if env else None)
    if env and not key:
        raise SystemExit(f"ERROR: no API key. Set the {env} environment "
                         "variable or pass --api-key. (Use --provider ollama "
                         "for a free local model with no key.)")
    if provider == "openai-compatible" and not base_url:
        raise SystemExit("ERROR: --base-url is required for openai-compatible "
                         "(e.g. https://openrouter.ai/api/v1).")
    return {"provider": provider, "model": model, "key": key, "base_url": base_url}


def estimate_cost(summary: dict) -> str:
    """Rough cost estimate: 3 calls, each sends the summary + a short prompt."""
    in_tokens = 3 * (len(json.dumps(summary)) // 4 + 300)   # ~4 chars/token
    out_tokens = 3 * MAX_OUT_TOKENS
    lines = [f"Estimated usage: ~{in_tokens:,} input + ~{out_tokens:,} output tokens (3 calls)."]
    # $/1M tokens (input, output) — see readme for sources; update as prices change.
    for name, (ci, co) in {"Claude Sonnet 5": (3, 15), "Claude Haiku 4.5": (1, 5),
                           "GPT-5.5": (5, 30), "GPT-4.1 mini": (0.4, 1.6),
                           "Gemini 3.5 Flash": (1.5, 9), "Ollama (local)": (0, 0)}.items():
        cost = in_tokens / 1e6 * ci + out_tokens / 1e6 * co
        lines.append(f"  {name:<18} ≈ ${cost:.3f}" if cost else f"  {name:<18} free")
    return "\n".join(lines)


def markdown_to_html(md: str) -> str:
    """Minimal markdown -> HTML (headers, bold, lists, paragraphs) to avoid a
    dependency; good enough for LLM output."""
    out, in_list = [], False
    for line in md.splitlines():
        esc = html_mod.escape(line)
        esc = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc)
        esc = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", esc)
        m = re.match(r"^(#{1,4})\s+(.*)", esc)
        if m:
            if in_list:
                out.append("</ul>"); in_list = False
            lvl = min(len(m.group(1)) + 2, 5)
            out.append(f"<h{lvl}>{m.group(2)}</h{lvl}>")
        elif re.match(r"^\s*[-*+]\s+", esc) or re.match(r"^\s*\d+\.\s+", esc):
            if not in_list:
                out.append("<ul>"); in_list = True
            out.append("<li>" + re.sub(r"^\s*([-*+]|\d+\.)\s+", "", esc) + "</li>")
        elif esc.strip():
            if in_list:
                out.append("</ul>"); in_list = False
            out.append(f"<p>{esc}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def suggest(input_dir: str, output_dir: str, cfg: dict) -> str:
    """Run the 3 LLM calls and write report.md + report.html. Returns md path."""
    sum_path = os.path.join(input_dir, "analysis_summary.json")
    if not os.path.exists(sum_path):
        raise SystemExit(f"ERROR: {sum_path} not found — run step2_analyze.py first.")
    with open(sum_path, encoding="utf-8") as f:
        summary = json.load(f)
    os.makedirs(output_dir, exist_ok=True)

    call = PROVIDERS[cfg["provider"]]
    sections = []
    for title, prompt in _prompts(summary):
        print(f"  Asking {cfg['model']} for: {title} ...")
        try:
            text = call(cfg["model"], SYSTEM_PROMPT, prompt, cfg["key"], cfg["base_url"])
        except requests.exceptions.ConnectionError:
            hint = (" Is Ollama running? Start it with `ollama serve`."
                    if cfg["provider"] == "ollama" else "")
            raise SystemExit(f"ERROR: could not reach the LLM API.{hint}")
        except requests.exceptions.HTTPError as e:
            raise SystemExit(f"ERROR: LLM API returned {e.response.status_code}: "
                             f"{e.response.text[:300]}")
        sections.append((title, text.strip()))

    disclaimer = ("*These suggestions are generated by an AI model from your "
                  "de-identified data. They are informational only and not "
                  "medical advice — consult a healthcare professional before "
                  "major changes, especially with any medical condition.*")
    md = ["# Personalized Health Suggestions",
          f"Generated by `{cfg['provider']}/{cfg['model']}` from your de-identified "
          "analysis. Open `dashboard.html` alongside this report.", "", disclaimer, ""]
    for title, text in sections:
        md += [f"## {title}", "", text, ""]
    md_text = "\n".join(md)

    md_path = os.path.join(output_dir, "report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    body = markdown_to_html(md_text)
    html_page = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Health Suggestions</title><style>
body{{font-family:Inter,-apple-system,sans-serif;background:#f6f7fb;color:#1c2733;margin:0}}
main{{max-width:860px;margin:auto;padding:40px 30px}}
.card{{background:#fff;border-radius:14px;padding:28px 34px;margin-bottom:24px;
box-shadow:0 1px 4px rgba(20,40,70,.08)}}
h1{{color:#22364d}} h2,h3{{color:#4C78A8}} li{{margin:6px 0}}
</style></head><body><main><div class="card">{body}</div></main></body></html>"""
    with open(os.path.join(output_dir, "report.html"), "w", encoding="utf-8") as f:
        f.write(html_page)
    return md_path


def main(argv=None):
    ap = argparse.ArgumentParser(description="LLM health suggestions (optional step 3)")
    ap.add_argument("--input", default="analysis", help="folder from step2_analyze.py")
    ap.add_argument("--output", default="analysis", help="output folder for the report")
    ap.add_argument("--provider", required=True, choices=list(PROVIDERS))
    ap.add_argument("--model", help="model name (default depends on provider)")
    ap.add_argument("--api-key", help="API key (prefer env vars — see readme)")
    ap.add_argument("--base-url", help="override API base URL (required for openai-compatible)")
    ap.add_argument("--estimate-only", action="store_true",
                    help="print the cost estimate and exit without calling any API")
    args = ap.parse_args(argv)

    sum_path = os.path.join(args.input, "analysis_summary.json")
    if args.estimate_only:
        with open(sum_path, encoding="utf-8") as f:
            print(estimate_cost(json.load(f)))
        return
    cfg = resolve_config(args.provider, args.model, args.api_key, args.base_url)
    md_path = suggest(args.input, args.output, cfg)
    print(f"Report written: {os.path.abspath(md_path)} (+ report.html)")


if __name__ == "__main__":
    main()
