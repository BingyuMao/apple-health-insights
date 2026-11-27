#!/usr/bin/env python3
"""
Step 3 (optional) — LLM-powered health suggestions.

Reads ONLY the analysis summary from step 2 (reduced further before sending, see
llm_payload) and asks an LLM for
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
    "anthropic": "claude-sonnet-5-5",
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
# Output budget per call. Generous on purpose: 2000 truncated long answers, and
# reasoning/thinking models spend part of the budget on hidden reasoning before
# the visible answer. A cut-off or empty answer is detected and retried with
# double the budget (up to MAX_OUT_CAP). 3 calls in total.
MAX_OUT_TOKENS = 8000
MAX_OUT_CAP = 32000
EXPECTED_OUT_TOKENS = 2500   # typical visible output per call, for the cost estimate
RETRY_STATUS = {408, 429, 500, 502, 503, 504, 529}

# Clinical reference values embedded so the model anchors to published guidance
# rather than its own memory. Only well-established sources are cited: NSF sleep
# duration ranges (2015), CDC sleep-hygiene advice, WHO 2020 and the US Physical
# Activity Guidelines (2nd ed.). Exercise-timing advice is general sleep-medicine
# guidance and is labelled as such, not as a formal target. Re-check these against
# the sources before relying on them for anything beyond this tool.
CLINICAL_GUIDELINES = (
    "SLEEP — National Sleep Foundation (NSF, 2015) & CDC:\n"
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
    "PHYSICAL ACTIVITY — WHO 2020, US Physical Activity Guidelines (2nd ed.), AHA:\n"
    "- Aerobic: 150–300 min/week of moderate-intensity, OR 75–150 min/week of "
    "vigorous-intensity, OR an equivalent mix. More gives more benefit; ANY "
    "activity beats none; reduce sedentary time.\n"
    "- Strength: muscle-strengthening for all major muscle groups on 2+ days/week.\n"
    "- Older adults 65+: ALSO do balance/functional training on 3+ days/week to "
    "prevent falls.\n"
    "- Timing: time of day is NOT part of the aerobic target — accumulate the "
    "weekly minutes whenever it is sustainable. General sleep-medicine advice (not "
    "a formal target): moderate exercise is usually fine if it ends a couple of "
    "hours before bed, while very strenuous sessions finishing within ~1–4 h of "
    "bedtime can delay sleep onset for some people."
)

SYSTEM_PROMPT = (
    "You are a careful, evidence-informed health and fitness coach writing a "
    "personalized report from a summary of a user's Apple Health data (names, "
    "exact dates and locations are not included). Two rules define your job:\n\n"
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
    "EVIDENCE RULES: statistics in the summary may carry p, q and a 'significant' "
    "flag. Treat only significant=true comparisons as patterns in this person's data; "
    "describe everything else as 'no clear pattern yet', never as a finding. Never "
    "claim that one thing causes another. Mention the sample size when it is small. "
    "Sleep statistics use nights with MEASURED sleep only (see sleep.basis); nights with "
    "just a phone 'in bed' record are left out because their duration can only be guessed. "
    "State how many nights the sleep figures rest on, and treat any statistic that spans "
    "the period before a Watch was worn with caution. "
    "Sleep efficiency (asleep ÷ time in bed) exists only for nights with an in-bed "
    "record; 'continuity' (asleep ÷ sleep period) is a different, higher-reading Watch "
    "measure, so never apply the 85% efficiency threshold to it and never present them as "
    "the same thing. "
    "The 'data_quality' block says how much of the data is estimated or excluded "
    "(for example sleep nights estimated from phone-only data, which have no "
    "efficiency figure): say so wherever it limits a conclusion.\n\n"
    "WRITE FOR A LAY READER: never print internal field names or raw p, q or "
    "'significant = true/false' values in the prose. Say 'a clear difference' or 'not "
    "clear yet' instead, and put the exact figures only in the closing 'Based on' line. "
    "Keep each of your three answers under about 900 words; prioritise, do not list every "
    "statistic.\n\n"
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
    """(sex, age, band) from the summary. Prefers the exact age at export that
    step 1 computed; otherwise estimates it from birth_year and the last data
    date so no 'current date' is needed."""
    prof = (summary.get("overview", {}) or {}).get("profile", {}) or {}
    sex = (prof.get("biological_sex")
           or summary.get("_meta", {}).get("biological_sex") or "unknown")
    age = None
    if prof.get("age_at_export") is not None:
        try:
            age = int(prof["age_at_export"])
        except (TypeError, ValueError):
            age = None
    if age is None:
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


def llm_payload(summary: dict) -> dict:
    """The only data that leaves this machine in step 3 (for a remote provider).

    The summary is already aggregated (monthly averages, correlations); this
    trims it further to what the model needs:
      * the profile block (birth year, export date, ...) is removed. The model
        gets sex and an age BAND through the prompt text instead;
      * exact first/last dates become months;
      * _meta (generation details) is removed.
    Months are kept as the keys of the trend tables, so the model can describe
    trends over time; no record-level data, names, locations or paths are here.
    """
    out = json.loads(json.dumps(summary, default=str))      # deep copy
    out.pop("_meta", None)
    overview = out.get("overview")
    if isinstance(overview, dict):
        overview.pop("profile", None)
        dr = overview.get("date_range")
        if isinstance(dr, list):
            overview["date_range"] = [str(d)[:7] for d in dr]
    return out


def _prompts(summary: dict):
    sex, age, band = _demographics(summary)
    older = age is not None and age >= 65
    demo = (f"MY PROFILE: {band}, biological sex {sex}"
            # (exact age stays local: the band is all the guidelines need)
            + f".\nGuideline sleep target for me: {_sleep_target(age)} per night, "
            "with a consistent bedtime/wake time.\n"
            "Guideline activity target for me: 150–300 min/week moderate (or "
            "75–150 vigorous) aerobic + muscle-strengthening 2+ days/week"
            + (" + balance/functional training 3+ days/week" if older else "") + ".")
    cycle_hint = (" I track menstrual cycles; account for cycle-phase effects "
                  "where the data supports it." if summary.get("cycle") else "")
    # compact JSON: pretty-printing added ~25% in whitespace tokens on every call
    blob = json.dumps(llm_payload(summary), separators=(",", ":"), default=str)
    return [
        ("Sleep suggestions",
         f"{demo}\n\nHere is my health analysis summary (aggregated, identifiers removed):\n{blob}\n\n"
         "Focus on sleep. First compare my measured sleep (duration, efficiency, "
         "bedtime consistency, weekday-vs-weekend gap) against the clinical sleep "
         "guideline for my age, stating the guideline and the gap in plain numbers. "
         "If data_quality shows many estimated nights, say how that limits the "
         "numbers. "
         "Then give 4-6 prioritized, specific suggestions — concrete bedtime and "
         "wake-time targets, consistency, and relevant sleep-hygiene steps — each "
         "grounded in the guideline AND my data, and each ending with its "
         "`_Based on: <guideline> + <section → metric = value>_` line."
         f"{cycle_hint}"),
        ("Exercise plan",
         f"{demo}\n\nHere is my de-identified health analysis summary:\n{blob}\n\n"
         "First read my current weekly aerobic minutes and strength days from "
         "activity.weekly_guideline_metrics (do not estimate them from monthly "
         "averages; note that strength days count only workouts recorded as strength "
         "training) and compare them to the physical-activity guideline for my age "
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
         "effects. Each entry has p, q and a 'significant' flag: build the habit "
         "changes on significant=true entries and say plainly where nothing is "
         "clear yet. Lean on these concrete numbers. What are the 3 highest-impact "
         "habit changes suggested by how my metrics interact, and how do they help "
         "me meet the sleep and activity guidelines? For each, end with an "
         "`_Based on: <guideline, if relevant> + interactions → <finding> (r=..., "
         "n=...)_` line citing the exact statistic, and note explicitly where "
         "correlations are weak or n is small. Then say what to track next."),
    ]


# ---------------------------------------------------------------------------
# Provider adapters — each takes (model, system, user, key, base_url, max_out)
# and returns (text, truncated). `truncated` is True when the provider says the
# answer was cut off by the output limit.
# ---------------------------------------------------------------------------

def _sleep(seconds):          # separate function so tests can skip the waiting
    import time
    time.sleep(seconds)


def _post(url, headers, body, timeout, attempts=4):
    """POST with retries on timeouts and transient statuses (429/5xx), honouring
    Retry-After. A refused connection (for example Ollama not running) is not
    retried. Raises requests' HTTPError / Timeout / ConnectionError otherwise."""
    for i in range(attempts):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=timeout)
        except requests.exceptions.Timeout:
            if i == attempts - 1:
                raise
            _sleep(min(2 ** (i + 1), 30))
            continue
        if r.status_code in RETRY_STATUS and i < attempts - 1:
            ra = r.headers.get("retry-after", "")
            _sleep(min(float(ra), 60) if ra.replace(".", "", 1).isdigit()
                   else min(2 ** (i + 1), 30))
            continue
        r.raise_for_status()
        return r
    r.raise_for_status()
    return r


def _bad_response(provider, exc):
    raise SystemExit(f"ERROR: unexpected response from {provider} ({exc!r}). "
                     "Re-run with --dry-run to check the request, or try another model.")


def _call_anthropic(model, system, user, key, base_url, max_out):
    r = _post((base_url or "https://api.anthropic.com") + "/v1/messages",
              {"x-api-key": key, "anthropic-version": "2023-06-01",
               "content-type": "application/json"},
              {"model": model, "max_tokens": max_out, "system": system,
               "messages": [{"role": "user", "content": user}]}, timeout=600)
    try:
        data = r.json()
        stop = data.get("stop_reason")
        if stop == "refusal":
            raise SystemExit("ERROR: the model declined to answer this request "
                             "(stop_reason: refusal). Try a different model.")
        text = "".join(b.get("text", "") for b in data["content"]
                       if b.get("type", "text") == "text")
    except (KeyError, TypeError, ValueError) as e:
        _bad_response("Anthropic", e)
    return text, stop == "max_tokens"


def _call_openai_compat(model, system, user, key, base_url, max_out,
                        token_param="max_tokens", extra=None):
    body = {"model": model, token_param: max_out,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    if extra:
        body.update(extra)
    r = _post(base_url.rstrip("/") + "/chat/completions",
              {"Authorization": f"Bearer {key or 'none'}", "content-type": "application/json"},
              body, timeout=600)
    try:
        choice = r.json()["choices"][0]
        text = choice["message"].get("content") or ""
        truncated = choice.get("finish_reason") == "length"
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as e:
        _bad_response("the server", e)
    return text, truncated


def _is_openai_reasoning(model: str) -> bool:
    """gpt-5.x and the o-series are reasoning models; gpt-4.x are not."""
    return bool(re.match(r"^(gpt-5|o\d)", model or ""))


def _call_openai(model, system, user, key, base_url, max_out):
    base = base_url or "https://api.openai.com/v1"
    if _is_openai_reasoning(model):
        # Reasoning models reject max_tokens (they need max_completion_tokens), that
        # budget ALSO covers hidden reasoning, and they accept reasoning_effort.
        return _call_openai_compat(model, system, user, key, base, max_out,
                                   token_param="max_completion_tokens",
                                   extra={"reasoning_effort": "low"})
    # Non-reasoning models (gpt-4.x) reject reasoning_effort, so do not send it.
    return _call_openai_compat(model, system, user, key, base, max_out)


def _call_gemini(model, system, user, key, base_url, max_out):
    # Gemini's native generateContent API: system prompt goes in a separate
    # system_instruction field, key is a header, output text is in candidates.
    # Thinking models count their reasoning against maxOutputTokens.
    root = (base_url or "https://generativelanguage.googleapis.com").rstrip("/")
    r = _post(f"{root}/v1beta/models/{model}:generateContent",
              {"x-goog-api-key": key, "content-type": "application/json"},
              {"system_instruction": {"parts": [{"text": system}]},
               "contents": [{"role": "user", "parts": [{"text": user}]}],
               "generationConfig": {"maxOutputTokens": max_out}}, timeout=600)
    try:
        data = r.json()
        cands = data.get("candidates") or []
        if not cands:
            block = (data.get("promptFeedback") or {}).get("blockReason")
            raise SystemExit("ERROR: Gemini returned no candidates"
                             + (f" (blocked: {block})." if block else
                                f" (response: {json.dumps(data)[:300]})."))
        parts = cands[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        truncated = cands[0].get("finishReason") == "MAX_TOKENS"
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        _bad_response("Gemini", e)
    return text, truncated


def ollama_num_ctx(system: str, user: str, max_out: int) -> int:
    """Context window to request from Ollama. Its default window (a few thousand
    tokens) is far smaller than this prompt, and an over-long prompt is silently
    truncated, which would drop the instructions. Override: OLLAMA_NUM_CTX."""
    env = os.environ.get("OLLAMA_NUM_CTX")
    if env and env.isdigit():
        return int(env)
    needed = (len(system) + len(user)) // 3 + max_out + 512      # ~3 chars/token, cautious
    ctx = 8192
    while ctx < needed and ctx < 131072:
        ctx *= 2
    return ctx


def _call_ollama(model, system, user, key, base_url, max_out):
    r = _post((base_url or "http://localhost:11434") + "/api/chat", {},
              {"model": model, "stream": False,
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": user}],
               "options": {"num_ctx": ollama_num_ctx(system, user, max_out),
                           "num_predict": max_out}},
              timeout=900)    # local models can be slow on laptops
    try:
        data = r.json()
        text = data["message"]["content"]
        truncated = data.get("done_reason") == "length"
    except (KeyError, TypeError, ValueError) as e:
        _bad_response("Ollama", e)
    # strip <think>...</think> emitted by reasoning models like qwen3/deepseek-r1
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip(), truncated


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
    """Rough cost estimate: 3 calls, each sends the (trimmed) summary + a prompt."""
    # measured from the exact text that would be sent (3 prompts + the system prompt each time)
    chars = sum(len(prompt) for _, prompt in _prompts(summary)) + 3 * len(SYSTEM_PROMPT)
    in_tokens = chars // 4                                    # ~4 characters per token
    out_tokens = 3 * EXPECTED_OUT_TOKENS
    lines = [f"Estimated usage: ~{in_tokens:,} input + ~{out_tokens:,} output tokens (3 calls)."]
    # $/1M tokens (input, output). Claude rows were checked against Anthropic's price
    # list in Nov 2026; rows marked * were NOT re-verified - check the provider's page.
    for name, (ci, co) in {"Claude Sonnet 5.5": (2, 10), "Claude Haiku 5.5": (0.10, 0.50),
                           "GPT-5.5 *": (5, 30), "GPT-4.1 mini *": (0.4, 1.6),
                           "Gemini 3.5 Flash *": (1.5, 9), "Ollama (local)": (0, 0)}.items():
        cost = in_tokens / 1e6 * ci + out_tokens / 1e6 * co
        lines.append(f"  {name:<20} ≈ ${cost:.3f}" if cost else f"  {name:<20} free")
    lines.append("  * not re-verified; prices change, check the provider's pricing page")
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


def send_notice(cfg: dict) -> str:
    """One honest sentence about what is about to leave the machine."""
    if cfg["provider"] == "ollama":
        return ("Using a local Ollama model: the summary is sent only to your own "
                "machine.")
    return (f"Sending an aggregated summary to {cfg['provider']} ({cfg['model']}): "
            "monthly averages, correlations and workout totals, plus your sex and an "
            "age band. No raw records, exact dates, names, locations or file paths. "
            "Run with --dry-run first to see exactly what would be sent.")


def write_preview(input_dir: str, output_dir: str) -> str:
    """Write the exact prompts that would be sent, without sending anything and
    without needing an API key. Returns the preview path."""
    sum_path = os.path.join(input_dir, "analysis_summary.json")
    if not os.path.exists(sum_path):
        raise SystemExit(f"ERROR: {sum_path} not found — run step2_analyze.py first.")
    with open(sum_path, encoding="utf-8") as f:
        summary = json.load(f)
    os.makedirs(output_dir, exist_ok=True)
    parts = ["# What step 3 would send to the LLM", "",
             "Nothing was sent. This file shows the system prompt and the three "
             "requests exactly as they would go out.", "",
             "## System prompt", "", SYSTEM_PROMPT, ""]
    chars = len(SYSTEM_PROMPT)
    for title, prompt in _prompts(summary):
        parts += [f"## Request: {title}", "", prompt, ""]
        chars += len(prompt)
    path = os.path.join(output_dir, "llm_request_preview.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"  ~{chars // 4:,} tokens across 3 requests. Review: {os.path.abspath(path)}")
    return path


_CITE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)\s*=\s*(-?\d+(?:\.\d+)?)")


def _numeric_leaves(obj, out=None):
    """{key: [numbers]} for every numeric value in a nested summary."""
    out = {} if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                out.setdefault(str(k), []).append(float(v))
            else:
                _numeric_leaves(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _numeric_leaves(v, out)
    return out


_GENERIC_KEYS = {"n", "r", "p", "q", "mean", "ci"}   # appear everywhere; only r+n jointly


def _rn_pairs(obj, out=None):
    """Every (r, n) pair that occurs together in the summary."""
    out = set() if out is None else out
    if isinstance(obj, dict):
        r, n = obj.get("r"), obj.get("n")
        if isinstance(r, (int, float)) and isinstance(n, (int, float)):
            out.add((float(r), float(n)))
        for v in obj.values():
            _rn_pairs(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _rn_pairs(v, out)
    return out


def verify_citations(text: str, payload: dict):
    """Check the figures quoted in the model's "Based on" lines against the data it
    was given. Returns (checked, mismatches).

    * Only lines containing "Based on" are read, as the report says.
    * A named statistic (avg_sleep_h = 7.0) is judged only when that name exists in
      the summary; values may differ by rounding (1%) and a quoted percentage
      matches a stored fraction (efficiency = 86 vs 0.86).
    * Generic names (n, r, p) occur everywhere, so r and n are checked TOGETHER:
      the quoted pair must occur as a pair somewhere in the summary.
    This catches misquoted numbers, not wrong reasoning.
    """
    known, pairs = _numeric_leaves(payload), _rn_pairs(payload)
    tol = lambda k: max(0.011, 0.01 * abs(k))
    checked, bad = 0, []
    for line in text.splitlines():
        if "based on" not in line.lower():
            continue
        found = {}
        for key, val in _CITE.findall(line):
            found.setdefault(key, float(val))
        if "r" in found and "n" in found:
            checked += 1
            if not any(abs(found["r"] - r) <= 0.011 and found["n"] == n for r, n in pairs):
                bad.append(f"r = {found['r']:g}, n = {found['n']:g}")
        for key, v in found.items():
            if key in _GENERIC_KEYS or key not in known:
                continue
            checked += 1
            if not any(abs(v - k) <= tol(k) or abs(v / 100 - k) <= tol(k) for k in known[key]):
                bad.append(f"{key} = {v:g}")
    return checked, bad


def _generate(call, cfg, prompt, label):
    """One LLM call with protection against cut-off or empty answers: retry once
    with double the output budget, and mark the section if it is still cut off."""
    max_out = MAX_OUT_TOKENS
    text, truncated = "", False
    while True:
        try:
            text, truncated = call(cfg["model"], SYSTEM_PROMPT, prompt, cfg["key"],
                                   cfg["base_url"], max_out)
        except requests.exceptions.ConnectionError:
            hint = (" Is Ollama running? Start it with `ollama serve`."
                    if cfg["provider"] == "ollama" else "")
            raise SystemExit(f"ERROR: could not reach the LLM API.{hint}")
        except requests.exceptions.Timeout:
            raise SystemExit("ERROR: the LLM API timed out. Try again, or use a "
                             "smaller or faster model.")
        except requests.exceptions.HTTPError as e:
            raise SystemExit(f"ERROR: LLM API returned {e.response.status_code}: "
                             f"{e.response.text[:300]}")
        text = (text or "").strip()
        if text and not truncated:
            return text
        if max_out >= MAX_OUT_CAP:
            break
        max_out = min(max_out * 2, MAX_OUT_CAP)
        print(f"    (answer was {'empty' if not text else 'cut off'}; "
              f"retrying with a larger output budget)")
    if not text:
        raise SystemExit(f"ERROR: the model returned no visible text for '{label}' even "
                         "with a large output budget (reasoning models can spend the whole "
                         "budget thinking). Try a different --model.")
    return text + "\n\n_(This section was cut off by the model's output limit.)_"


def suggest(input_dir: str, output_dir: str, cfg: dict) -> str:
    """Run the 3 LLM calls and write report.md + report.html. Returns md path.

    Each finished section is saved to report.partial.md immediately, so a failure
    on call 3 does not throw away calls 1 and 2."""
    sum_path = os.path.join(input_dir, "analysis_summary.json")
    if not os.path.exists(sum_path):
        raise SystemExit(f"ERROR: {sum_path} not found — run step2_analyze.py first.")
    with open(sum_path, encoding="utf-8") as f:
        summary = json.load(f)
    os.makedirs(output_dir, exist_ok=True)

    print(f"  {send_notice(cfg)}")
    call = PROVIDERS[cfg["provider"]]
    partial_path = os.path.join(output_dir, "report.partial.md")
    sections = []
    try:
        for title, prompt in _prompts(summary):
            print(f"  Asking {cfg['model']} for: {title} ...")
            sections.append((title, _generate(call, cfg, prompt, title)))
            with open(partial_path, "w", encoding="utf-8") as f:
                f.write("\n\n".join(f"## {t}\n\n{x}" for t, x in sections))
    except SystemExit:
        if sections:
            print(f"  The {len(sections)} finished section(s) were saved to {partial_path}")
        raise

    disclaimer = ("*These suggestions are generated by an AI model from an aggregated "
                  "summary of your data. They are informational only and not "
                  "medical advice — consult a healthcare professional before "
                  "major changes, especially with any medical condition.*")
    md = ["# Personalized Health Suggestions",
          f"Generated by `{cfg['provider']}/{cfg['model']}` from an aggregated "
          "summary of your analysis. Open `dashboard.html` alongside this report.", "",
          disclaimer, ""]
    payload = llm_payload(summary)
    checked = 0
    mismatched = []
    for title, text in sections:
        md += [f"## {title}", "", text, ""]
        c, bad = verify_citations(text, payload)
        checked += c
        mismatched += bad
    if checked:
        md += ["---", "",
               (f"*Automatic check: {checked - len(mismatched)} of {checked} figures quoted "
                "in the “Based on” lines match the analysis summary."
                + (f" These do not match and should be treated with caution: "
                   f"{', '.join(sorted(set(mismatched)))}." if mismatched else "")
                + " This checks quoted numbers only, not the reasoning.*"), ""]
        if mismatched:
            print(f"  Warning: {len(set(mismatched))} quoted figure(s) do not match the "
                  "analysis summary (noted in the report).")
    md_text = "\n".join(md)

    md_path = os.path.join(output_dir, "report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    if os.path.exists(partial_path):
        os.remove(partial_path)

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
    ap.add_argument("--provider", choices=list(PROVIDERS),
                    help="LLM provider (not needed with --dry-run or --estimate-only)")
    ap.add_argument("--model", help="model name (default depends on provider)")
    ap.add_argument("--api-key", help="API key (prefer env vars — see readme)")
    ap.add_argument("--base-url", help="override API base URL (required for openai-compatible)")
    ap.add_argument("--dry-run", action="store_true",
                    help="write llm_request_preview.md showing exactly what would be "
                         "sent, and exit; sends nothing and needs no API key")
    ap.add_argument("--estimate-only", action="store_true",
                    help="print the cost estimate and exit without calling any API")
    args = ap.parse_args(argv)

    sum_path = os.path.join(args.input, "analysis_summary.json")
    if args.estimate_only:
        with open(sum_path, encoding="utf-8") as f:
            print(estimate_cost(json.load(f)))
        return
    if args.dry_run:
        write_preview(args.input, args.output)
        return
    if not args.provider:
        raise SystemExit("ERROR: --provider is required (or use --dry-run to preview "
                         "what would be sent).")
    cfg = resolve_config(args.provider, args.model, args.api_key, args.base_url)
    md_path = suggest(args.input, args.output, cfg)
    print(f"Report written: {os.path.abspath(md_path)} (+ report.html)")


if __name__ == "__main__":
    main()
