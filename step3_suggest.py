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
MAX_OUT_TOKENS = 1500  # per call; 3 calls total (see estimate_cost)

SYSTEM_PROMPT = (
    "You are a careful, evidence-informed health and fitness coach. You are "
    "given aggregated, de-identified statistics from a user's Apple Health "
    "export (no names or identifying data). Give specific, actionable, "
    "realistic suggestions grounded ONLY in the numbers provided — quote the "
    "user's actual numbers when making a point. Use markdown with short "
    "sections and concrete targets. You are not a doctor: for anything that "
    "could indicate a medical issue, advise seeing a clinician rather than "
    "diagnosing. Do not invent data that is not in the summary.\n\n"
    "TRACEABILITY (important): every suggestion MUST show which part of the "
    "analysis it came from. End each suggestion with an italic line of the form "
    "`_Based on: <section> → <metric> = <value>_`, naming the summary section "
    "(e.g. sleep, activity, heart, body, cycle, interactions) and the specific "
    "statistic(s) that justify it. If a suggestion rests on more than one "
    "figure, cite each. If the supporting data is thin (small n, weak "
    "correlation), say so in that line.")

# (title, prompt builder) for the three focused calls.
def _prompts(summary: dict):
    sex = summary.get("_meta", {}).get("biological_sex", "")
    cycle_hint = (" The user tracks menstrual cycles; account for cycle-phase "
                  "effects where the data supports it." if summary.get("cycle") else "")
    blob = json.dumps(summary, indent=1, default=str)
    return [
        ("Sleep suggestions",
         f"Here is my de-identified health analysis summary:\n{blob}\n\n"
         "Focus on the sleep data (month-to-month trends, efficiency, bedtime "
         "consistency) and its interactions with exercise and other metrics. "
         "How can I sleep better? Give me 4-6 prioritized, specific "
         "suggestions with expected impact. End each suggestion with its "
         "`_Based on: <section> → <metric> = <value>_` evidence line."
         f"{cycle_hint}"),
        ("Exercise plan",
         f"Here is my de-identified health analysis summary:\n{blob}\n\n"
         "Focus on my activity and workout data (types, volumes, times of "
         "day, month-to-month trends). Design: (a) a concrete plan for NEXT "
         "WEEK (day-by-day), (b) goals for the NEXT MONTH, and (c) a "
         "realistic trajectory for the NEXT YEAR. For each goal or "
         "recommendation, add its `_Based on: <section> → <metric> = <value>_` "
         f"evidence line so I can see what in my data drives it.{cycle_hint}"),
        ("Integrated insights",
         f"Here is my de-identified health analysis summary:\n{blob}\n\n"
         "Look at the 'interactions' section: correlations between exercise, "
         "sleep, heart metrics, body metrics and (if present) menstrual "
         "cycle. What are the 3 highest-impact habit changes suggested by "
         "how my metrics interact? For each, end with an "
         "`_Based on: interactions → <correlation/finding> (r=..., n=...)_` "
         "line citing the exact statistic, and note explicitly where "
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
