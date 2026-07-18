# Apple Health data analysis

Turn your iPhone Health app export into a **de-identified, interactive local
dashboard** — and, optionally, **AI-generated suggestions** for sleeping
better, exercising smarter, and understanding how your metrics interact.

```
export.zip ──► Step 1: de-identify ──► Step 2: analyze ──► Step 3 (optional): LLM suggestions
              (PII removed locally)    dashboard.html      report.html / report.md
```

Privacy model: everything runs on your computer. Your **raw export never
leaves your machine**. Step 3 sends only aggregated, de-identified statistics
(monthly averages, correlations — never raw records, names, or locations) to
the LLM you choose, and only if you opt in. Choose the Ollama provider and
even that stays on your laptop.

---

## 1. Setup

Requires Python 3.9+.

```bash
pip install -r requirements.txt        # pandas, numpy, requests
pip install scrubadub                  # optional: stronger PII scrubbing (recommended)
```

`scrubadub` adds NLP-based detection of person names/emails/phones in
free-text metadata fields. Without it, a built-in regex fallback still removes
emails, phone numbers, SSNs, and URLs — the structured identifiers (device
names, clinical records, GPS routes, date of birth) are removed by explicit
rules either way.

## 2. Export your data from the iPhone Health app

1. Open the **Health** app on your iPhone.
2. Tap your **profile picture** (top right).
3. Scroll to the bottom and tap **Export All Health Data**, then **Export**.
   This takes a few minutes for years of data.
4. Share the resulting **export.zip** to your computer (AirDrop, iCloud
   Drive, email to yourself, or cable transfer).

You do not need to unzip it — the scripts accept `export.zip` directly (an
unzipped folder or a bare `export.xml` also works).

## 3. Run everything with one command

```bash
python run_skill.py --input export.zip                       # steps 1 + 2 only
python run_skill.py --input export.zip --provider anthropic  # + step 3 via Claude
python run_skill.py --input export.zip --provider ollama     # + step 3, fully local
```

Outputs land in `health_output/`:

| file | what it is |
|---|---|
| `deidentified/records.csv`, `workouts.csv`, `activity_summaries.csv`, `profile.json` | de-identified data (the only data later steps read) |
| `deidentified/deid_audit.json` | audit of what was removed/transformed |
| `analysis/dashboard.html` | **the dashboard — open in any browser** |
| `analysis/analysis_summary.json` | compact stats (input to step 3) |
| `analysis/report.md` + `report.html` | **the final suggestions report** (step 3 only) |

After step 1 succeeds you can delete the raw export; only the de-identified
files are used from then on.

### Or run the steps individually

```bash
python step1_deidentify.py --input export.zip --output deidentified/
python step2_analyze.py    --input deidentified/ --output analysis/
python step3_suggest.py    --input analysis/ --output analysis/ --provider anthropic
```

## 4. What each step does

### Step 1 — extract & de-identify (`step1_deidentify.py`)

Removed (anything that can identify you): owner/device names in `sourceName`
and `device` (replaced with stable pseudonyms like `source-01` so per-device
analysis still works), clinical/FHIR records, GPS workout routes, ECG file
references, device serial numbers and sync IDs, time zones, exact date of
birth, and PII found in free-text metadata (emails, phones, SSNs, URLs;
names too when `scrubadub` is installed).

Kept (useful demographics + measurements): biological sex, **birth year**
(age), blood type, skin type, and every health measurement with its
timestamps. The XML is stream-parsed, so multi-GB exports work in constant
memory. Every removal is counted in `deid_audit.json`.

### Step 2 — analysis & dashboard (`step2_analyze.py`)

Requires at least **90 days** of data span (about 3 months) so trends and
correlations are meaningful; it exits with a clear message otherwise
(`--min-days` overrides the threshold, e.g. for experimentation).

The dashboard deliberately skips the day-by-day step and calorie charts you
already get in the Health app, and focuses on what it doesn't show: trends
across metrics and how your behaviours interact. Sections appear only when you
have the data: **Activity** (steps, distance, energy, exercise minutes, flights,
shown as one over-time trend), **Heart** (resting HR, HRV, walking HR, VO2max),
**Sleep** (efficiency, bedtime consistency, weekday vs weekend patterns), **Body
& vitals** (weight, BMI, body fat, body/basal/wrist temperature, respiratory
rate, blood oxygen), and — when cycle data exists — **Menstrual cycle**
(cycle/period lengths, irregularity flags, basal temperature by cycle day,
averages by phase).

The **How your metrics interact** section is the core — the part the Health app
lacks. It ranks what's linked to your sleep and to next-day recovery
(a bar per habit, longer = stronger, colour = helps or hurts), and shows
dose-response bars such as sleep grouped by how much or when you exercised, and
next-day HRV grouped by how long you slept. Everything is read by bar length in
plain language; links are only reported with ≥ 10 paired days and n is always
shown. Sleep is handled carefully: overlapping iPhone + Watch records are
interval-merged (no double counting), and nights are bucketed noon-to-noon so
post-midnight bedtimes count toward the right night.

Each chart carries a short plain-language caption explaining what it shows and
how to read it, and the Overview opens with at-a-glance highlights — your top
workouts by time and a compact summary of sleep, activity, and heart habits.
Metrics on different scales are shown indexed to a common baseline on one axis,
so trends stay readable across long tracking periods.

Charts use plotly.js loaded from its CDN, so the first view of
`dashboard.html` needs an internet connection — your data itself stays inside
the file.

### Step 3 — LLM suggestions (`step3_suggest.py`, optional)

Makes **3 focused LLM calls** using only `analysis_summary.json`:
sleep improvement, a week/month/year exercise plan, and integrated
cross-metric insights. Output is a combined report (`report.md` /
`report.html`) with a medical disclaimer. Every suggestion ends with a
`Based on:` line naming the section and statistic it draws from, so each piece
of advice traces back to the analysis it came from.

#### Providing your API key

Set the environment variable for your provider (preferred — keys never end up
in shell history), or pass `--api-key`:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."   # provider: anthropic
export OPENAI_API_KEY="sk-..."          # provider: openai
export GEMINI_API_KEY="..."             # provider: gemini
export LLM_API_KEY="..."                # provider: openai-compatible
```

| provider | works with | key needed |
|---|---|---|
| `anthropic` | Claude models (default `claude-sonnet-5`) | `ANTHROPIC_API_KEY` |
| `openai` | GPT models (default `gpt-5.5`) | `OPENAI_API_KEY` |
| `gemini` | Google Gemini models (default `gemini-3.5-flash`) | `GEMINI_API_KEY` |
| `openai-compatible` | any `/v1/chat/completions` server: OpenRouter, Groq, Together, vLLM, LM Studio… (`--base-url` required) | `LLM_API_KEY` |
| `ollama` | local open-source models (default `qwen3:8b`) | none — free & private |

```bash
# examples
python step3_suggest.py --input analysis/ --provider anthropic --model claude-sonnet-5
python step3_suggest.py --input analysis/ --provider openai --model gpt-5.5
python step3_suggest.py --input analysis/ --provider gemini --model gemini-3.5-flash
python step3_suggest.py --input analysis/ --provider openai-compatible \
    --base-url https://openrouter.ai/api/v1 --model meta-llama/llama-3.3-70b-instruct
python step3_suggest.py --input analysis/ --provider ollama --model qwen3:8b
```

#### Estimated calls & cost

3 calls, roughly 15–40k input + ~4.5k output tokens total (larger for exports
with many years of data; your exact number is printed by `--estimate-only`
before anything is sent):

```bash
python step3_suggest.py --input analysis/ --provider anthropic --estimate-only
```

Approximate cost per full run at mid-2026 list prices
([Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing),
[OpenAI pricing](https://developers.openai.com/api/docs/pricing)):

| model | $/1M in / out | ≈ cost per run |
|---|---|---|
| Claude Sonnet 5 | $3 / $15 | ~$0.13 |
| Claude Haiku 4.5 | $1 / $5 | **~$0.04** |
| GPT-5.5 | $5 / $30 | ~$0.15 |
| GPT-4.1 mini | $0.40 / $1.60 | **~$0.02** |
| Gemini 3.5 Flash | $1.50 / $9 | ~$0.05 |
| Ollama (local) | – | **free** |

#### No API key? Use a free local open-source model

1. Install [Ollama](https://ollama.com/download) (macOS/Windows/Linux).
2. Pull a model and make sure the app is running:

   ```bash
   ollama pull qwen3:8b        # best all-round 8B model; ~5 GB, runs on 16 GB RAM
   ```

3. Run step 3 with `--provider ollama --model qwen3:8b`. No key, no data
   leaves your machine.

Model guidance (2026): `qwen3:8b` is the recommended default for a typical
16 GB laptop — strong reasoning at ~5 GB on disk. If you have ≥16 GB of
GPU/unified memory, `gpt-oss:20b` scores notably higher on health and
reasoning benchmarks and is the better pick. On a big workstation,
`llama3.3:70b` or `qwen3:30b` give the highest-quality suggestions. Anything
served by LM Studio/vLLM also works via `--provider openai-compatible
--base-url http://localhost:1234/v1`.

## 5. Try it on the included examples

Two synthetic users generated to look like real Health-app exports, packed
with edge cases (overlapping iPhone+Watch data, data gaps, outliers, unicode
names, embedded PII, a DST transition, irregular cycles…):

```bash
python examples/generate_examples.py          # regenerates examples/male|female/export.xml
python run_skill.py --input examples/male   --workdir out_male   # 6 months, male
python run_skill.py --input examples/female --workdir out_female # 8 months, female + cycle data
```

## 6. Tests

One file, standard library runner, covers all steps and their edge cases
(malformed XML, empty exports, missing profile, <90-day rejection, boundary
at exactly 90 days, source dedup, interval merging, phone-only sleep,
irregular cycles, provider misconfiguration, a mock LLM server round-trip…):

```bash
python tests.py -v
```

## 7. Repository layout

```
apple-health-insights/
├── readme.md                  ← you are here
├── .gitignore
├── requirements.txt
├── run_skill.py               # one-command pipeline (steps 1→2→optional 3)
├── step1_deidentify.py        # step 1: extract + de-identify
├── step2_analyze.py           # step 2: analysis + dashboard.html
├── step3_suggest.py           # step 3: multi-provider LLM suggestions
├── tests.py                   # full test suite (python tests.py -v)
└── examples/
    ├── generate_examples.py   # builds both synthetic exports
    ├── male/export.xml        # 6-month male example
    └── female/export.xml      # 8-month female example (cycle tracking)
```

## 8. Troubleshooting

`ERROR: could not parse export XML` — the export is corrupted; re-export from
the Health app. · `spans only N days` — you need ≥90 days of data (or pass
`--min-days`). · Blank dashboard charts — you opened it without internet the
first time; reconnect and reload (plotly.js comes from a CDN). · `could not
reach the LLM API. Is Ollama running?` — start Ollama (`ollama serve`) and
pull the model first. · `LLM API returned 401: incorrect_hostname` — your
OpenAI key is region-scoped; point it at the regional host, e.g.
`--provider openai --base-url https://us.api.openai.com/v1`. · Charts/report
look wrong for your data? Check `deid_audit.json` and `analysis_summary.json`
to see exactly what was parsed.

---

*This tool provides informational analysis only and is not medical advice.
Discuss significant changes or concerning patterns with a healthcare
professional.*
