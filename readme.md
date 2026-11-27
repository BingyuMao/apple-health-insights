# Apple Health data analysis

[![Tests](https://github.com/BingyuMao/apple-health-insights/actions/workflows/tests.yml/badge.svg)](https://github.com/BingyuMao/apple-health-insights/actions/workflows/tests.yml)

Turn your iPhone Health app export into an **interactive local dashboard**
(identifiers are removed first) — and, optionally, **AI-generated suggestions**
for sleeping better, exercising smarter, and understanding how your metrics
interact.

```
export.zip ──► Step 1: de-identify ──► Step 2: clean + analyze ──► Step 3 (optional): LLM suggestions
              (PII removed locally)    dashboard.html               report.html / report.md
```

Privacy model: everything runs on your computer. Your **raw export never
leaves your machine**. Step 3 is optional; if you pick a remote provider it
sends only an aggregated summary (monthly averages, correlations, workout
totals, plus your sex and an age band) — not raw records, exact dates, names,
locations or file paths. `--dry-run` shows the exact text first, and the Ollama
provider keeps even that on your laptop. See
[What this does and does not protect](#what-this-does-and-does-not-protect).

---

## 1. Setup

Requires Python 3.9+ and pandas 1.5+. The test suite passes on Python 3.9 with
pandas 1.5.3 and with pandas 2.2.3, and on Python 3.12 with pandas 3.0.

```bash
pip install -r requirements.txt        # pandas, numpy, requests
pip install scrubadub                  # optional extra check on the few metadata values kept
```

Free-text metadata is dropped rather than scrubbed: only a short allow-list of
harmless keys survives step 1. `scrubadub` is an optional second check on those
few values (emails, phones, URLs); it does not detect person names, and nothing
here relies on it for that. Without it, a built-in fallback does the same job.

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
| `deidentified/records.csv`, `workouts.csv`, `profile.json` | your data with identifiers removed (the only data steps 2 and 3 read) |
| `deidentified/activity_summaries.csv` | Apple's daily activity-ring summaries, identifiers removed; kept for your own use, not read by the analysis |
| `deidentified/deid_audit.json` | audit of what was removed/transformed |
| `analysis/dashboard.html` | **the dashboard — open in any browser** |
| `analysis/data_quality.json` | what the cleaning layer changed (also shown on the dashboard) |
| `analysis/analysis_summary.json` | compact stats (input to step 3) |
| `analysis/report.md` + `report.html` | **the final suggestions report** (step 3 only) |

After step 1 succeeds you can delete the raw export; only the identifier-free
files are used from then on (they are still your personal health data — see
below).

### Or run the steps individually

```bash
python step1_deidentify.py --input export.zip --output deidentified/
python step2_analyze.py    --input deidentified/ --output analysis/
python step3_suggest.py    --input analysis/ --output analysis/ --provider anthropic
```

## 4. What each step does

### Step 1 — extract & de-identify (`step1_deidentify.py`)

"De-identify" here means: remove or replace direct identifiers and reduce the
quasi-identifiers that are kept. It does **not** mean anonymous (see the next
section).

**Removed:** owner/device names in `sourceName` and `device` (sources become
stable pseudonyms like `source-01`, so per-device analysis still works),
clinical/FHIR records, GPS workout routes, ECG file references, device serial
numbers and sync IDs, time-zone names, exact date of birth, blood type and skin
type (neither is used by any analysis), and all free-text metadata — only an
allow-list of a few harmless keys survives, and only with short number/token-like
values.

**Transformed:** UTC offsets are stored *relative to your export's own offset*
(`-0800` at home becomes `+0000`, a summer `-0700` becomes `+0100`), so your
absolute UTC offset is not revealed while durations and daylight-saving nights
still come out right. The *pattern* of clock changes (whether and when they
happen) can still hint at a broad region; `--date-shift` hides when. Date of birth becomes the birth year plus your exact age
at export.

**Kept:** biological sex, birth year, and every health measurement with its
timestamps. Every removal is counted in `deid_audit.json`. The XML is
stream-parsed, so memory stays flat (about 20 MB whatever the size of the
export), and a zipped export is streamed too rather than unpacked into memory.

**Optional `--date-shift`:** moves every date back by a secret whole number of
weeks (1–10 years). Weekday and time of day are preserved, so the sleep,
time-of-day and weekday analyses still work; calendar dates, seasons and
holidays do not line up with reality. The shift amount is never stored.

```bash
python run_skill.py --input export.zip --date-shift
```

#### What this does and does not protect

| It protects against | It does not protect against |
|---|---|
| A tool, log or chat transcript seeing your name, device names, serial numbers, clinical records, GPS routes, or free-text notes | Someone who already knows facts about you (when you run, when you sleep, your age and sex) matching them to the records |
| Revealing your absolute time zone through UTC offsets | Re-identification from the *pattern* itself: a long record of heart rate, steps and workouts is distinctive, and research has re-identified people from activity data with names removed |
| Sending identifying details to an LLM (step 3 sends a much smaller summary than these files) | Treating the files as publishable: **keep `deidentified/` and `analysis/` private** |

So the output is *de-identified, not anonymous*: it is still your personal
health data, just without the labels that point straight at you. Anything you
intend to share should be synthetic (like `examples/`) or at least produced with
`--date-shift` and given only to people you trust. This is not HIPAA Safe Harbor
or expert determination, and nothing here is legal advice.

### Step 2 — clean, analyze & dashboard (`step2_analyze.py`, `clean_data.py`)

Requires at least **90 days** of data span (about 3 months), with data on at
least half of that many distinct days, so trends and correlations are
meaningful; it exits with a clear message otherwise (`--min-days` overrides the
threshold, e.g. for experimentation).

**Cleaning comes first.** Step 1 only removes identifiers; it copies values
through exactly as Apple exported them. Apple exports in your own units, from
every device and app you use, so before any analysis `clean_data.py`:

- **converts units per record** (lb → kg, mi → km, °F → °C, kJ → kcal, and
  fractions like SpO2 0.97 → 97 %), for the dashboard and for workouts;
- **removes impossible readings** (a resting heart rate of 0, a 700 kg weight)
  using deliberately wide ranges meant to catch sensor glitches and typos, not
  to judge anyone's health (see `RECORD_RANGES` in `clean_data.py`);
- **removes exact duplicate records** and **merges the same workout logged by two
  sources** (for example Watch plus a third-party app), keeping the more
  complete one;
- **de-duplicates devices per hour**: when an iPhone and a Watch both count steps
  in the same hour only the larger counts, while hours covered by one device
  still count;
- **uses real elapsed time**: timestamps keep their UTC offset for durations, so a
  daylight-saving night is its true length, while days are still bucketed by the
  local clock;
- **treats days without exercise as zero, not missing**: Apple writes exercise
  minutes and flights only while they happen, so a missing day on which the Watch
  was clearly worn (heart-rate data present, and only from the first day that
  metric was ever recorded) is a zero day. Otherwise averages over active days
  alone are badly inflated;
- **excludes partial and not-worn days from totals**: the first and last day of
  an export, days beyond a possible total, and days with under 5 % of your
  median movement (the device was not carried, which is not the same as a
  genuine zero-activity day);
- **treats sleep carefully**: naps are kept out of the night's duration and
  bedtime, and time marked Awake is subtracted. **Sleep efficiency** (asleep ÷
  time in bed) is only reported for nights with an actual iPhone "in bed"
  record; Apple Watch data alone has none, and treating the sleep period as
  time in bed (which ignores lying awake before sleep) made Watch-only nights
  read about 98 %. Watch nights are reported separately as **sleep continuity**
  (asleep ÷ the span from first sleep to last waking), which reads higher and
  is labelled as a different measure. Nights with only phone "in bed" data get
  an estimated duration, and **those guessed nights are left out of every sleep
  statistic** whenever at least 30 nights have measured sleep: on a real export
  every night before the Watch was a guess (about 6.3 h) and every night after
  was measured (about 7.8 h), which made sleep appear to jump when the Watch
  arrived and made anything on Watch-era days (workouts!) appear to add an hour
  of sleep. (With fewer than 30 measured nights all nights are used, and the
  dashboard says so.) "Weekend nights" are
  Friday and Saturday (the nights before a day off).

Everything it changed is counted in `data_quality.json` and listed in the
dashboard's **Data quality** section, so nothing is cleaned silently.

The dashboard focuses on trends across metrics and how your behaviours interact,
rather than single-day counts. Sections appear only when you have the data: **Activity** (steps, distance, energy, exercise minutes, flights,
shown as one over-time trend), **Heart** (resting HR, HRV, walking HR, VO2max),
**Sleep** (efficiency or continuity, bedtime consistency, weeknights vs weekend nights), **Body
& vitals** (weight, BMI, body fat, body/basal/wrist temperature, respiratory
rate, blood oxygen), and — when cycle data exists — **Menstrual cycle**
(cycle/period lengths, irregularity flags, basal temperature by cycle day,
averages by phase).

The **How your metrics interact** section is the analytical core. It shows
what's linked to your sleep and to next-day recovery (a bar per habit, longer =
stronger) and dose-response bars such as sleep grouped by how much or when you
exercised. Because dozens of comparisons are possible, **each one is tested
against chance and only those that clear the bar are called patterns**; the
rest are drawn grey and described as "not clear":

- a minimum sample (30 paired days for day-level links, 10 nights per group);
- a permutation p-value and a 95 % confidence interval on every bar;
- **block permutations**: consecutive days resemble each other (HRV, resting
  heart rate and steps drift slowly), and a test that shuffles single days
  mistakes that for patterns far too often, so the tests shuffle blocks of
  two weeks and the confidence intervals use an effective sample size reduced
  for autocorrelation;
- **false-discovery control** (Benjamini–Hochberg, q < 0.05) across *all*
  comparisons together, so looking at many things cannot manufacture findings;
- day-of-week effects are removed first from every comparison, both the
  correlations and the group means, so weekends cannot masquerade as a link;
- cycle phases are labelled as calendar *estimates*, not confirmed ovulation, and
  periods that were clearly not logged are not turned into very long cycles.

Measured on simulated pure noise (300 days, none of the series related to any
other, 100 runs per setting), the dashboard calls something a pattern in 7 % of
runs when days are independent, 9 % at a day-to-day autocorrelation of 0.3 and
5 % at 0.6; the older day-shuffling version did so in about a third of runs at
an autocorrelation of 0.6. A real effect of moderate size is still found most of
the time. These are still associations in one person's data, and with several
years of data even small differences are statistically clear, so read the size
of each bar, not just its colour. Sleep is handled carefully: overlapping
iPhone + Watch records are interval-merged, and nights are bucketed noon-to-noon
so post-midnight bedtimes count toward the right night. The method and
thresholds are in `stats_helpers.py`.

Each chart carries a short plain-language caption explaining what it shows and
how to read it, and the Overview opens with at-a-glance highlights — your top
workouts by time and a compact summary of sleep, activity, and heart habits.
Metrics on different scales are shown indexed to the average of their first
three months (=100) on one axis, so trends stay readable across long tracking
periods.

Charts use plotly.js loaded from its CDN, pinned to one version and checked with
a subresource-integrity hash (the browser refuses to run it if the CDN ever
served anything else). The first view of `dashboard.html` therefore needs an
internet connection — your data itself stays inside the file.

Step 2 reads the cleaned data in chunks; peak memory is roughly 0.5 GB per
million records (about 1.2 GB for an export with 2.7 million records).

### Step 3 — LLM suggestions (`step3_suggest.py`, optional)

Makes **3 focused LLM calls** using only `analysis_summary.json`, trimmed
further before sending (`llm_payload` in `step3_suggest.py`): sleep
improvement, a week/month/year exercise plan, and integrated cross-metric
insights.

**What is sent to a remote provider:** monthly averages, correlation figures
and workout totals; the first and last *month* of data; your sex and an age
band (e.g. "adult 18–64"). **What is not:** raw records, exact dates, birth
year, blood type, export date, device or source names, locations, or any file
path. To see the exact text before anything leaves your machine:

```bash
python step3_suggest.py --input analysis/ --output analysis/ --dry-run
python run_skill.py --input export.zip --dry-run     # steps 1-2, then the preview
```

This writes `llm_request_preview.md` and sends nothing (no key needed). Output
is a combined report (`report.md` /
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
| `anthropic` | Claude models (default `claude-sonnet-5-5`) | `ANTHROPIC_API_KEY` |
| `openai` | GPT models (default `gpt-5.5`) | `OPENAI_API_KEY` |
| `gemini` | Google Gemini models (default `gemini-3.5-flash`) | `GEMINI_API_KEY` |
| `openai-compatible` | any `/v1/chat/completions` server: OpenRouter, Groq, Together, vLLM, LM Studio… (`--base-url` required) | `LLM_API_KEY` |
| `ollama` | local open-source models (default `qwen3:8b`) | none — free & private |

```bash
# examples
python step3_suggest.py --input analysis/ --provider anthropic --model claude-sonnet-5-5
python step3_suggest.py --input analysis/ --provider openai --model gpt-5.5
python step3_suggest.py --input analysis/ --provider gemini --model gemini-3.5-flash
python step3_suggest.py --input analysis/ --provider openai-compatible \
    --base-url https://openrouter.ai/api/v1 --model meta-llama/llama-3.3-70b-instruct
python step3_suggest.py --input analysis/ --provider ollama --model qwen3:8b
```

#### Estimated calls & cost

3 calls. The size depends on how much history you have: about 8k input tokens
in total for a 6-month export and about 37k for 7+ years, plus up to ~7.5k output
tokens. Your exact figure, measured from the text that would be sent, is printed
by `--estimate-only` before anything is sent:

```bash
python step3_suggest.py --input analysis/ --provider anthropic --estimate-only
```

Approximate cost per full run for the 7-year case (the 6-month case is lower;
Claude prices were checked against Anthropic's list in November 2026, the rows
marked * were **not** re-verified, so check the provider's pricing page):

| model | $/1M in / out | ≈ cost per run |
|---|---|---|
| Claude Sonnet 5.5 (default) | $2 / $10 | ~$0.15 |
| Claude Haiku 5.5 | $0.10 / $0.50 (prompts up to 100k tokens) | **~$0.01** |
| GPT-5.5 * | $5 / $30 | ~$0.41 |
| GPT-4.1 mini * | $0.40 / $1.60 | ~$0.03 |
| Gemini 3.5 Flash * | $1.50 / $9 | ~$0.12 |
| Ollama (local) | – | **free** |

#### When a model's answer is cut off, empty or fails

- The output budget is 8,000 tokens per call. If a model reports that an answer
  was cut off, or returns no visible text (reasoning models can spend the whole
  budget thinking), the call is retried with a doubled budget, up to twice
  (8,000, then 16,000, then 32,000); a section that is still cut off is marked as
  such in the report.
- Rate limits and transient errors (429, 5xx, timeouts) are retried with backoff.
- Each finished section is saved to `report.partial.md` immediately, so a failure
  on the third call does not throw away the first two.
- OpenAI's reasoning models (`gpt-5*`, `o*`) and its classic models (`gpt-4*`)
  take different parameters; the right ones are sent for each.
- After the report is written, the figures quoted in its "Based on" lines are
  checked against the analysis summary (named statistics such as `avg_sleep_h`,
  a quoted percentage matching a stored fraction, and `r` with `n` as a pair),
  and the report says how many matched. That catches misquoted numbers, not
  faulty reasoning.

#### No API key? Use a free local open-source model

1. Install [Ollama](https://ollama.com/download) (macOS/Windows/Linux).
2. Pull a model and make sure the app is running:

   ```bash
   ollama pull qwen3:8b        # best all-round 8B model; ~5 GB, runs on 16 GB RAM
   ```

3. Run step 3 with `--provider ollama --model qwen3:8b`. No key, no data
   leaves your machine.

   The prompt is large (see above), far bigger than Ollama's default context
   window, and an over-long prompt is silently truncated. The tool therefore
   asks Ollama for a context window sized to the prompt (override with
   `OLLAMA_NUM_CTX=...`). A bigger window needs more RAM and is slower; for
   exports with many years of data a remote provider may be more practical.

Model guidance: `qwen3:8b` is a reasonable default for a typical 16 GB laptop
(~5 GB on disk). Larger models generally give better suggestions but need more
memory, and this prompt benefits from a long context window, so model size and
context length together decide whether a run is practical on your machine.
Anything served by LM Studio/vLLM also works via `--provider openai-compatible
--base-url http://localhost:1234/v1`. Whatever you use, the output is an
AI-generated suggestion built on association-level statistics, not advice.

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
at exactly 90 days, source dedup, interval merging, phone-only sleep, unit
conversion, outliers, duplicate workouts, daylight-saving nights, naps,
partial and not-worn days, irregular cycles, provider misconfiguration, a mock LLM server round-trip…):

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
├── step1_deidentify.py        # step 1: extract + remove identifiers
├── clean_data.py              # step 2a: unit/outlier/duplicate/time/sleep cleaning
├── stats_helpers.py           # significance tests, intervals, false-discovery control
├── step2_analyze.py           # step 2: analysis + dashboard.html
├── step3_suggest.py           # step 3: multi-provider LLM suggestions
├── tests.py                   # full test suite (python tests.py -v)
└── examples/
    ├── generate_examples.py   # builds both synthetic exports
    ├── male/export.xml        # 6-month male example
    └── female/export.xml      # 8-month female example (cycle tracking)
```

## 8. Troubleshooting

- **`ERROR: could not parse export XML`** — the export is corrupted; re-export
  from the Health app.
- **`spans only N days`** — you need ≥90 days of data (or pass `--min-days`).
- **Blank dashboard charts** — you opened it without internet the first time;
  reconnect and reload (plotly.js comes from a CDN). The script is integrity-
  checked, so a browser or network that rewrites it will also block the charts.
- **`could not reach the LLM API. Is Ollama running?`** — start Ollama
  (`ollama serve`) and pull the model first.
- **`LLM API returned 401: incorrect_hostname`** — your OpenAI key is
  region-scoped; point it at the regional host, e.g.
  `--provider openai --base-url https://us.api.openai.com/v1`.
- **Charts/report look wrong for your data?** — check `deid_audit.json`,
  `data_quality.json` and `analysis_summary.json` to see exactly what was parsed.

---

*This tool provides informational analysis only and is not medical advice.
Discuss significant changes or concerning patterns with a healthcare
professional.*

## License

[MIT](LICENSE) © Bingyu Mao. The example exports and dashboards in `examples/` are
synthetic: they contain no real health data.
