# Mark-01: Lead Enrichment Agent

Give it a list of company domains. It returns verified, structured JSON for each one:
what the company does, who it is for, contact emails, leaders and their LinkedIn links.
One broken site never stops the run.

![The terminal-style dashboard showing results for four domains](docs/dashboard.png)

## Contents

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [Using it](#using-it)
- [Sample results](#sample-results)
- [How it works](#how-it-works)
- [Project layout](#project-layout)
- [Measuring and improving](#measuring-and-improving)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)
- [Known limits](#known-limits)

## What it does

- **Reads real websites** with a headless browser, so JavaScript pages work.
- **Checks the model's answers in code.** A person who is not on the page is dropped.
- **Goes back for what is missing.** It opens another page or searches, then stops at a
  fixed limit.
- **Never guesses contacts.** Emails and LinkedIn links are found by code.
- **Tracks cost** in requests, tokens and dollars for every company.

Built with Python, Playwright, BeautifulSoup, LangGraph, Pydantic, Groq
(`openai/gpt-oss-120b`) and Tavily.

## Quick start

You need Python 3.11 or newer, Git, and a [Groq API key](https://console.groq.com/keys).
A [Tavily API key](https://app.tavily.com) is optional.

### Windows (PowerShell)

```powershell
git clone https://github.com/Yuyutsu01/Mark-01.git
cd Mark-01
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium
copy .env.example .env
```

### macOS and Linux

```bash
git clone https://github.com/Yuyutsu01/Mark-01.git
cd Mark-01
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env
```

### Add your keys

Open `.env` and paste each key after its `=`:

```
GROQ_API_KEY=
TAVILY_API_KEY=
```

`GROQ_API_KEY` is required. `TAVILY_API_KEY` turns on founder and LinkedIn search.
Git ignores `.env`.

## Using it

### Command line

```bash
python -m enricher postman.com supabase.com vapi.ai --out output.json
```

| Option | Meaning |
|--------|---------|
| `--file domains.txt` | Read one domain per line |
| `--out PATH` | Where to write the JSON (default `output.json`) |
| `--verbose` | Print each step as it happens |

The output file is rewritten after every domain, so an interrupted run keeps its
results. Groq's free limits make longer runs pause between requests.

### Dashboard

```bash
python -m enricher.dashboard
```

Open http://127.0.0.1:8765 and type a command:

| Command | What it does |
|---------|--------------|
| `list` | Every company with its confidence |
| `show <domain>` | Overview, emails, leaders, pages and errors |
| `run <domain> ...` | Enrich live and stream each step |
| `stop` | Stop the current run |
| `metrics` | Run history and evaluation scores |
| `json <domain>`, `rules`, `log` | Raw record, rulebook, last run log |
| `theme`, `clear`, `help` | Green or amber, tidy up, list commands |

`run` uses your Groq and Tavily quota. Dashboard results are saved in `metrics/`, so
`output.json` is left alone. The server listens on your computer only and never sends
your keys to the page.

## Sample results

[output.json](output.json) is a real run on the three target companies.

| Domain | Status | Confidence | Emails | Leaders | Tokens |
|--------|--------|-----------:|-------:|---------|-------:|
| postman.com | ok | 1.00 | 2 | Abhinav Asthana, Ankit Sobti, Abhijit Kane | 3471 |
| supabase.com | ok | 0.96 | 5 | Tracy Lane, Paul Copplestone | 5621 |
| vapi.ai | ok | 0.84 | 1 | Jordan D., Nikhil Gupta | 3106 |

One leader from that file:

```json
{
  "name": "Ankit Sobti",
  "role": "co-founder",
  "linkedin_url": "https://www.linkedin.com/in/ankit-sobti",
  "found_via": "website",
  "linkedin_via": "search",
  "source_url": "https://www.postman.com/company/about-postman"
}
```

`found_via` and `linkedin_via` tell you whether a fact came from the company's own site
or from a web search. A missing value is `null` or an empty list, never a guess.

Runs differ a little, so your results may not match these exactly.

## How it works

```mermaid
flowchart TD
    read[Read homepage and 2 best links] --> extract[Extract facts: LLM]
    extract --> verify[Verify in code]
    verify --> gaps{Anything missing<br>and within limits?}
    gaps -->|no| save[Score and save]
    gaps -->|yes| choose[Choose next action: LLM]
    choose -->|stop| save
    choose --> act[Open page, search, or retry]
    act -->|new page or retry| extract
    act -->|search results| gaps
```

Only two steps use the model. Everything else is ordinary code.

### Checks on every person

1. The model must label them as company staff, not an investor or customer.
2. Their name and the quoted evidence must appear on a page that was read.
3. A role is kept only if it is written near their name.
4. A name that only signs a testimonial quote is dropped, whatever the model called it.

### Being a polite visitor

Pages blocked by the site or by `robots.txt` are recorded, not bypassed. There are no
stealth plugins and no CAPTCHA solving, and the agent does not open LinkedIn profiles.

### Limits per domain

| Limit | Value |
|-------|-------|
| Pages | 6 |
| Loop rounds | 3 |
| Model requests | 8 |
| Tokens | 30,000 (7,000 per request) |
| Page timeout | 20 seconds, 2 retries for timeouts, 429 and 5xx |
| Time | 5 minutes |

### Confidence score

| Evidence | Weight |
|----------|-------:|
| Overview | 0.20 |
| Target audience | 0.20 |
| At least one email | 0.20 |
| A leader with a role | 0.15 |
| A leader with a LinkedIn URL | 0.10 |
| Share of attempted pages that loaded | up to 0.15 |

The score measures how complete a record is, not how likely it is to be correct.

## Project layout

```
enricher/
  config.py      settings, limits, model prices
  models.py      data models
  fetch.py       browser, retries, block detection
  clean.py       HTML to short markdown, token budget
  harvest.py     emails and LinkedIn links
  discover.py    find and rank subpages
  llm.py         Groq client, prompts, cost
  verify.py      check people against page text
  search.py      Tavily lookup
  gaps.py        missing fields and stop rules
  graph.py       the LangGraph loop
  score.py       confidence and status
  cli.py         command line
  dashboard.py   local web server (page in dashboard.html)
  metrics.py     scores, logs, HTML report
  evals.py       run on labelled companies
  improve.py     self-improvement loop
  rules.py       versioned rulebooks
prompts/         one rulebook per version
gold/            labelled companies (to be written)
tests/           unit tests
```

## Measuring and improving

Every command-line and dashboard run adds a line per company to `metrics/runs.jsonl`.

Accuracy needs companies labelled by hand, which have **not been written yet**. Follow
[gold/README.md](gold/README.md), then:

```bash
python -m enricher.evals run --mode pipeline
python -m enricher.evals run --mode loop
python -m enricher.improve --rounds 2
```

The first two compare a single pass with the full loop, and build
`metrics/report.html`. The third lets the agent propose one change to its rulebook in
`prompts/`. It never changes code, labels or limits. A change is kept only if practice
F1 rises by 0.05 and hidden F1 and precision do not drop. To roll back, edit
`prompts/current.json`.

A full loop evaluation can use most of Groq's free daily request limit.

## Tests

```bash
pytest
```

No test calls Groq or Tavily. The browser tests use a local server.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `GROQ_API_KEY is missing` | Run from the project folder and check `.env` is saved |
| PowerShell blocks `Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| `Executable doesn't exist` from Playwright | Run `playwright install chromium` |
| `rate limit, retry after ...` in `errors` | You hit Groq's limit; wait, or use a paid key |
| Dashboard port already in use | `python -m enricher.dashboard --port 8800` |

## Known limits

- Results vary between runs. A real person is dropped if the model's quoted evidence
  does not match the page; `errors` says who and why.
- Accuracy has not been measured, and the loop has not been compared with a single pass.
- Vapi's website names no leaders. Its founders come from the "Leadership" list of its
  LinkedIn company page as the search shows it, so they are marked `search`, one name is
  abbreviated ("Jordan D.") and no profile link was found.
- Any company officer named on a page is listed, such as a General Counsel.
- Investor rejection relies on the model's labelling. The testimonial check only catches
  a name written straight after a closing quote.
- Search results can be out of date.
- LinkedIn links need a check by hand.
- Emails include every company address found, such as `legal@` or `abuse@`.
- Model prices in `config.py` are unconfirmed; check the Groq console.

## License

[MIT](LICENSE)
