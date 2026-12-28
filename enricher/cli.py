"""Command line. One failing domain never stops the run."""
import argparse
import asyncio
import json
import logging
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

from enricher.config import Settings, load_settings
from enricher.fetch import Fetcher
from enricher.graph import Deps, enrich_domain, finish
from enricher.llm import LLMClient
from enricher.metrics import append_jsonl, run_row, stamp
from enricher.models import CompanyRecord
from enricher.rules import current_version, load_version
from enricher.search import FounderSearch

DOMAIN = re.compile(r"(?=.{4,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{1,}")


def parse_domains(raw: list[str]) -> list[str]:
    domains: list[str] = []
    for item in raw:
        item = item.strip().lower()
        if not item or item.startswith("#"):
            continue
        host = urlsplit(item if "//" in item else f"//{item}").hostname or ""
        host = host.removeprefix("www.").rstrip(".")
        if not DOMAIN.fullmatch(host):
            print(f"Skipping, not a domain: {item}", file=sys.stderr)
        elif host not in domains:
            domains.append(host)
    return domains


def write_output(records: list[CompanyRecord], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.name + ".tmp")
    temp.write_text(json.dumps([r.model_dump() for r in records], indent=2, ensure_ascii=False),
                    encoding="utf-8")
    temp.replace(out)


async def run(domains: list[str], out: Path, deps: Deps) -> list[CompanyRecord]:
    records: list[CompanyRecord] = []
    for domain in domains:
        print(f"Enriching {domain} ...", flush=True)
        record = CompanyRecord(domain=domain, status="failed")
        try:
            record = await asyncio.wait_for(enrich_domain(domain, deps, record),
                                            deps.settings.domain_timeout)
        except Exception as exc:  # includes the per-domain timeout
            reason = "timeout" if isinstance(exc, asyncio.TimeoutError) else "crash"
            record.errors.append(f"{reason}: {type(exc).__name__}: {exc}"[:300])
            finish(record, reason, started=0.0)
            record.stats.seconds = deps.settings.domain_timeout if reason == "timeout" else 0.0
        records.append(record)
        write_output(records, out)
        if deps.settings.metrics_dir:
            append_jsonl(deps.settings.metrics_dir / "runs.jsonl",
                         stamp(run_row(record), deps.settings.model))
    return records


def print_table(records: list[CompanyRecord]) -> None:
    row = "{:<28}{:<9}{:>11}{:>7}{:>9}{:>10}"
    print(row.format("domain", "status", "confidence", "pages", "tokens", "cost $"))
    for r in records:
        print(row.format(r.domain[:27], r.status, f"{r.confidence:.2f}", len(r.pages),
                         r.usage.input_tokens + r.usage.output_tokens, f"{r.usage.cost_usd:.5f}"))


def make_llm(settings: Settings) -> LLMClient:
    return LLMClient(api_key=settings.groq_api_key, model=settings.model, retries=settings.retries,
                     max_request_tokens=settings.max_request_tokens)


async def _run_live(domains: list[str], out: Path, settings: Settings) -> list[CompanyRecord]:
    search = None
    if settings.tavily_api_key:
        from tavily import AsyncTavilyClient

        search = FounderSearch(AsyncTavilyClient(api_key=settings.tavily_api_key),
                               settings.max_searches)
    else:
        print("TAVILY_API_KEY not set: founder and LinkedIn search is off.")
    version = current_version()
    async with Fetcher(settings.page_timeout, settings.retries) as fetcher:
        deps = Deps(fetcher=fetcher, llm=make_llm(settings), search=search,
                    rules=load_version(version).rules, settings=settings, agent_version=version)
        return await run(domains, out, deps)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enricher", description="Enrich company domains.")
    parser.add_argument("domains", nargs="*", help="e.g. postman.com supabase.com")
    parser.add_argument("--file", type=Path, help="text file with one domain per line")
    parser.add_argument("--out", type=Path, default=Path("output.json"))
    parser.add_argument("--verbose", action="store_true", help="print each step")
    args = parser.parse_args(argv)
    if args.verbose:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("  %(message)s"))
        logging.getLogger("enricher").addHandler(handler)
        logging.getLogger("enricher").setLevel(logging.INFO)
    raw = list(args.domains)
    if args.file:
        try:
            raw += args.file.read_text(encoding="utf-8-sig").splitlines()
        except OSError as exc:
            print(f"Cannot read {args.file}: {exc}", file=sys.stderr)
            return 2
    domains = parse_domains(raw)
    if not domains:
        print("No valid domains given.", file=sys.stderr)
        return 2
    settings = load_settings()
    if not settings.groq_api_key:
        print("GROQ_API_KEY is missing. Copy .env.example to .env and add your key.",
              file=sys.stderr)
        return 2
    records = asyncio.run(_run_live(domains, args.out, settings))
    print_table(records)
    print(f"Wrote {args.out}")
    return 0
