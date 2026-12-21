"""Typer entry point and Rich terminal views."""

import asyncio
import json
import sys
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .batch import inputs, run_batch
from .config import Settings
from .schemas import CompanyResult
from .storage import Store, output_lock

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)
console = Console(highlight=False)


def expand(args: list[str]) -> list[str]:
    """Click options have fixed arity. Expand consecutive values into repeated options."""
    result = []
    multi = False
    for arg in args:
        if arg.startswith("-"):
            multi = False
        if multi and result[-1] != "--domains":
            result.append("--domains")
        result.append(arg)
        multi = arg == "--domains" or multi
    return result


def price(value: float | None) -> str:
    return f"${value:.6f}" if value is not None else "n/a"


def show(results: list[CompanyResult]) -> None:
    table = Table(title="LeadIntel AI  /  Domain summary", expand=True)
    for col in ["Domain", "Status", "Pages", "Score", "Tokens", "Cost", "Time"]:
        table.add_column(col, justify="left" if col in ("Domain", "Status") else "right")
    for r in results:
        m = r.execution_metrics
        table.add_row(
            Text(r.domain),
            r.status,
            str(m.pages_scraped),
            f"{r.confidence_score:.2f}",
            str(m.total_tokens),
            price(m.estimated_total_cost_usd),
            f"{m.execution_time_seconds:.1f}s",
        )
        for error in r.errors:
            console.print(Text(f"{r.domain} - {error}", style="red"))
    console.print(table)


@app.command()
def run(
    domains: Annotated[
        list[str] | None, typer.Option("--domains", help="One or more public domains")
    ] = None,
    input_file: Annotated[Path | None, typer.Option("--input", help="JSON list of domains")] = None,
    debug: bool = False,
    no_search: Annotated[bool, typer.Option("--no-search")] = False,
    headed: bool = False,
    crawl_only: bool = False,
    resume: bool = False,
):
    """Enrich public company websites and save evidence-backed JSON."""
    if input_file and domains:
        raise typer.BadParameter("Choose either --input or --domains")
    try:
        cfg = Settings()
        if headed:
            cfg.headless = False
        if no_search:
            cfg.enable_external_search = False
        if crawl_only:
            cfg.groq_api_key = None
        if domains is None:
            domains = json.loads(
                (input_file or Path("data/domains.json")).read_text(encoding="utf-8-sig")
            )
        if (
            not isinstance(domains, list)
            or not domains
            or not all(isinstance(d, str) for d in domains)
        ):
            raise typer.BadParameter("Expected a nonempty JSON array of strings")
        urls = inputs(domains)
        with output_lock(cfg.output_directory):
            execute(cfg, urls, resume, debug)
    except ValidationError as e:
        for err in e.errors(include_input=False, include_url=False):
            console.print(
                Text(f"Invalid setting or checkpoint {err['loc']} - {err['msg']}", style="red")
            )
        raise typer.Exit(2) from None
    except (OSError, json.JSONDecodeError, UnicodeError) as e:
        console.print(Text(f"File error - {e}", style="red"))
        raise typer.Exit(2) from None
    except KeyboardInterrupt:
        console.print("Interrupted. Use --resume to keep completed domains.")
        raise typer.Exit(130) from None


def execute(cfg: Settings, urls: dict[str, str | None], resume: bool, debug: bool) -> None:
    store = Store(cfg.output_directory, list(urls), resume)
    logger.remove()
    logger.add(
        "logs/leadintel.jsonl",
        level="DEBUG" if debug else cfg.log_level,
        serialize=True,
        rotation="5 MB",
        retention=3,
        diagnose=False,
        backtrace=False,
    )
    search = "enabled" if cfg.search_available else "disabled"
    model = cfg.groq_model if cfg.groq_api_key else "crawl-only (no LLM extraction)"
    console.print(
        Panel(
            Text(
                f"{len(urls)} domains  |  Chromium  |  Search {search}\nLLM  {model}  |  Resumed {store.resumed}"
            ),
            title="LeadIntel AI  /  Autonomous lead enrichment",
            border_style="cyan",
        )
    )
    order = {d: i for i, d in enumerate(urls, 1)}

    def progress(result: CompanyResult, message: str) -> None:
        m = result.execution_metrics
        line = f"[{order[result.domain]}/{len(urls)}] {result.domain}  {message}"
        logger.bind(index=order[result.domain], stage=message, pages=m.pages_scraped).info(
            "Pipeline event"
        )
        if debug:
            logger.debug(
                "Discovered {} | Attempts {} | Warnings {}",
                m.pages_discovered,
                m.pages_attempted,
                len(result.warnings),
            )
        console.print(Text(line, style="cyan" if message.startswith("Saved") else ""))
        if debug or message.startswith("Saved"):
            console.print(
                f"  {m.pages_scraped}/{m.pages_discovered} pages | {len(result.contact_emails)} contacts | {len(result.leadership)} leaders | {len(result.warnings)} warnings"
            )

    results = asyncio.run(run_batch(urls, cfg, store, progress))
    show(results)
    console.print(Text(f"Results  {store.output}    Report  {store.report_path}"))


def main() -> None:
    app(args=expand(sys.argv[1:]))
