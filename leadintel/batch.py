"""Resource lifetimes and failure isolation across the batch."""

import asyncio
import time
from collections.abc import Callable
from contextlib import AsyncExitStack
from urllib.parse import urlsplit

import httpx
from langsmith import tracing_context

from .browser import chromium, session
from .config import Settings
from .providers import Providers, TokenPacer
from .schemas import CompanyResult
from .storage import Store
from .urls import start_url
from .workflow import AgentState, build_graph, finish


def inputs(values: list[str]) -> dict[str, str | None]:
    urls = {}
    invalid = {}
    for value in values:
        try:
            url = start_url(value)
            urls.setdefault(urlsplit(url).netloc, url)
        except ValueError:
            # Malformed input may contain secrets or collide with a later valid hostname.
            label = invalid.setdefault(value.strip(), f"(invalid input {len(invalid) + 1})")
            urls.setdefault(label, None)
    return urls


async def run_batch(
    urls: dict[str, str | None],
    cfg: Settings,
    store: Store,
    progress: Callable[[CompanyResult, str], None],
    launch=chromium,
    open_session=session,
    transport=None,
) -> list[CompanyResult]:
    graph = build_graph()
    pacer = TokenPacer(cfg.groq_tokens_per_minute)
    semaphore = asyncio.Semaphore(cfg.max_concurrent_domains)
    pending = [d for d in urls if d not in store.done]
    async with AsyncExitStack() as stack:
        client = await stack.enter_async_context(
            httpx.AsyncClient(transport=transport, timeout=35, trust_env=False)
        )
        browser = None
        launch_error = ""
        if any(urls[d] for d in pending):
            try:
                browser = await stack.enter_async_context(launch(cfg))
            except Exception as e:
                launch_error = f"Chromium launch failed ({type(e).__name__}). Run python -m playwright install chromium"

        async def process(domain: str) -> None:
            async with semaphore:
                started = time.monotonic()
                result = CompanyResult(domain=domain)
                if not cfg.groq_api_key:
                    result.warnings.append(
                        "Crawl-only mode. LLM extraction disabled or GROQ_API_KEY missing. No provider costs estimated."
                    )
                elif cfg.enable_external_search and not cfg.tavily_api_key:
                    result.warnings.append("TAVILY_API_KEY missing. Website evidence only.")
                if not urls[domain]:
                    result.errors.append(
                        "Invalid input. Expected a public HTTP(S) domain without credentials."
                    )
                elif launch_error:
                    result.errors.append(launch_error)
                else:
                    try:
                        async with (
                            asyncio.timeout(cfg.domain_timeout_seconds),
                            open_session(browser, cfg, domain) as crawler,
                        ):
                            api = Providers(
                                client,
                                cfg,
                                result.execution_metrics,
                                started + cfg.domain_timeout_seconds,
                                pacer,
                            )
                            state = AgentState(
                                result,
                                cfg,
                                crawler,
                                api,
                                started,
                                progress,
                                normalized_url=urls[domain],
                            )
                            with tracing_context(enabled=False):
                                await graph.ainvoke(
                                    state, {"recursion_limit": 20 + cfg.max_agent_iterations * 10}
                                )
                    except Exception as e:
                        result.status = "partial" if result.sources else "failed"
                        result.errors.append(
                            "Domain timeout"
                            if isinstance(e, TimeoutError)
                            else f"Pipeline failed ({type(e).__name__})"
                        )
                finish(result, started)
                await store.save_output(result)
                progress(result, "Saved " + result.status)

        tasks = [asyncio.create_task(process(domain)) for domain in pending]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    await store.save_output()
    return store.ordered()
