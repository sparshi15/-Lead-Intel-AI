"""Account for each HTTP attempt, including malformed and failed responses."""

from .config import Settings
from .schemas import CompanyResult, RequestUsage


def record_usage(record: RequestUsage, data: dict, settings: Settings) -> None:
    if record.provider == "tavily":
        record.estimated_cost_usd = settings.search_price_per_request
        return
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return
    for field, key in [
        ("input_tokens", "prompt_tokens"),
        ("output_tokens", "completion_tokens"),
        ("total_tokens", "total_tokens"),
    ]:
        n = usage.get(key)
        if type(n) is int and n >= 0:
            setattr(record, field, n)
    if record.input_tokens is None or record.output_tokens is None:
        return
    if record.total_tokens is None:
        record.total_tokens = record.input_tokens + record.output_tokens
    if (
        settings.input_price_per_million is not None
        and settings.output_price_per_million is not None
    ):
        record.estimated_cost_usd = (
            record.input_tokens * settings.input_price_per_million
            + record.output_tokens * settings.output_price_per_million
        ) / 1_000_000


def total(values: list[float | None]) -> float | None:
    if not values or None in values:
        return None
    return round(sum(v for v in values if v is not None), 10)


def summarize(result: CompanyResult) -> None:
    m = result.execution_metrics
    m.input_tokens = sum(r.input_tokens or 0 for r in m.requests)
    m.output_tokens = sum(r.output_tokens or 0 for r in m.requests)
    m.total_tokens = sum(r.total_tokens or 0 for r in m.requests)
    m.search_requests = sum(r.provider == "tavily" for r in m.requests)
    m.estimated_llm_cost_usd = total(
        [r.estimated_cost_usd for r in m.requests if r.provider == "groq"]
    )
    m.estimated_search_cost_usd = total(
        [r.estimated_cost_usd for r in m.requests if r.provider == "tavily"]
    )
    m.estimated_total_cost_usd = total([r.estimated_cost_usd for r in m.requests])
    if m.requests and m.estimated_total_cost_usd is None:
        result.warnings.append(
            "Incomplete pricing or usage. Costs are unknown and tokens include only reported usage."
        )
