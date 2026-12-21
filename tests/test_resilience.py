import json
import time
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from leadintel.config import Settings
from leadintel.providers import Providers
from leadintel.retry import Blocked, Failure, Transient, check_status, retries, retry_after
from leadintel.schemas import CompanyResult, RequestUsage
from leadintel.storage import atomic, report
from leadintel.usage import record_usage, summarize


def test_settings_and_blank_pricing(tmp_path, monkeypatch):
    for k in Settings.model_fields:
        monkeypatch.delenv(k.upper(), raising=False)
    env = tmp_path / ".env"
    env.write_text("GROQ_API_KEY=\nINPUT_PRICE_PER_MILLION=\n", encoding="utf-8")
    cfg = Settings(_env_file=env)
    assert not cfg.groq_api_key and cfg.input_price_per_million is None
    for bad in [
        {"max_pages_per_domain": 0},
        {"min_confidence_threshold": 1.1},
        {"input_price_per_million": -0.1},
    ]:
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **bad)


def test_cost_and_missing_prices(config):
    r = CompanyResult(domain="one.org")
    llm = RequestUsage(provider="groq", model="test", retry_count=0)
    search = RequestUsage(provider="tavily", model=None, retry_count=0)
    r.execution_metrics.requests.extend([llm, search])
    usage = {"usage": {"prompt_tokens": 200, "completion_tokens": 80}}
    record_usage(llm, usage, config)
    summarize(r)
    assert r.execution_metrics.estimated_total_cost_usd is None and r.warnings
    config.input_price_per_million = 1.0
    config.output_price_per_million = 2.0
    config.search_price_per_request = 0.01
    record_usage(llm, usage, config)
    record_usage(search, {}, config)
    summarize(r)
    assert r.execution_metrics.estimated_llm_cost_usd == 0.00036
    assert r.execution_metrics.estimated_total_cost_usd == 0.01036
    assert report([r], 1, 1, 0)["total_tokens"] == 280
    assert report([r, r], 2, 2, 0)["estimated_total_cost_usd"] == 0.02072


async def test_retry_and_permanent_failures():
    assert retry_after("12") == 12 and retry_after("wrong") == 0
    with pytest.raises(Blocked):
        check_status(403)
    with pytest.raises(Failure, match="404"):
        check_status(404)
    with pytest.raises(Transient):
        check_status(503)
    with pytest.raises(Failure, match="budget"):
        async for attempt in retries(1, time.monotonic() + 2):
            with attempt:
                check_status(429, "300")
    attempts = 0
    with pytest.raises(Failure):
        async for attempt in retries(3):
            with attempt:
                attempts += 1
                check_status(404)
    assert attempts == 1


async def test_provider_timeout_and_retry_usage(config):
    config.max_retries = 1
    config.tavily_api_key = SecretStr("offline")
    m = CompanyResult(domain="one.org").execution_metrics

    def send(request):
        if len(m.requests) == 1:
            raise httpx.ReadTimeout("test")
        return httpx.Response(200, json={"results": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as http:
        provider = Providers(http, config, m, time.monotonic() + 10)
        assert await provider.search("one") == []
    assert m.search_requests == 2 and m.requests[1].retry_count == 1


@pytest.mark.parametrize("code,attempts", [("json_validate_failed", 2), ("invalid_request", 1)])
async def test_bad_generation_retry_separate_from_invalid_request(config, code, attempts):
    config.max_retries = 1
    config.groq_api_key = SecretStr("offline")
    m = CompanyResult(domain="one.org").execution_metrics

    def send(request):
        return httpx.Response(400, json={"error": {"code": code, "message": "sensitive"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as http:
        provider = Providers(http, config, m, time.monotonic() + 10)
        with pytest.raises(Failure):
            await provider.extract("one.org", {"S1": ["example"]})
    assert len(m.requests) == attempts
    assert all("sensitive" not in r.status for r in m.requests)


def test_atomic_failure_preserves_previous(tmp_path, monkeypatch):
    path = tmp_path / "results.json"
    atomic(path, ["résumé"])

    def fail(self, target):
        raise OSError("disk error")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError):
        atomic(path, ["replacement"])
    assert json.loads(path.read_text(encoding="utf-8")) == ["résumé"]
    assert list(tmp_path.iterdir()) == [path]
