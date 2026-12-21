from pathlib import Path

import pytest

from leadintel.browser import Page
from leadintel.config import Settings


@pytest.fixture
def page():
    return Page(
        "https://auroralabs.com/",
        "Aurora Labs",
        (Path(__file__).parent / "fixtures" / "company.html").read_text(encoding="utf-8"),
        200,
        0,
    )


@pytest.fixture
def config(monkeypatch, tmp_path):
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    return Settings(
        _env_file=None,
        output_directory=tmp_path,
        max_retries=0,
        groq_api_key="offline-test",
        tavily_api_key=None,
    )
