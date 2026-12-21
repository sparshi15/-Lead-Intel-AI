"""Validated runtime configuration. Blank optional values in .env are unset."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8-sig",
        env_ignore_empty=True,
        extra="ignore",
        allow_inf_nan=False,
        hide_input_in_errors=True,
    )

    groq_api_key: SecretStr | None = None
    groq_model: str = Field(default="openai/gpt-oss-20b", pattern=r"^[\w.-]+(?:/[\w.-]+)?$")
    groq_tokens_per_minute: int | None = Field(None, ge=1)
    tavily_api_key: SecretStr | None = None
    enable_external_search: bool = True
    headless: bool = True
    max_pages_per_domain: int = Field(8, ge=1, le=100)
    max_crawl_depth: int = Field(2, ge=0, le=5)
    max_concurrent_domains: int = Field(2, ge=1, le=10)
    max_concurrent_pages: int = Field(3, ge=1, le=10)
    page_timeout_ms: int = Field(30000, ge=1000, le=180000)
    domain_timeout_seconds: int = Field(180, ge=1, le=3600)
    max_retries: int = Field(2, ge=0, le=5)
    max_input_tokens: int = Field(10000, ge=1500, le=120000)
    max_output_tokens: int = Field(2000, ge=128, le=16000)
    max_search_requests: int = Field(3, ge=0, le=10)
    max_agent_iterations: int = Field(3, ge=1, le=10)
    min_confidence_threshold: float = Field(0.75, ge=0, le=1)
    input_price_per_million: float | None = Field(None, ge=0)
    output_price_per_million: float | None = Field(None, ge=0)
    search_price_per_request: float | None = Field(None, ge=0)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    output_directory: Path = Path("outputs")

    @property
    def search_available(self) -> bool:
        return bool(
            self.enable_external_search
            and self.tavily_api_key
            and self.groq_api_key
            and self.max_search_requests
        )
