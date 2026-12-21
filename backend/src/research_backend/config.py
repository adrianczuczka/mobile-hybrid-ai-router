"""Environment-driven settings for the platform-agnostic FastAPI research backend.

All secret credentials use ``pydantic.SecretStr`` so they are never accidentally
printed in logs, tracebacks, or ``repr()`` output.
"""

from __future__ import annotations

import ipaddress
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROVIDER_DEFAULT_BASE_URLS: dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1",
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "google": "https://generativelanguage.googleapis.com/v1beta/openai",
    "anthropic": "https://openrouter.ai/api/v1",
}

CLOUD_KEY_REQUIRED_PROVIDERS: frozenset[str] = frozenset(
    {"openrouter", "openai", "gemini", "google", "anthropic"}
)

KNOWN_SEARCH_PROVIDERS: tuple[str, ...] = (
    "serper",
    "tavily",
    "brave",
    "wikipedia",
    "arxiv",
    "hn_algolia",
    "duckduckgo",
)

LOOPBACK_HOSTNAMES: frozenset[str] = frozenset(
    {"localhost", "127.0.0.1", "::1", "host.docker.internal"}
)


def _secret_str(secret: SecretStr | None) -> str:
    if secret is None:
        return ""
    return secret.get_secret_value().strip()


def is_loopback_host(host: str | None) -> bool:
    """Return True if ``host`` refers to localhost/loopback or Docker host."""
    if not host:
        return False
    cleaned = host.strip().lower().rstrip(".")
    if cleaned in LOOPBACK_HOSTNAMES:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def is_valid_http_base_url(url: str) -> tuple[bool, str | None]:
    """Check whether ``url`` is a syntactically valid http(s) URL with a hostname."""
    if not url:
        return False, None
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False, None
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return False, None
    return True, parsed.hostname


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional ``.env``."""

    model_config = SettingsConfigDict(
        env_file=(".env", str(Path(__file__).resolve().parents[2] / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Application / Server / Router ---
    app_version: str = Field(default="1.0.0")
    router_artifacts_dir: str | None = Field(default=None)
    cors_allow_origins: str = Field(default="*")
    api_auth_token: SecretStr | None = Field(default=None)
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = Field(default="INFO")

    # --- Cloud / OpenAI-Compatible LLM ---
    llm_provider: str = Field(default="openrouter")
    llm_api_key: SecretStr | None = Field(default=None)
    openrouter_api_key: SecretStr | None = Field(default=None)
    openai_api_key: SecretStr | None = Field(default=None)
    gemini_api_key: SecretStr | None = Field(default=None)
    llm_base_url: str = Field(default="")
    llm_model: str = Field(default="google/gemini-2.5-flash")
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=1, le=32768)
    llm_timeout_seconds: float = Field(default=45.0, gt=0.0, le=300.0)
    llm_include_usage: bool = Field(default=True)
    llm_openrouter_site_url: str = Field(
        default="https://github.com/adrianczuczka/mobile-hybrid-ai-router"
    )
    llm_openrouter_app_name: str = Field(default="mobile-hybrid-ai-router")

    # --- Web Search Providers ---
    search_providers: str = Field(default="auto")
    search_enable_duckduckgo: bool = Field(default=False)
    serper_api_key: SecretStr | None = Field(default=None)
    serper_base_url: str = Field(default="https://google.serper.dev")
    tavily_api_key: SecretStr | None = Field(default=None)
    tavily_base_url: str = Field(default="https://api.tavily.com")
    brave_api_key: SecretStr | None = Field(default=None)
    brave_base_url: str = Field(default="https://api.search.brave.com")
    wikipedia_api_url: str = Field(default="https://en.wikipedia.org/w/api.php")
    arxiv_api_url: str = Field(default="https://export.arxiv.org/api/query")
    hn_algolia_api_url: str = Field(default="https://hn.algolia.com/api/v1/search")
    duckduckgo_api_url: str = Field(default="https://lite.duckduckgo.com/lite/")
    search_timeout_seconds: float = Field(default=6.0, gt=0.0, le=60.0)
    search_duckduckgo_timeout_seconds: float = Field(default=2.5, gt=0.0, le=30.0)
    search_max_subqueries: int = Field(default=3, ge=1, le=5)
    search_circuit_failure_threshold: int = Field(default=3, ge=1, le=20)
    search_circuit_cooldown_seconds: float = Field(default=60.0, gt=0.0, le=3600.0)

    # --- Public /v1/search/extract Rate Limits & Bill Protection ---
    # Setting either limit to 0 disables that quota check.
    search_extract_rate_limit_per_ip_per_minute: int = Field(default=20, ge=0, le=1000)
    search_extract_daily_global_cap: int = Field(default=500, ge=0, le=100_000)

    # --- SSRF-Hardened Page Fetcher ---
    fetch_timeout_seconds: float = Field(default=6.0, gt=0.0, le=30.0)
    fetch_max_bytes: int = Field(default=1_500_000, ge=4_096, le=10_000_000)
    fetch_max_redirects: int = Field(default=5, ge=0, le=10)
    fetch_max_concurrent: int = Field(default=4, ge=1, le=16)
    fetch_max_pages: int = Field(default=5, ge=1, le=10)
    fetch_max_extract_chars: int = Field(default=4_000, ge=256, le=32_000)

    # --- Query Planner ---
    planner_use_llm: bool = Field(default=False)
    planner_timeout_seconds: float = Field(default=3.0, gt=0.0, le=30.0)

    @property
    def resolved_llm_provider(self) -> str:
        cleaned = self.llm_provider.strip().lower()
        return cleaned if cleaned else "openrouter"

    @property
    def resolved_llm_model(self) -> str:
        return self.llm_model.strip()

    @property
    def resolved_llm_api_key(self) -> str:
        primary = _secret_str(self.llm_api_key)
        if primary:
            return primary
        provider = self.resolved_llm_provider
        if provider in {"openrouter", "anthropic"}:
            return _secret_str(self.openrouter_api_key)
        if provider == "openai":
            return _secret_str(self.openai_api_key)
        if provider in {"gemini", "google"}:
            return _secret_str(self.gemini_api_key)
        return ""

    @property
    def resolved_llm_base_url(self) -> str:
        explicit = self.llm_base_url.strip().rstrip("/")
        if explicit:
            return explicit
        return PROVIDER_DEFAULT_BASE_URLS.get(self.resolved_llm_provider, "").rstrip("/")

    @property
    def llm_configured(self) -> bool:
        """Zero-faking readiness rule matching ``OpenAICompatLlmClient.is_configured``."""
        if not self.resolved_llm_model:
            return False
        effective_url = self.resolved_llm_base_url
        valid_url, hostname = is_valid_http_base_url(effective_url)
        if not valid_url:
            return False

        api_key = self.resolved_llm_api_key
        if api_key:
            return True

        explicit_url = self.llm_base_url.strip()
        if not explicit_url:
            return False

        return (
            self.resolved_llm_provider not in CLOUD_KEY_REQUIRED_PROVIDERS
            or is_loopback_host(hostname)
        )

    @property
    def resolved_serper_api_key(self) -> str:
        return _secret_str(self.serper_api_key)

    @property
    def resolved_tavily_api_key(self) -> str:
        return _secret_str(self.tavily_api_key)

    @property
    def resolved_brave_api_key(self) -> str:
        return _secret_str(self.brave_api_key)

    @property
    def resolved_api_auth_token(self) -> str:
        return _secret_str(self.api_auth_token)

    @property
    def cors_origins_list(self) -> list[str]:
        origins = [item.strip() for item in self.cors_allow_origins.split(",") if item.strip()]
        return origins or ["*"]

    @property
    def requested_search_providers(self) -> list[str]:
        raw = self.search_providers.strip().lower()
        if not raw or raw == "auto":
            selected: list[str] = []
            if self.resolved_serper_api_key:
                selected.append("serper")
            if self.resolved_tavily_api_key:
                selected.append("tavily")
            if self.resolved_brave_api_key:
                selected.append("brave")
            if not selected:
                selected.extend(["wikipedia", "arxiv", "hn_algolia"])
                if self.search_enable_duckduckgo:
                    selected.append("duckduckgo")
            return selected

        seen: set[str] = set()
        result: list[str] = []
        for token in raw.split(","):
            name = token.strip().lower()
            if name in KNOWN_SEARCH_PROVIDERS and name not in seen:
                seen.add(name)
                result.append(name)
        return result


def get_settings() -> Settings:
    """Instantiate fresh settings from the current process environment."""
    return Settings()
