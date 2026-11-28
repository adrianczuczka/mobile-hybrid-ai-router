"""Pytest configuration, dynamic marker registration, and opaque-box E2E fixtures.

Module-level imports are strictly Python 3.12 stdlib, `pytest`, and `tests.e2e.harness`
so collection works cleanly pre-M5 without modifying `pyproject.toml` or `.venv`.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from typing import Any, Callable, Iterator

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pytest

from tests.e2e.harness import (
    REPO_ROOT,
    AndroidSourceContractInspector,
    ApkInspector,
    EvalCliRunner,
    GradleRunner,
    HttpSseClient,
    KotlinRouterRunner,
    LiveBackendProcess,
    MockOpenAIServer,
    MockSearchAndSsrfServer,
    RouterCoreAdapter,
    make_device_context,
)

REGISTERED_MARKERS: tuple[str, ...] = (
    "tier1: Tier 1 feature happy-path and contract compliance tests (>= 5 per F1-F22)",
    "tier2: Tier 2 boundary, edge-case, error-path, and security tests (>= 5 per F1-F22)",
    "tier3: Tier 3 cross-feature pairwise interaction tests (>= 25 total)",
    "tier4: Tier 4 realistic end-to-end multi-component workflow scenarios (>= 12 total)",
    "tier5: Tier 5 adversarial hardening tests (Final Milestone Phase 2)",
    "feature(id): Links test to one or more PROJECT.md feature IDs (F1-F22)",
    "live_network: Optional live internet tests (excluded in default offline CI/E2E runs)",
    "meta: E2E test suite self-validation tests runnable pre-M5",
)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Allow strict `-W error` runs under minimal pipx pytest when `pytest-asyncio` is absent."""
    if importlib.util.find_spec("pytest_asyncio") is None:
        for opt_name, default_val in (
            ("asyncio_mode", "auto"),
            ("asyncio_default_fixture_loop_scope", "function"),
        ):
            try:
                parser.addini(
                    opt_name,
                    "Fallback declaration for root pyproject.toml when pytest-asyncio is not installed",
                    default=default_val,
                )
            except ValueError:
                pass


def pytest_configure(config: pytest.Config) -> None:
    """Dynamically register all E2E markers for `--strict-markers -W error` hygiene."""
    for marker_line in REGISTERED_MARKERS:
        config.addinivalue_line("markers", marker_line)


@pytest.fixture(scope="session")
def repo_root() -> pathlib.Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def shared_dir(repo_root: pathlib.Path) -> pathlib.Path:
    return repo_root / "shared"


@pytest.fixture(scope="session")
def evals_dir(repo_root: pathlib.Path) -> pathlib.Path:
    return repo_root / "evals"


@pytest.fixture(scope="session")
def backend_dir(repo_root: pathlib.Path) -> pathlib.Path:
    return repo_root / "backend"


@pytest.fixture(scope="session")
def android_dir(repo_root: pathlib.Path) -> pathlib.Path:
    return repo_root / "android"


@pytest.fixture(scope="session")
def http_client() -> HttpSseClient:
    return HttpSseClient()


@pytest.fixture(scope="session")
def router_adapter(repo_root: pathlib.Path) -> RouterCoreAdapter:
    return RouterCoreAdapter(repo_root)


@pytest.fixture(scope="session")
def gradle_runner(repo_root: pathlib.Path) -> GradleRunner:
    return GradleRunner(repo_root)


@pytest.fixture(scope="session")
def kotlin_router_runner(
    repo_root: pathlib.Path, gradle_runner: GradleRunner
) -> KotlinRouterRunner:
    return KotlinRouterRunner(repo_root, gradle_runner=gradle_runner)


@pytest.fixture(scope="session")
def eval_cli_runner(repo_root: pathlib.Path) -> EvalCliRunner:
    return EvalCliRunner(repo_root)


@pytest.fixture(scope="session")
def apk_inspector(repo_root: pathlib.Path) -> ApkInspector:
    return ApkInspector(repo_root)


@pytest.fixture(scope="session")
def android_static_inspector(repo_root: pathlib.Path) -> AndroidSourceContractInspector:
    return AndroidSourceContractInspector(repo_root)


@pytest.fixture(scope="function")
def healthy_device_context() -> dict[str, Any]:
    return make_device_context()


@pytest.fixture(scope="function")
def mock_openai_server() -> Iterator[MockOpenAIServer]:
    server = MockOpenAIServer().start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture(scope="function")
def mock_search_server() -> Iterator[MockSearchAndSsrfServer]:
    server = MockSearchAndSsrfServer().start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture(scope="module")
def module_mock_openai() -> Iterator[MockOpenAIServer]:
    server = MockOpenAIServer().start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture(scope="module")
def module_mock_search() -> Iterator[MockSearchAndSsrfServer]:
    server = MockSearchAndSsrfServer().start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture(scope="module")
def configured_backend(
    repo_root: pathlib.Path,
    module_mock_openai: MockOpenAIServer,
    module_mock_search: MockSearchAndSsrfServer,
) -> Iterator[LiveBackendProcess]:
    proc = LiveBackendProcess(
        repo_root=repo_root,
        configured=True,
        mock_openai_url=module_mock_openai.base_url,
        mock_search_url=module_mock_search.base_url,
    ).start()
    try:
        yield proc
    finally:
        proc.stop()


@pytest.fixture(scope="function")
def clean_backend_mocks(
    configured_backend: LiveBackendProcess,
    module_mock_openai: MockOpenAIServer,
    module_mock_search: MockSearchAndSsrfServer,
) -> Iterator[tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer]]:
    module_mock_openai.reset()
    module_mock_search.reset()
    yield configured_backend, module_mock_openai, module_mock_search


@pytest.fixture(scope="function")
def backend_server_factory(
    repo_root: pathlib.Path,
) -> Iterator[Callable[..., LiveBackendProcess]]:
    started: list[LiveBackendProcess] = []

    def _factory(**kwargs: Any) -> LiveBackendProcess:
        kwargs.setdefault("repo_root", repo_root)
        proc = LiveBackendProcess(**kwargs).start()
        started.append(proc)
        return proc

    try:
        yield _factory
    finally:
        for proc in reversed(started):
            proc.stop()
