# E2E Test Infrastructure Specification (`TEST_INFRA.md`)

> **Project**: `mobile-hybrid-ai-router` — Mobile Hybrid On-Device & Cloud AI Router  
> **Track**: E2E Testing Track (Requirement-Driven, Opaque-Box 4-Tier Verification Suite)  
> **Authority**: Derived exclusively from `ORIGINAL_REQUEST.md` (including Follow-up `2026-11-28T15:27:58Z`) and `PROJECT.md` (§1–§7)

---

## 1. Purpose & Opaque-Box Philosophy

This document defines the requirement-driven, **opaque-box** end-to-end (E2E) testing architecture for `mobile-hybrid-ai-router`. Every test in `tests/e2e/` verifies externally observable system contracts specified in `ORIGINAL_REQUEST.md` and `PROJECT.md` across all **22 features (`F1`–`F22`)** without coupling to private internal helper implementations.

### Core Design Tenets
1. **Strict Opaque-Box Boundaries**: Tests interact with the system under test (SUT) ONLY via documented public contracts: shared versioned JSON artifacts/schemas, public Python package entrypoints (`router_core`, `research_backend`, `router_evals`), live FastAPI `/v1/*` HTTP + SSE wire endpoints, Kotlin JVM `RouterCliMain`, Android Gradle build/test tasks, benchmark/eval CLIs, compiled APK/manifest/source-tree architectural invariants, and Markdown documentation contracts. Private `_*` SUT modules and symbols are strictly forbidden.
2. **Mocks Strictly at External Network Boundaries**: The SUT itself is NEVER mocked or reimplemented. Loopback `ThreadingHTTPServer` doubles (`MockOpenAIServer`, `MockSearchAndSsrfServer`) stand in ONLY for external internet services (cloud LLM APIs, web search APIs, remote web pages, and SSRF redirect traps) on ephemeral `127.0.0.1:0` sockets so the entire suite runs deterministically offline (`-m "not live_network"`).
3. **Zero Eager Non-Stdlib Imports at Collection Time**: Every file under `tests/e2e/` imports ONLY Python 3.12 stdlib, `pytest`, and `tests.e2e.*` at module top level. SUT and `.venv` packages are imported lazily or executed via subprocesses so `/opt/pipx/bin/pytest --strict-markers -W error --collect-only tests/e2e` succeeds cleanly even before M1–M5 finish, without touching `.venv` or `pyproject.toml`.
4. **Headless Linux Verification for Android (`F2`–`F4`, `F8`, `F9`, `F19`–`F21`)**: Because this CI/devbox environment has JDK 21 + Android SDK (`ANDROID_HOME=/opt/android-sdk`, `aapt2` in `build-tools/35.0.0`) but no emulator or `/dev/kvm`, Android features are verified genuinely via three complementary layers:
   - Real session-cached Gradle execution (`:router-core:test`, `:telemetry:testDebugUnitTest`, `:ondevice-llm:testDebugUnitTest`, `:app:testDebugUnitTest`, `:app:assembleDebug`) + JUnit XML report verification (`tests > 0`, `failures == 0`, `errors == 0`, `skipped == 0`).
   - Compiled binary APK verification (`zipfile` zero-weight audit + `aapt2 dump xmltree --file AndroidManifest.xml` / `aapt2 dump badging`).
   - Public module boundary & zero-faking static contract checks (`settings.gradle.kts` Maven mirror order, zero `android.*` in `:router-core`, zero Hilt, zero dead `TRIM_MEMORY_RUNNING_*`, `litertlm-android:0.18.0` pin, zero fake LLM implementations in `src/main/`).

---

## 2. Progressive Testability Model (Pre-M5 → Post-M5)

Every test chooses the **simplest opaque-box verification channel** capable of proving its requirement without depending on unrelated higher-complexity features.

| Stage | Milestone Readiness | Verified Capabilities & Channels | Execution Command |
|---|---|---|---|
| **Stage 0** | Pre-M5 (Parallel E2E Track) | Syntax/AST hygiene, zero eager third-party/private imports, zero stubs/skips, 3-layer AST anti-duplicate guard across all 4 tiers, `F1`–`F22` marker & count coverage, live loopback mock server TCP self-tests, reference oracle math/checksum self-tests, `typing.Protocol` probe exclusion regression, Markdown contract helper self-tests, `TEST_INFRA.md` traceability, and `TEST_READY.md` schema validator self-test | `/opt/pipx/bin/pytest --strict-markers -W error --collect-only tests/e2e` & `/opt/pipx/bin/pytest --strict-markers -W error tests/e2e/test_suite_meta.py -v` |
| **Stage 1** | Post-M1 | `shared/**` artifacts & schemas, Python `router_core` classifier/PII/redaction/policy/cascade/cost, disjoint `evals/datasets/**` zero-leakage (`F5`, `F6` Py, `F7`, `F10`, `F11`, `F12` local, `F13`, `F17`, plus pure-M1 Tier 3 pairwise tests) | `.venv/bin/pytest --strict-markers tests/e2e -m "tier1 or tier2 or tier3" -k "f05 or f07 or f10 or f11 or f17 or pair_strict_local"` |
| **Stage 2** | Post-M2 | Live `uvicorn` FastAPI `/v1/*` REST + SSE, async planner `[REDACTED_*]` strip, SSRF fetcher, citation verification, HTTP 503 unconfigured, pluggable LLM & 6 search adapters (`F12` cloud, `F14`, `F15`, `F16`) | `.venv/bin/pytest --strict-markers tests/e2e -m "tier1 or tier2" -k "f12 or f13 or f14 or f15 or f16"` |
| **Stage 3** | Post-M3 | Pure Kotlin JVM `:router-core` + `RouterCliMain` Py↔Kt `<= 1e-6` parity, Android `:telemetry` & `:ondevice-llm` (`LiteRtLmEngine` 0.18.0, `ModelManager`, `LocalLlmEngine`) Gradle suites (`F2`, `F3`, `F4`, `F6`, `F9`, `F21`) | `.venv/bin/pytest --strict-markers tests/e2e -m "tier1 or tier2" -k "f02 or f03 or f04 or f06 or f09 or f21"` |
| **Stage 4** | Post-M4 | Android Compose `:app` unit tests, `:app:assembleDebug`, compiled APK `aapt2` OpenCL/VNDK manifest & `zipfile` zero-weight verification, `"Deepen in Cloud"` (`F1`, `F8`, `F19` exporter, `F20`) | `.venv/bin/pytest --strict-markers tests/e2e -m "tier1 or tier2" -k "f01 or f08 or f20"` |
| **Stage 5** | Post-M5 (Final Milestone Phase 1) | Full 4-tier offline E2E gate: Tier 1 (`>= 110`, actual `116`) → Tier 2 (`>= 110`, actual `118`) → Tier 3 (`>= 25`, actual `30`) → Tier 4 (`>= 12`, actual `15`) (total `279` E2E tests `>= 257` + `16` meta tests = `295` collected), covering 150-prompt Py↔Kt parity, live TCP/SSE, privacy-by-design wire zero-leak, benchmark/Pareto/Mode 2/Mode 3, full Android APK integrity, and `F22` Learning Guide (`F1`–`F22`) | `.venv/bin/pytest --strict-markers tests/e2e -m "not live_network" -v` |

---

## 3. Opaque-Box Interface Channels

| Channel ID | Channel Name | Harness Abstraction (`tests/e2e/harness.py`) | Scope |
|---|---|---|---|
| **CH-1** | Shared Versioned Artifacts & JSON Schemas | `require_path`, `load_json`, `load_jsonl`, `validate_json_with_schema`, `sha256_file`, `validate_svg_file`, `validate_png_file` | `shared/router_model/*.json`, `shared/schemas/*.json`, `shared/conformance/golden_routing_cases.json`, `evals/datasets/*`, `evals/results/*` |
| **CH-2** | Python `router_core` Public Contract | `RouterCoreAdapter` (`route`, `classify`, `scan_pii`, `redact_pii`, `evaluate_cascade`, `estimate_cost`, `find_prompt_in_p_cloud_band`) | Lazy public invocation of `router_core` with zero SUT faking |
| **CH-3** | Live FastAPI `/v1/*` REST + SSE Wire Protocol | `LiveBackendProcess` + `HttpSseClient` + `MockOpenAIServer` + `MockSearchAndSsrfServer` | Real `uvicorn research_backend.main:app` on ephemeral `127.0.0.1:<port>` (configured loopback mode + unconfigured HTTP 503 mode) |
| **CH-4** | Kotlin Pure JVM CLI (`RouterCliMain`) | `KotlinRouterRunner` | Executes compiled `:router-core` `RouterCliMain` on single/batch JSON for exact Python↔Kotlin `<= 1e-6` parity |
| **CH-5** | Android Gradle Build & Test Tasks | `GradleRunner` + `parse_junit_xml_dir` | Session-cached execution of `:router-core:test`, `:router-core:jar`, `:telemetry:testDebugUnitTest`, `:ondevice-llm:testDebugUnitTest`, `:app:testDebugUnitTest`, `:app:assembleDebug`, and dependency resolution |
| **CH-6** | Evaluation & Benchmark CLIs | `EvalCliRunner` | Reproducible benchmark CLI (isolated `tmp_path`), `make eval`, Mode 2 `e2e_live_bench.py`, Mode 3 `android_import.py`, leakage validator, and backend fetcher/search adapter probes |
| **CH-7** | Compiled APK & Static Contract Inspection | `ApkInspector` (`zipfile` + `aapt2`) + `AndroidSourceContractInspector` | Binary manifest `<uses-native-library>` (`libOpenCL.so`, `libvndksupport.so` `required=false`), SDK 24/35, zero bundled weights, Maven mirror order, zero `android.*` in `:router-core`, zero Hilt, zero dead `TRIM_MEMORY_RUNNING_*`, zero fake LLMs in `src/main/` |
| **CH-8** | Markdown & Documentation Contract Inspection | `parse_markdown_fences`, `github_heading_slug`, `extract_markdown_headings`, `extract_markdown_links`, `extract_inline_code_spans`, `extract_concrete_repo_paths` | `docs/LEARNING_GUIDE.md`, `README.md`, `docs/ARCHITECTURE.md`, `docs/ON_DEVICE_VERIFICATION.md`, `TEST_INFRA.md`, `TEST_READY.md` |

---

## 4. 4-Tier Architecture & Pytest Marker Taxonomy

Markers are registered dynamically via `pytest_configure(config)` in `tests/e2e/conftest.py` (compatible with `--strict-markers -W error` without modifying `pyproject.toml`):

- `@pytest.mark.tier1` — **Tier 1: Feature Coverage** (`>= 5` single-feature happy-path tests per feature `F1`–`F22`, `>= 110` required, **`116` actual**; `tests/e2e/tier1_features/`).
- `@pytest.mark.tier2` — **Tier 2: Boundary & Corner Cases** (`>= 5` single-feature boundary/edge/error/security tests per feature `F1`–`F22`, `>= 110` required, **`118` actual**; `tests/e2e/tier2_boundaries/`).
- `@pytest.mark.tier3` — **Tier 3: Cross-Feature Pairwise Combinations** (`>= 25` required, **`30` actual**; each test carries `@pytest.mark.tier3` + `>= 2` distinct `@pytest.mark.feature("F<N>")` tags across `F1`–`F22`; `tests/e2e/tier3_pairwise/`).
- `@pytest.mark.tier4` — **Tier 4: Real-World Application Scenarios** (`>= 12` required, **`15` actual**; each test carries `@pytest.mark.tier4` + `>= 2` distinct `@pytest.mark.feature("F<N>")` tags across `F1`–`F22`; `tests/e2e/tier4_scenarios/`).
- `@pytest.mark.feature(id)` — Explicit traceability tag linking each test to one or more `PROJECT.md § 2` features (`F1`–`F22`).
- `@pytest.mark.meta` — Pre-M5 self-validation tests in `tests/e2e/test_suite_meta.py` (**`16` actual**; excluded from `-m tier1..tier4`).
- `@pytest.mark.live_network` — Optional live internet smoke tests (excluded by default via `-m "not live_network"`).

### Directory Layout (23 Python Files, 295 Total Collected Tests)
```text
tests/e2e/
├── __init__.py
├── conftest.py                                       # Marker registration + lazy contract/server fixtures
├── harness.py                                        # Stdlib-only-at-import-time opaque-box harness, oracles & Markdown helpers
├── test_suite_meta.py                                # 16 pre-M5 structural, AST, anti-dup, server, oracle & schema self-tests
├── tier1_features/                                   # 116 tests (6 modules; 5-6 per every F1-F22)
│   ├── test_f01_f04_hybrid_and_ondevice.py           # F1-F4 (21 tests)
│   ├── test_f05_f08_ml_parity_cascade.py             # F5-F8 (20 tests)
│   ├── test_f09_f13_telemetry_policy_pii.py          # F9-F13 (27 tests)
│   ├── test_f14_f16_fastapi_research.py              # F14-F16 (17 tests)
│   ├── test_f17_f21_evals_ui_kmp.py                  # F17-F21 (26 tests)
│   └── test_f22_learning_guide.py                    # F22 (5 tests)
├── tier2_boundaries/                                 # 118 tests (6 modules; 5-6 per every F1-F22)
│   ├── test_f01_f04_boundaries.py                    # F1-F4 (21 tests)
│   ├── test_f05_f08_boundaries.py                    # F5-F8 (21 tests)
│   ├── test_f09_f13_boundaries.py                    # F9-F13 (27 tests)
│   ├── test_f14_f16_boundaries.py                    # F14-F16 (18 tests)
│   ├── test_f17_f21_boundaries.py                    # F17-F21 (26 tests)
│   └── test_f22_boundaries.py                        # F22 (5 tests)
├── tier3_pairwise/                                   # 30 pairwise tests (2 modules; 100% of F1-F22 covered)
│   ├── test_privacy_telemetry_policy_pairs.py        # 15 pairwise tests (Privacy, Telemetry, Policy, ML, Cascade, Deepen)
│   └── test_cross_language_and_api_pairs.py          # 15 pairwise tests (Py↔Kt, FastAPI/SSE, SSRF, Android, Evals, Docs/F22)
└── tier4_scenarios/                                  # 15 end-to-end scenarios (5 modules; 100% of F1-F22 covered)
    ├── test_scenario_cross_language_150_parity.py    # S1-S3 (3 scenarios)
    ├── test_scenario_live_fastapi_sse.py             # S4-S6 (3 scenarios)
    ├── test_scenario_privacy_by_design_wire.py       # S7-S9 (3 scenarios)
    ├── test_scenario_benchmark_and_evals.py          # S10-S12 (3 scenarios)
    └── test_scenario_android_build_and_integrity.py  # S13-S15 (3 scenarios)
```

---

## 5. Canonical Runner Commands

### Pre-M5 Self-Validation (E2E Track — Zero `.venv` Dependency)
```bash
/opt/pipx/bin/pytest --strict-markers -W error --collect-only tests/e2e
/opt/pipx/bin/pytest --strict-markers -W error tests/e2e/test_suite_meta.py -v
```

### Post-M5 Sequential Tier Execution (Final Milestone Phase 1)
```bash
.venv/bin/pytest --strict-markers tests/e2e -m "tier1 and not live_network" -v
.venv/bin/pytest --strict-markers tests/e2e -m "tier2 and not live_network" -v
.venv/bin/pytest --strict-markers tests/e2e -m "tier3 and not live_network" -v
.venv/bin/pytest --strict-markers tests/e2e -m "tier4 and not live_network" -v
```

### Post-M5 Full Offline E2E Suite
```bash
.venv/bin/pytest --strict-markers tests/e2e -m "not live_network" -v
```

### Per-Feature Targeted Run Example
```bash
.venv/bin/pytest --strict-markers tests/e2e -k "f11" -v
```

---

## 6. Complete Feature Traceability Matrix (`F1`–`F22`)

| Feature | Name (`PROJECT.md § 2`) | Milestones | Channels | Tier 1 Module (`>= 5`) | Tier 2 Module (`>= 5`) | Tier 3 & Tier 4 Coverage |
|---|---|---|---|---|---|---|
| **F1** | Hybrid On-Device + Cloud Query Routing | M1, M4, M6 | CH-1, CH-2, CH-3, CH-5 | `tier1_features/test_f01_f04_hybrid_and_ondevice.py` | `tier2_boundaries/test_f01_f04_boundaries.py` | `tier3_pairwise/*` (#13, #18, #20, #25); `tier4_scenarios/*` (S1–S4, S7, S11, S13) |
| **F2** | True Android On-Device LLM Runtime (`LiteRtLmEngine`) | M3 | CH-5, CH-7 | `tier1_features/test_f01_f04_hybrid_and_ondevice.py` | `tier2_boundaries/test_f01_f04_boundaries.py` | `tier3_pairwise/test_cross_language_and_api_pairs.py` (#24); `tier4_scenarios/test_scenario_android_build_and_integrity.py` (S13–S14) |
| **F3** | External Model Lifecycle & Download/Sideload Manager | M3 | CH-5, CH-7 | `tier1_features/test_f01_f04_hybrid_and_ondevice.py` | `tier2_boundaries/test_f01_f04_boundaries.py` | `tier3_pairwise/test_cross_language_and_api_pairs.py` (#24); `tier4_scenarios/test_scenario_android_build_and_integrity.py` (S13–S14) |
| **F4** | Pluggable `LocalLlmEngine` Seam | M3 | CH-5, CH-7 | `tier1_features/test_f01_f04_hybrid_and_ondevice.py` | `tier2_boundaries/test_f01_f04_boundaries.py` | `tier3_pairwise/*` (#10, #25); `tier4_scenarios/test_scenario_android_build_and_integrity.py` (S14–S15) |
| **F5** | Portable Lightweight ML Classifier (`<20 ms`) | M1 | CH-1, CH-2 | `tier1_features/test_f05_f08_ml_parity_cascade.py` | `tier2_boundaries/test_f05_f08_boundaries.py` | `tier3_pairwise/*` (#3, #5–#8, #11, #16, #26–#27, #29); `tier4_scenarios/*` (S1, S3, S10) |
| **F6** | Cross-Language Python ↔ Kotlin Router Parity | M1, M3, M6 | CH-1, CH-2, CH-4, CH-5 | `tier1_features/test_f05_f08_ml_parity_cascade.py` | `tier2_boundaries/test_f05_f08_boundaries.py` | `tier3_pairwise/test_cross_language_and_api_pairs.py` (#16, #17, #19, #29); `tier4_scenarios/*` (S1–S3, S15) |
| **F7** | Cascading Router & Multi-Signal Confidence Inspector | M1, M3, M4 | CH-2, CH-4 | `tier1_features/test_f05_f08_ml_parity_cascade.py` | `tier2_boundaries/test_f05_f08_boundaries.py` | `tier3_pairwise/*` (#7, #8, #17); `tier4_scenarios/*` (S2, S9, S10) |
| **F8** | Explicit User "Deepen in Cloud" Escalation | M4 | CH-1, CH-2, CH-3, CH-5, CH-7 | `tier1_features/test_f05_f08_ml_parity_cascade.py` | `tier2_boundaries/test_f05_f08_boundaries.py` | `tier3_pairwise/*` (#14, #28); `tier4_scenarios/*` (S12, S13) |
| **F9** | Real Android Hardware & Network Telemetry Collector | M3 | CH-1, CH-3, CH-5, CH-7 | `tier1_features/test_f09_f13_telemetry_policy_pii.py` | `tier2_boundaries/test_f09_f13_boundaries.py` | `tier3_pairwise/*` (#3–#6, #9, #11, #13, #24, #28); `tier4_scenarios/*` (S12–S14) |
| **F10** | Telemetry-Aware Routing Policy Engine | M1, M3 | CH-1, CH-2, CH-4 | `tier1_features/test_f09_f13_telemetry_policy_pii.py` | `tier2_boundaries/test_f09_f13_boundaries.py` | `tier3_pairwise/test_privacy_telemetry_policy_pairs.py` (#1, #3–#6, #9–#15) & `test_cross_language_and_api_pairs.py` (#16, #18, #24–#25); `tier4_scenarios/*` (S2, S7) |
| **F11** | On-Device Checksum-Validated PII Detector | M1, M3 | CH-1, CH-2, CH-4 | `tier1_features/test_f09_f13_telemetry_policy_pii.py` | `tier2_boundaries/test_f09_f13_boundaries.py` | `tier3_pairwise/*` (#1, #7, #9, #12, #15–#16); `tier4_scenarios/*` (S2, S7–S9) |
| **F12** | Deterministic Indexed PII Redaction | M1, M2, M3 | CH-2, CH-3, CH-4 | `tier1_features/test_f09_f13_telemetry_policy_pii.py` | `tier2_boundaries/test_f09_f13_boundaries.py` | `tier3_pairwise/*` (#1–#2, #4, #8, #10, #12, #14–#15, #17, #19); `tier4_scenarios/*` (S2, S8) |
| **F13** | Configurable Privacy Routing Modes | M1, M3, M4 | CH-1, CH-2, CH-3 | `tier1_features/test_f09_f13_telemetry_policy_pii.py` | `tier2_boundaries/test_f09_f13_boundaries.py` | `tier3_pairwise/*` (#1–#2, #4, #7–#10, #12, #14–#15, #17–#18); `tier4_scenarios/*` (S2, S7–S9) |
| **F14** | Platform-Agnostic FastAPI Service & `/v1` REST/SSE API | M2 | CH-1, CH-3 | `tier1_features/test_f14_f16_fastapi_research.py` | `tier2_boundaries/test_f14_f16_boundaries.py` | `tier3_pairwise/*` (#2, #18–#23); `tier4_scenarios/*` (S2, S4–S6, S8–S9, S11) |
| **F15** | Async Web-Search, SSRF-Safe Fetcher & Cited Synthesis | M2 | CH-3, CH-6 | `tier1_features/test_f14_f16_fastapi_research.py` | `tier2_boundaries/test_f14_f16_boundaries.py` | `tier3_pairwise/*` (#2, #21–#22); `tier4_scenarios/*` (S4, S5, S8) |
| **F16** | Pluggable Cloud LLM & Web Search Providers | M2 | CH-1, CH-3, CH-6 | `tier1_features/test_f14_f16_fastapi_research.py` | `tier2_boundaries/test_f14_f16_boundaries.py` | `tier3_pairwise/test_cross_language_and_api_pairs.py` (#22–#23, #26); `tier4_scenarios/*` (S3–S6, S11) |
| **F17** | Stratified 150-Prompt Eval Set + Disjoint Train/Val Set | M1 | CH-1, CH-6 | `tier1_features/test_f17_f21_evals_ui_kmp.py` | `tier2_boundaries/test_f17_f21_boundaries.py` | `tier3_pairwise/test_cross_language_and_api_pairs.py` (#26–#27); `tier4_scenarios/*` (S1, S3, S10) |
| **F18** | 3-Setup Comparative Benchmark Harness & Pareto Plots | M5 | CH-1, CH-3, CH-6 | `tier1_features/test_f17_f21_evals_ui_kmp.py` | `tier2_boundaries/test_f17_f21_boundaries.py` | `tier3_pairwise/test_cross_language_and_api_pairs.py` (#26–#27, #30); `tier4_scenarios/test_scenario_benchmark_and_evals.py` (S10–S11) |
| **F19** | On-Device Android Telemetry Export & Importer | M3, M4, M5 | CH-1, CH-5, CH-6, CH-7 | `tier1_features/test_f17_f21_evals_ui_kmp.py` | `tier2_boundaries/test_f17_f21_boundaries.py` | `tier3_pairwise/test_cross_language_and_api_pairs.py` (#28, #30); `tier4_scenarios/*` (S12–S13) |
| **F20** | Lean Jetpack Compose Reference Client (`:app`) | M4 | CH-5, CH-7 | `tier1_features/test_f17_f21_evals_ui_kmp.py` | `tier2_boundaries/test_f17_f21_boundaries.py` | `tier3_pairwise/test_cross_language_and_api_pairs.py` (#20, #25, #30); `tier4_scenarios/*` (S6, S13–S15) |
| **F21** | KMP-Ready Pure Kotlin `:router-core` Module | M3 | CH-4, CH-5, CH-7 | `tier1_features/test_f17_f21_evals_ui_kmp.py` | `tier2_boundaries/test_f17_f21_boundaries.py` | `tier3_pairwise/test_cross_language_and_api_pairs.py` (#19, #29); `tier4_scenarios/*` (S1, S2, S13, S15) |
| **F22** | Android-to-AI Systems Learning Guide (`docs/LEARNING_GUIDE.md`) | M5 | CH-1, CH-8 | `tier1_features/test_f22_learning_guide.py` | `tier2_boundaries/test_f22_boundaries.py` | `tier3_pairwise/test_cross_language_and_api_pairs.py` (#30); `tier4_scenarios/test_scenario_benchmark_and_evals.py` (S12) |

---

## 7. Strict Integrity, No-Skipping & Failure Rules

1. **Zero Silent Skips**: `pytest.skip`, `@pytest.mark.skip`, `@pytest.mark.skipif`, `@pytest.mark.xfail`, and `unittest.SkipTest` are **strictly forbidden** in `tests/e2e/tier*/`. Whenever an expected M1–M5 artifact, package, HTTP endpoint, Gradle task, or APK is missing or broken, the test MUST fail immediately with an explicit `AssertionError` identifying the feature ID and violated `PROJECT.md` contract.
2. **Zero Stubs, Trivial Assertions, or Duplicate Padding**: Every test must assert meaningful contract outcomes. `pass`-only tests, docstring-only tests, constant-truthy assertions, tautological mock-only assertions, and copy-paste/subset duplicate padding across any of the 4 tiers are forbidden and automatically rejected by `test_suite_meta.py` and the Forensic Auditor.
3. **Zero SUT Fabrication**: Mathematical reference oracles in `tests/e2e/harness.py` (`oracle_compute_router_probabilities`, `oracle_word_trigram_jaccard`, Luhn/IBAN/ABA/SSN validators) serve strictly as independent verification oracles — NEVER as a fallback replacement for the real SUT.
4. **Zero Workspace Interference**: Tests MUST write any generated outputs solely to pytest `tmp_path` or isolated temporary directories (`mktemp -d`), and NEVER mutate `.venv`, `pyproject.toml`, `shared/`, `router_core/`, `backend/`, `evals/`, `android/`, or `PROJECT.md`.
5. **Deterministic Offline Execution**: Every `LiveBackendProcess` strips real paid API keys from its child environment before binding exclusively to ephemeral `127.0.0.1:0` loopback servers, and guarantees complete process/socket cleanup on teardown.
6. **Dual-State `TEST_READY.md` Lifecycle**: `TEST_READY.md` MUST NOT exist before Gate B passes. Once Gate B passes unanimously and the E2E Testing Orchestrator publishes `TEST_READY.md` at project root, `test_suite_meta.py` automatically validates `TEST_READY.md` schema integrity, command coverage, `F1`–`F22` completeness, and exact Tier 1–4 counts during Final Milestone Phase 1 & Phase 2 (without breaking when Phase 2 adds Tier 5 tests).
